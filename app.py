# =============================================================
#  app.py  —  Flask Web Application
#  Python backend that:
#  1. Serves the HTML chat interface
#  2. Manages the MCP server subprocess
#  3. Calls Groq AI with tool definitions
#  4. Executes MCP tools and streams replies
# =============================================================

# ── PART 1: Imports ──────────────────────────────────────────
import os           # environment variables (GROQ_API_KEY)
import sys          # finding the path to mcp_server.py
import json         # JSON-RPC messages to/from MCP server
import subprocess   # launch mcp_server.py as a child process
import threading    # keep the MCP process alive in background
import pathlib      # cross-platform file paths

from flask import (
    Flask,           # the web framework class
    render_template, # renders HTML files from /templates folder
    request,         # reads incoming HTTP request data (JSON body)
    jsonify,         # converts Python dicts to JSON HTTP responses
    Response,        # for streaming (Server-Sent Events)
    stream_with_context  # keeps Flask context alive during streaming
)
from groq import Groq   # Groq AI SDK

# WHY Flask?
# Flask is a lightweight Python web framework. It:
# - Serves HTML pages at GET routes (e.g. "/" → index.html)
# - Handles AJAX calls at POST routes (e.g. "/chat")
# - Runs a local web server so you access it at http://localhost:5000


# ── PART 2: App initialization ───────────────────────────────
# Create the Flask application object
# __name__ tells Flask where to look for templates/ and static/ folders
app = Flask(__name__)

# Create the Groq client
# It automatically reads GROQ_API_KEY from environment variables
# Set it with: set GROQ_API_KEY=your_key (Windows)
groq_client = Groq()


# ── PART 3: MCP Server Manager ───────────────────────────────
class MCPServerManager:
    """
    Manages the lifecycle of the Python MCP server subprocess.

    The MCP server (mcp_server.py) runs as a SEPARATE PROCESS.
    We communicate with it via stdin/stdout pipes using JSON-RPC.

    WHY a separate process?
    - Isolates filesystem operations from the web server
    - If a tool crashes, it doesn't crash Flask
    - Mirrors the real MCP architecture (clients ↔ servers)
    """

    def __init__(self):
        self.process   = None  # The subprocess.Popen object
        self.request_id = 0    # Auto-incrementing ID for JSON-RPC
        self._lock = threading.Lock()
        # WHY a lock? Flask handles multiple HTTP requests concurrently.
        # The lock prevents two requests from writing to the MCP server
        # stdin at the same time, which would corrupt the JSON-RPC stream.

    def start(self):
        """Launch mcp_server.py as a child process."""

        # Build the absolute path to mcp_server.py
        # __file__ = path to this app.py file
        # parent   = the directory containing app.py
        server_path = pathlib.Path(__file__).parent / "mcp_server.py"

        # Launch the process
        # sys.executable = the same Python interpreter running this file
        # WHY sys.executable? Ensures we use the same Python env (same
        # installed packages). Using "python" might pick the wrong version.
        self.process = subprocess.Popen(
            [sys.executable, str(server_path)],
            stdin=subprocess.PIPE,    # we write JSON-RPC TO the server here
            stdout=subprocess.PIPE,   # we read JSON-RPC FROM the server here
            stderr=subprocess.PIPE,   # capture error logs separately
            text=True,                # work with strings not raw bytes
            bufsize=1                 # line-buffered — read/write line by line
        )

        # Perform MCP handshake — required before any tool calls
        self._initialize()
        print(f"[Flask] MCP server started (PID {self.process.pid})")

    def _send(self, method: str, params: dict = None) -> dict:
        """
        Send one JSON-RPC request and return the parsed response.
        Thread-safe via the lock.
        """
        with self._lock:
            self.request_id += 1
            payload = {
                "jsonrpc": "2.0",
                "id":      self.request_id,
                "method":  method,
                "params":  params or {}
            }
            # Serialize to JSON string + newline (message delimiter)
            line = json.dumps(payload) + "\n"
            self.process.stdin.write(line)
            self.process.stdin.flush()  # send NOW, don't buffer

            # Read response — readline() blocks until newline arrives
            response_line = self.process.stdout.readline()
            if not response_line:
                return {"error": "MCP server closed"}
            return json.loads(response_line.strip())

    def _initialize(self):
        """
        Perform the MCP handshake.
        Must happen before tools/list or tools/call.
        """
        # Step 1: send initialize request
        self._send("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "flask-file-manager", "version": "1.0.0"}
        })
        # Step 2: send initialized notification (no response expected)
        # Notifications don't have an "id" field — that's how servers
        # know not to send a response back
        with self._lock:
            notif = json.dumps({
                "jsonrpc": "2.0",
                "method": "notifications/initialized"
            }) + "\n"
            self.process.stdin.write(notif)
            self.process.stdin.flush()

    def list_tools(self) -> list:
        """Ask MCP server for all available tools."""
        response = self._send("tools/list")
        return response.get("result", {}).get("tools", [])

    def call_tool(self, tool_name: str, arguments: dict) -> str:
        """Execute a tool on the MCP server and return text result."""
        response = self._send("tools/call", {
            "name": tool_name,
            "arguments": arguments
        })
        result = response.get("result", {})
        content = result.get("content", [])
        # Extract text from all content blocks and join them
        return "\n".join(
            block.get("text", "")
            for block in content
            if block.get("type") == "text"
        )

    def stop(self):
        """Cleanly shut down the MCP server process."""
        if self.process:
            self.process.terminate()
            self.process.wait()


# ── PART 4: Create and start the MCP manager ─────────────────
# This runs once when Flask starts — not on every request
mcp = MCPServerManager()
mcp.start()

# Get the tool list once and cache it
# WHY cache? The tools don't change — no need to re-fetch every request
mcp_tools = mcp.list_tools()
print(f"[Flask] Loaded {len(mcp_tools)} MCP tools: {[t['name'] for t in mcp_tools]}")


# ── PART 5: Convert MCP tools → Groq tool format ─────────────
def to_groq_tools(mcp_tool_list: list) -> list:
    """
    MCP and Groq use slightly different tool formats.
    This converts MCP format to what Groq's API expects.

    MCP format:
      { name, description, inputSchema: { type, properties, required } }

    Groq format:
      { type: "function", function: { name, description, parameters } }

    The parameters/inputSchema content is identical (JSON Schema).
    We just need to wrap it differently.
    """
    return [
        {
            "type": "function",
            "function": {
                "name":        tool["name"],
                "description": tool["description"],
                "parameters":  tool.get("inputSchema", {"type": "object", "properties": {}})
            }
        }
        for tool in mcp_tool_list
    ]

# Pre-convert tools for Groq (done once, reused for every chat request)
groq_tools = to_groq_tools(mcp_tools)


# ── PART 6: System prompt ─────────────────────────────────────
SYSTEM_PROMPT = """You are a smart Personal File Manager Assistant.
You help users explore, read, search, and organize files on their Windows computer.

You have access to these tools:
- list_files: list files in a folder
- read_file: read a file's contents
- search_files: search for files matching a pattern
- create_file: create a new text file
- get_system_info: get OS info and common folder paths

RULES:
1. Always use tools when asked about files or folders
2. If path is unclear, call get_system_info first to discover home directory
3. Tell the user exactly what you did and where files were saved
4. Be concise and friendly"""


# ── PART 7: Conversation store ────────────────────────────────
# In a real app you'd use a database or Redis.
# For simplicity we store sessions in memory as a dict.
# Key = session_id (string), Value = list of message dicts
conversations: dict[str, list] = {}


# ── PART 8: Flask Routes ──────────────────────────────────────

@app.route("/")
def index():
    """
    GET /
    Serve the main HTML page.
    render_template() looks in the templates/ folder for index.html
    and returns it as an HTTP response.
    """
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    """
    POST /chat
    Main endpoint: receives a user message, talks to Groq,
    executes any MCP tool calls, and returns the final reply.

    Request body (JSON):
        { "message": "list my documents", "session_id": "abc123" }

    Response (JSON):
        { "reply": "Here are your files...", "tools_used": ["list_files"] }
    """

    # Parse the JSON body of the POST request
    data       = request.get_json()
    user_msg   = data.get("message", "").strip()
    session_id = data.get("session_id", "default")

    if not user_msg:
        return jsonify({"error": "Empty message"}), 400

    # Get or create conversation history for this session
    if session_id not in conversations:
        # Start with the system prompt as the first message
        conversations[session_id] = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]

    # Append the new user message to history
    conversations[session_id].append({
        "role": "user",
        "content": user_msg
    })

    tools_used = []  # track which tools were called (for the UI)

    # ── Step A: First Groq call — may trigger tool calls ──────
    # stream=False because we need the full response to inspect tool_calls
    response = groq_client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=conversations[session_id],
        tools=groq_tools,
        tool_choice="auto",   # let Groq decide when to use tools
        temperature=1,
        max_completion_tokens=8192,
        top_p=1,
        reasoning_effort="medium",
        stream=False
    )

    assistant_msg = response.choices[0].message

    # ── Step B: Handle tool calls if Groq requested them ──────
    if assistant_msg.tool_calls:

        # Add Groq's tool-call request to history
        # WHY? Groq needs to see its own tool requests in history
        conversations[session_id].append({
            "role":       "assistant",
            "content":    assistant_msg.content,  # may be None
            "tool_calls": [
                {
                    "id":   tc.id,
                    "type": "function",
                    "function": {
                        "name":      tc.function.name,
                        "arguments": tc.function.arguments
                    }
                }
                for tc in assistant_msg.tool_calls
            ]
        })

        # Execute each tool via the MCP server
        for tc in assistant_msg.tool_calls:
            tool_name = tc.function.name
            # Arguments arrive as a JSON string — must parse to dict
            tool_args = json.loads(tc.function.arguments)

            tools_used.append(tool_name)

            # Call the MCP server
            tool_result = mcp.call_tool(tool_name, tool_args)

            # Add the tool result to history
            # role "tool" + tool_call_id links result to its request
            conversations[session_id].append({
                "role":         "tool",
                "tool_call_id": tc.id,
                "content":      tool_result
            })

        # ── Step C: Second Groq call — get the final reply ────
        # Now Groq sees the tool results and writes a human reply.
        # This time we stream it for a live typing feel.
        final = groq_client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=conversations[session_id],
            temperature=1,
            max_completion_tokens=8192,
            top_p=1,
            reasoning_effort="medium",
            stream=False   # keep False for simplicity in JSON response
        )
        reply = final.choices[0].message.content or ""

    else:
        # Groq replied directly without tools
        reply = assistant_msg.content or ""

    # Add Groq's final reply to history for future context
    conversations[session_id].append({
        "role":    "assistant",
        "content": reply
    })

    # Return JSON to the browser
    return jsonify({
        "reply":      reply,
        "tools_used": tools_used
    })


@app.route("/chat/stream", methods=["POST"])
def chat_stream():
    """
    POST /chat/stream
    Same as /chat but returns a Server-Sent Events stream.
    The browser receives text token by token — live streaming.

    Server-Sent Events (SSE) format:
        data: {"token": "Hello"}\n\n
        data: {"token": " world"}\n\n
        data: {"done": true}\n\n
    """
    data       = request.get_json()
    user_msg   = data.get("message", "").strip()
    session_id = data.get("session_id", "default")

    if not user_msg:
        return jsonify({"error": "Empty message"}), 400

    if session_id not in conversations:
        conversations[session_id] = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]

    conversations[session_id].append({
        "role": "user", "content": user_msg
    })

    def generate():
        """
        Generator function — yields SSE chunks one by one.
        Flask streams these chunks to the browser as they're produced.
        """
        tools_used = []

        # ── Non-streaming call for tool detection ─────────────
        response = groq_client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=conversations[session_id],
            tools=groq_tools,
            tool_choice="auto",
            temperature=1,
            max_completion_tokens=8192,
            top_p=1,
            reasoning_effort="medium",
            stream=False
        )
        assistant_msg = response.choices[0].message

        # Execute tools if requested
        if assistant_msg.tool_calls:
            conversations[session_id].append({
                "role": "assistant",
                "content": assistant_msg.content,
                "tool_calls": [
                    {"id": tc.id, "type": "function",
                     "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                    for tc in assistant_msg.tool_calls
                ]
            })

            for tc in assistant_msg.tool_calls:
                tool_name = tc.function.name
                tool_args = json.loads(tc.function.arguments)
                tools_used.append(tool_name)

                # Notify browser which tool is running
                # json.dumps() converts dict to JSON string for SSE
                yield f"data: {json.dumps({'tool': tool_name})}\n\n"

                tool_result = mcp.call_tool(tool_name, tool_args)
                conversations[session_id].append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": tool_result
                })

        # ── Streaming final response ───────────────────────────
        stream = groq_client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=conversations[session_id],
            temperature=1,
            max_completion_tokens=8192,
            top_p=1,
            reasoning_effort="medium",
            stream=True,   # NOW stream token by token
            stop=None
        )

        full_reply = ""
        for chunk in stream:
            token = chunk.choices[0].delta.content or ""
            if token:
                full_reply += token
                # Yield each token as an SSE event
                yield f"data: {json.dumps({'token': token})}\n\n"

        # Save complete reply to history
        conversations[session_id].append({
            "role": "assistant", "content": full_reply
        })

        # Send "done" signal so browser knows stream is complete
        yield f"data: {json.dumps({'done': True, 'tools_used': tools_used})}\n\n"

    # stream_with_context preserves Flask's request context during streaming
    # mimetype tells browser this is a text/event-stream (SSE)
    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"   # disable Nginx buffering if proxied
        }
    )


@app.route("/clear", methods=["POST"])
def clear():
    """
    POST /clear
    Clear the conversation history for a session.
    Useful for starting a fresh chat.
    """
    data       = request.get_json()
    session_id = data.get("session_id", "default")
    conversations.pop(session_id, None)  # remove if exists, ignore if not
    return jsonify({"status": "cleared"})


@app.route("/tools", methods=["GET"])
def tools():
    """
    GET /tools
    Return the list of available MCP tools as JSON.
    Used by the frontend to display available commands.
    """
    return jsonify({"tools": [
        {"name": t["name"], "description": t["description"]}
        for t in mcp_tools
    ]})


# ── PART 9: Start the server ──────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("  🗂️  Flask File Manager — Powered by Groq + MCP")
    print("  Open: http://localhost:5000")
    print("=" * 50)

    # debug=True: auto-reloads when you save app.py
    # use_reloader=False: IMPORTANT — prevents Flask from starting
    # TWO processes (which would launch TWO MCP servers)
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True,
        use_reloader=False
    )
