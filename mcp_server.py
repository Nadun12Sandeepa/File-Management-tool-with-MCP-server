# =============================================================
#  mcp_server.py  —  Pure Python MCP File Manager Server
#  Replaces Node.js entirely. Communicates via stdin/stdout
#  using the JSON-RPC protocol, just like a Node.js MCP server.
# =============================================================

# ── PART 1: Imports ──────────────────────────────────────────
import sys        # sys.stdin / sys.stdout for JSON-RPC pipes
import json       # encode/decode JSON messages
import os         # path operations, home directory
import pathlib    # modern Python path handling (Path objects)
import traceback  # format error messages cleanly

# WHY these imports?
# sys    → we read/write raw lines on stdin/stdout (the MCP pipe)
# json   → all MCP messages are JSON-RPC formatted strings
# os     → os.path, os.stat, os.walk for filesystem operations
# pathlib → Path() gives us .is_dir(), .stat(), .read_text() cleanly
# traceback → turns exceptions into readable strings for error replies


# ── PART 2: JSON-RPC helpers ─────────────────────────────────
def send_response(id_, result):
    """
    Send a successful JSON-RPC response to stdout.

    WHY stdout? The Flask app launches this script as a subprocess
    and reads its stdout line by line. Each line = one JSON message.

    Format required by MCP protocol:
    {"jsonrpc": "2.0", "id": <id>, "result": <result>}
    """
    msg = json.dumps({
        "jsonrpc": "2.0",
        "id": id_,
        "result": result
    })
    # Write to stdout + newline (newline = message delimiter)
    sys.stdout.write(msg + "\n")
    # flush() forces Python to send it NOW, not wait for buffer to fill
    sys.stdout.flush()


def send_error(id_, code, message):
    """
    Send an error JSON-RPC response to stdout.

    WHY send errors as JSON instead of raising exceptions?
    If this process crashes or prints garbage, the Flask app
    can't parse it. Structured errors keep communication clean.
    """
    msg = json.dumps({
        "jsonrpc": "2.0",
        "id": id_,
        "error": {"code": code, "message": message}
    })
    sys.stdout.write(msg + "\n")
    sys.stdout.flush()


# ── PART 3: Tool definitions ─────────────────────────────────
# This list is returned during the initialize/tools-list handshake.
# Groq AI reads these descriptions to decide which tool to call.
# The inputSchema follows JSON Schema format.

TOOLS = [
    {
        "name": "list_files",
        "description": "List all files and folders in a directory on the user's computer. Returns names, sizes, types, and modification dates.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "folder_path": {
                    "type": "string",
                    "description": "Absolute path to the folder, e.g. C:\\Users\\Name\\Documents"
                },
                "show_hidden": {
                    "type": "boolean",
                    "description": "Include hidden files (starting with dot). Default: false"
                }
            },
            "required": ["folder_path"]
        }
    },
    {
        "name": "read_file",
        "description": "Read and return the text contents of a file. Best for .txt, .md, .json, .csv, .py files.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Absolute path to the file"
                },
                "max_chars": {
                    "type": "integer",
                    "description": "Maximum characters to return. Default: 5000"
                }
            },
            "required": ["file_path"]
        }
    },
    {
        "name": "search_files",
        "description": "Recursively search for files matching a name pattern inside a folder and all subfolders.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "folder_path": {
                    "type": "string",
                    "description": "Root folder to search from"
                },
                "pattern": {
                    "type": "string",
                    "description": "Search pattern like '.pdf' or 'invoice'"
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum results to return. Default: 20"
                }
            },
            "required": ["folder_path", "pattern"]
        }
    },
    {
        "name": "create_file",
        "description": "Create a new text file with given content. Use to save notes, summaries, or generated reports.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Full path including filename"
                },
                "content": {
                    "type": "string",
                    "description": "Text content to write into the file"
                },
                "overwrite": {
                    "type": "boolean",
                    "description": "Overwrite if file exists. Default: false"
                }
            },
            "required": ["file_path", "content"]
        }
    },
    {
        "name": "get_system_info",
        "description": "Get system information: home directory, OS type, common folder paths like Desktop, Documents, Downloads.",
        "inputSchema": {
            "type": "object",
            "properties": {}
        }
    }
]


# ── PART 4: Tool handler functions ───────────────────────────
# Each function implements one tool. They all return a string
# (the text result) or raise an Exception on error.

def tool_list_files(args: dict) -> str:
    """List files in a directory with metadata."""

    # Extract arguments — .get() returns None if key missing
    folder_path  = args.get("folder_path", "")
    show_hidden  = args.get("show_hidden", False)

    # Validate the path exists
    p = pathlib.Path(folder_path)
    if not p.exists():
        return f"❌ Path does not exist: {folder_path}"
    if not p.is_dir():
        return f"❌ Not a directory: {folder_path}"

    rows = []
    # iterdir() yields all items in the directory (non-recursive)
    for item in sorted(p.iterdir()):
        # Skip hidden files unless show_hidden is True
        # Hidden files start with "." on all platforms
        if not show_hidden and item.name.startswith("."):
            continue

        try:
            stat = item.stat()  # get file metadata (size, dates)

            # Determine type emoji
            kind = "📁" if item.is_dir() else "📄"

            # Format file size human-readable
            size = "—" if item.is_dir() else _fmt_bytes(stat.st_size)

            # Format modification date from Unix timestamp
            import datetime
            mtime = datetime.datetime.fromtimestamp(stat.st_mtime)
            modified = mtime.strftime("%Y-%m-%d %H:%M")

            rows.append(f"{kind}  {item.name:<40}  {size:>10}  {modified}")

        except PermissionError:
            rows.append(f"🔒  {item.name}  (permission denied)")

    if not rows:
        return f"📂 Empty folder: {folder_path}"

    header = f"📂 {folder_path}  —  {len(rows)} items\n"
    header += "─" * 72 + "\n"
    return header + "\n".join(rows)


def tool_read_file(args: dict) -> str:
    """Read text content of a file."""

    file_path = args.get("file_path", "")
    max_chars = args.get("max_chars", 5000)

    p = pathlib.Path(file_path)

    if not p.exists():
        return f"❌ File not found: {file_path}"
    if p.is_dir():
        return f"❌ That is a folder, not a file: {file_path}"

    try:
        # read_text() reads entire file as UTF-8 string
        # errors="replace" replaces unreadable bytes with ? instead of crashing
        content = p.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        return f"❌ Cannot read file: {e}"

    truncated = len(content) > max_chars
    if truncated:
        content = content[:max_chars]
        content += f"\n\n[... truncated at {max_chars} chars. File is {_fmt_bytes(p.stat().st_size)} total]"

    return f"📄 {p.name}\n{'─'*60}\n{content}"


def tool_search_files(args: dict) -> str:
    """Recursively search for files matching a pattern."""

    folder_path = args.get("folder_path", "")
    pattern     = args.get("pattern", "")
    max_results = args.get("max_results", 20)

    p = pathlib.Path(folder_path)
    if not p.exists():
        return f"❌ Folder not found: {folder_path}"

    results = []
    # os.walk() is Python's built-in recursive directory walker
    # It yields (current_dir, subdirs, files) for every folder it visits
    for root, dirs, files in os.walk(folder_path):
        if len(results) >= max_results:
            break

        # Filter out hidden directories to avoid .git, node_modules etc
        dirs[:] = [d for d in dirs if not d.startswith(".")]

        for fname in files:
            if len(results) >= max_results:
                break
            # Case-insensitive match — lower() both sides
            if pattern.lower() in fname.lower():
                full = pathlib.Path(root) / fname
                try:
                    size = _fmt_bytes(full.stat().st_size)
                    results.append(f"  📄 {fname}\n     📂 {full}\n     💾 {size}")
                except Exception:
                    results.append(f"  📄 {fname}\n     📂 {full}")

    if not results:
        return f"🔍 No files found matching '{pattern}' in {folder_path}"

    header = f"🔍 Found {len(results)} file(s) matching '{pattern}':\n\n"
    return header + "\n\n".join(results)


def tool_create_file(args: dict) -> str:
    """Create a new text file with given content."""

    file_path = args.get("file_path", "")
    content   = args.get("content", "")
    overwrite = args.get("overwrite", False)

    p = pathlib.Path(file_path)

    if p.exists() and not overwrite:
        return f"⚠️ File already exists: {file_path}\nSet overwrite: true to replace it."

    try:
        # mkdir(parents=True) creates parent folders if they don't exist
        # exist_ok=True means don't error if folder already exists
        p.parent.mkdir(parents=True, exist_ok=True)

        # write_text() writes a string to the file as UTF-8
        p.write_text(content, encoding="utf-8")

        size = _fmt_bytes(len(content.encode("utf-8")))
        return f"✅ File created: {file_path}\n💾 Size: {size}"

    except Exception as e:
        return f"❌ Failed to create file: {e}"


def tool_get_system_info(_args: dict) -> str:
    """Return system and path information."""

    import platform
    home    = pathlib.Path.home()
    system  = platform.system()   # 'Windows', 'Darwin', 'Linux'
    release = platform.release()

    lines = [
        f"💻 OS        : {system} {release}",
        f"🏠 Home      : {home}",
        f"🖥️  Desktop  : {home / 'Desktop'}",
        f"📄 Documents : {home / 'Documents'}",
        f"⬇️  Downloads : {home / 'Downloads'}",
        f"🐍 Python    : {platform.python_version()}",
    ]
    return "\n".join(lines)


# ── PART 5: Helper — format bytes ────────────────────────────
def _fmt_bytes(n: int) -> str:
    """Convert raw byte count to human-readable string like '2.4 MB'."""
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


# ── PART 6: Tool dispatch table ──────────────────────────────
# Maps tool names (strings) to handler functions.
# WHY a dict? Cleaner than a long if/elif chain.
# Adding a new tool = add one line here + one function above.

TOOL_HANDLERS = {
    "list_files":      tool_list_files,
    "read_file":       tool_read_file,
    "search_files":    tool_search_files,
    "create_file":     tool_create_file,
    "get_system_info": tool_get_system_info,
}


# ── PART 7: Main message loop ────────────────────────────────
def main():
    """
    Read JSON-RPC messages from stdin line by line.
    Parse each message, dispatch to the right handler,
    and write the response to stdout.

    This loop runs FOREVER — the Flask app keeps this process
    alive as long as the web server is running.
    """

    # stderr for debug logs — won't interfere with the JSON-RPC stdout pipe
    print("[MCP] Python MCP Server started", file=sys.stderr, flush=True)

    for raw_line in sys.stdin:
        # Strip whitespace/newlines from the raw input line
        line = raw_line.strip()
        if not line:
            continue  # skip blank lines

        try:
            # Parse the JSON-RPC message
            msg = json.loads(line)
        except json.JSONDecodeError as e:
            # If we can't parse it, send a parse error (id=None per spec)
            send_error(None, -32700, f"Parse error: {e}")
            continue

        # Extract the three key fields from JSON-RPC
        msg_id  = msg.get("id")         # unique request identifier
        method  = msg.get("method", "") # what operation to perform
        params  = msg.get("params", {}) # arguments for the operation

        # ── Route the method ──────────────────────────────────

        # MCP HANDSHAKE: client says hello, we respond with capabilities
        if method == "initialize":
            send_response(msg_id, {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "python-file-manager", "version": "1.0.0"}
            })

        # MCP NOTIFICATION: client confirms it received initialize
        # This is a one-way notification — no response needed
        elif method == "notifications/initialized":
            pass  # no response for notifications

        # MCP TOOL DISCOVERY: client asks what tools are available
        elif method == "tools/list":
            send_response(msg_id, {"tools": TOOLS})

        # MCP TOOL CALL: client wants to execute a specific tool
        elif method == "tools/call":
            tool_name = params.get("name", "")
            tool_args = params.get("arguments", {})

            handler = TOOL_HANDLERS.get(tool_name)

            if handler is None:
                send_error(msg_id, -32601, f"Unknown tool: {tool_name}")
            else:
                try:
                    # Call the tool function and get text result
                    result_text = handler(tool_args)
                    # Wrap in MCP content format
                    send_response(msg_id, {
                        "content": [{"type": "text", "text": result_text}]
                    })
                except Exception as e:
                    # Catch any unexpected errors from tool handlers
                    err_msg = f"Tool '{tool_name}' error: {traceback.format_exc()}"
                    send_response(msg_id, {
                        "content": [{"type": "text", "text": f"❌ {err_msg}"}]
                    })

        # Unknown method — send standard JSON-RPC error
        else:
            send_error(msg_id, -32601, f"Method not found: {method}")


# ── PART 8: Entry point ──────────────────────────────────────
if __name__ == "__main__":
    main()
