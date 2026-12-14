import os
import sys
import uvicorn
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings

# One MCP server, two transports: stdio (local subprocess) by default,
# or Streamable HTTP (--http <port>) for remote / multi-client access.
# On stdio, stdout carries only JSON-RPC frames; logs must go to stderr.
NOTES = [
    {"id": "n1", "title": "Deploy checklist", "body": "Run migrations before traffic shift."},
    {"id": "n2", "title": "Incident 42", "body": "Rotated API keys after staging leak."},
]

server = MCPServer("team-notes", instructions="Read and append short team notes.")


@server.tool()
def list_notes(tag: str = "") -> list[dict]:
    """Return all notes, optionally filtered by a case-insensitive substring."""
    q = tag.lower().strip()
    return [n for n in NOTES if not q or q in n["title"].lower() or q in n["body"].lower()]


@server.tool()
def add_note(title: str, body: str) -> dict:
    """Append a note; requires NOTES_API_KEY in the server environment."""
    if not os.environ.get("NOTES_API_KEY"):
        raise ValueError("NOTES_API_KEY is not set in the server environment")
    note = {"id": f"n{len(NOTES) + 1}", "title": title, "body": body}
    NOTES.append(note)
    print(f"[notes_server] stored {note['id']}", file=sys.stderr, flush=True)
    return note


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--http":
        port = int(sys.argv[2]) if len(sys.argv) >= 3 else 8123
        security = TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=[f"127.0.0.1:{port}", f"localhost:{port}"],
            allowed_origins=[f"http://127.0.0.1:{port}", f"http://localhost:{port}"],
        )
        app = server.streamable_http_app(
            streamable_http_path="/mcp",
            stateless_http=True,
            json_response=True,
            transport_security=security,
        )
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="error")
    else:
        server.run()  # stdio by default
