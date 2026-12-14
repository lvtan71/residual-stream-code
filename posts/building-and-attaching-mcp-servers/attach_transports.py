import asyncio
import json
import os
import socket
import subprocess
import sys
import httpx2
from mcp import Client, StdioServerParameters


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def wait_ready(url: str) -> None:
    meta = {
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {},
        "io.modelcontextprotocol/clientInfo": {"name": "probe", "version": "0.1"},
    }
    headers = {
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": "2026-07-28",
        "Mcp-Method": "server/discover",
    }
    body = {"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": {"_meta": meta}}
    async with httpx2.AsyncClient() as http:
        for _ in range(50):
            try:
                r = await http.post(url, headers=headers, json=body, timeout=1.0)
                if r.status_code == 200:
                    return
            except httpx2.HTTPError:
                pass
            await asyncio.sleep(0.05)
    raise RuntimeError("HTTP MCP server did not become ready")


async def main() -> None:
    # 1. Attach over stdio: host spawns the subprocess and injects credentials via env.
    stdio_params = StdioServerParameters(
        command=sys.executable,
        args=["notes_server.py"],
        env={**os.environ, "NOTES_API_KEY": "dev-local-key"},
    )
    async with Client(stdio_params) as stdio_client:
        added = await stdio_client.call_tool("add_note", {"title": "Stdio check", "body": "Sent via env key."})
        print(f"stdio protocol={stdio_client.protocol_version} add_note -> {added.content[0].text}")

    # 2. Attach over Streamable HTTP (stateless JSON, 2026-07-28 mirrored headers).
    port = free_port()
    url = f"http://127.0.0.1:{port}/mcp"
    proc = subprocess.Popen(
        [sys.executable, "notes_server.py", "--http", str(port)],
        env={**os.environ, "NOTES_API_KEY": "dev-local-key"},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        await wait_ready(url)

        # Raw HTTP wire check: mirrored headers, header-mismatch guard, Origin guard.
        meta = {
            "io.modelcontextprotocol/protocolVersion": "2026-07-28",
            "io.modelcontextprotocol/clientCapabilities": {},
            "io.modelcontextprotocol/clientInfo": {"name": "wire-client", "version": "0.1"},
        }
        call_body = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "list_notes", "arguments": {"tag": "deploy"}, "_meta": meta},
        }
        good_headers = {
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": "2026-07-28",
            "Mcp-Method": "tools/call",
            "Mcp-Name": "list_notes",
        }
        async with httpx2.AsyncClient() as http:
            r_ok = await http.post(url, headers=good_headers, json=call_body)
            print(f"http valid POST -> status={r_ok.status_code} content-type={r_ok.headers['content-type']}")
            print(f"http valid body -> {json.dumps(r_ok.json()['result']['structuredContent'])}")

            # Header-body mismatch must fail with 400 and JSON-RPC -32020 (HeaderMismatch).
            bad_name = {**good_headers, "Mcp-Name": "wrong_tool"}
            r_mismatch = await http.post(url, headers=bad_name, json=call_body)
            print(f"http header mismatch -> status={r_mismatch.status_code} error={r_mismatch.json()['error']['code']}")

            # Invalid Origin must fail with 403 (DNS rebinding protection).
            bad_origin = {**good_headers, "Origin": "https://evil.example"}
            r_origin = await http.post(url, headers=bad_origin, json=call_body)
            print(f"http bad Origin -> status={r_origin.status_code}")

        # High-level SDK client over Streamable HTTP.
        async with Client(url) as http_client:
            tools = await http_client.list_tools()
            res = await http_client.call_tool("list_notes", {"tag": "incident"})
            print(f"http SDK protocol={http_client.protocol_version} tools={[t.name for t in tools.tools]}")
            print(f"http SDK list_notes -> {res.content[0].text}")
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    asyncio.run(main())
