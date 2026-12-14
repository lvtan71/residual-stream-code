# Building and Attaching MCP Servers: Transports, Auth and Elicitation

Companion scripts for [Building and Attaching MCP Servers: Transports, Auth and Elicitation](https://residual-stream.lvtan71.workers.dev/posts/building-and-attaching-mcp-servers/).

All scripts target MCP specification `2026-07-28` and the Python `mcp` SDK `2.3.0` (`uvicorn` and `httpx2` are bundled with `mcp==2.3.0`). They run entirely on `127.0.0.1` with no external network calls or API keys.

## Setup

```bash
uv run --with "mcp==2.3.0" python3 --version
```

Or install into a virtual environment:

```bash
pip install "mcp==2.3.0"
```

## Run order

Run from this directory (`posts/building-and-attaching-mcp-servers/`):

1. `notes_server.py` is imported/launched by `attach_transports.py` and `bench_transports.py` (it supports both `stdio` by default and `--http <port>`).
2. `uv run --with "mcp==2.3.0" python3 attach_transports.py` -> [`attach_transports.out`](attach_transports.out)
   Attaches to `notes_server.py` over `stdio` (credentials via `env`) and Streamable HTTP (`stateless_http=True, json_response=True`), and verifies `Mcp-Method`/`Mcp-Name` header-mismatch (`-32020`) and `Origin` (`403`) checks.
3. `uv run --with "mcp==2.3.0" python3 auth_demo.py` -> [`auth_demo.out`](auth_demo.out)
   Runs an OAuth 2.1 Resource Server (`TokenVerifier` + `AuthSettings(validate_token_resource=True)`), verifying `401` + `WWW-Authenticate`, RFC 9728 Protected Resource Metadata, RFC 8707 wrong-audience rejection, `403 insufficient_scope`, and authorized tool calls.
4. `uv run --with "mcp==2.3.0" python3 elicitation_demo.py` -> [`elicitation_demo.out`](elicitation_demo.out)
   Demonstrates `2026-07-28` Multi Round-Trip Requests (MRTR) elicitation in both form mode (including AES-256-GCM `requestState` tamper and cross-user replay rejection) and URL mode (including out-of-band `/connect` `sub` binding against phishing and wire verification that the secret never enters MCP frames).
5. `uv run --with "mcp==2.3.0" python3 bench_transports.py` -> [`bench_transports.out`](bench_transports.out)
   Measures cold spawn vs warm `stdio` vs localhost Streamable HTTP vs OAuth verification vs 2-round-trip MRTR elicitation latency (captured on Apple M4, macOS, Python 3.12, `mcp==2.3.0`; ~10 s total).

`mcp_config.json` is an example portable host configuration combining a local `stdio` server and a remote Streamable HTTP server.
