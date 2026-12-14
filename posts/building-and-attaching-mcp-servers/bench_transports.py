import asyncio
import json
import logging
import os
import socket
import statistics
import sys
import threading
import time
import httpx2
import mcp_types as types
import uvicorn
from mcp import Client, StdioServerParameters
from mcp.client.streamable_http import streamable_http_client
from mcp.server.auth.provider import AccessToken, TokenVerifier
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.request_state import RequestStateSecurity

logging.getLogger("httpx2").setLevel(logging.WARNING)
logging.getLogger("mcp").setLevel(logging.WARNING)

SEALING_KEY = b"bench-32-byte-request-state-key!"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def summarize(label: str, samples_ms: list[float]) -> None:
    s = sorted(samples_ms)
    med = statistics.median(s)
    p95 = s[int(0.95 * (len(s) - 1))]
    print(f"{label:<46} median={med:6.2f} ms  p95={p95:6.2f} ms  (n={len(s)})")


class BenchVerifier(TokenVerifier):
    def __init__(self, tok: AccessToken) -> None:
        self._tok = tok

    async def verify_token(self, token: str) -> AccessToken | None:
        return self._tok if token == self._tok.token else None


def start_uvicorn(app, port: int) -> tuple[uvicorn.Server, threading.Thread]:
    cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    uv = uvicorn.Server(cfg)
    th = threading.Thread(target=uv.run, daemon=True)
    th.start()
    while not uv.started:
        time.sleep(0.02)
    return uv, th


async def main() -> None:
    # 1. stdio cold spawn + discover + 1 tools/call (15 runs).
    stdio_params = StdioServerParameters(
        command=sys.executable,
        args=["notes_server.py"],
        env={**os.environ, "NOTES_API_KEY": "bench-key"},
    )
    cold_ms: list[float] = []
    for _ in range(15):
        t0 = time.perf_counter()
        async with Client(stdio_params) as client:
            await client.call_tool("list_notes", {"tag": "deploy"})
        cold_ms.append((time.perf_counter() - t0) * 1000)

    # 2. stdio warm persistent subprocess (200 calls after 10 warmup calls).
    warm_stdio_ms: list[float] = []
    async with Client(stdio_params) as client:
        for _ in range(10):
            await client.call_tool("list_notes", {"tag": "deploy"})
        for _ in range(200):
            t0 = time.perf_counter()
            await client.call_tool("list_notes", {"tag": "deploy"})
            warm_stdio_ms.append((time.perf_counter() - t0) * 1000)

    # 3. Streamable HTTP localhost stateless JSON, no auth (200 calls).
    plain_srv = MCPServer("bench-plain")

    @plain_srv.tool()
    def ping(tag: str = "") -> dict:
        return {"ok": True, "tag": tag}

    p_plain = free_port()
    uv_plain, th_plain = start_uvicorn(
        plain_srv.streamable_http_app(stateless_http=True, json_response=True), p_plain
    )
    url_plain = f"http://127.0.0.1:{p_plain}/mcp"

    # 4 & 5. Streamable HTTP localhost stateless JSON + OAuth Bearer/RFC 8707 + MRTR elicitation.
    p_auth = free_port()
    url_auth = f"http://127.0.0.1:{p_auth}/mcp"
    tok = AccessToken(
        token="bench-tok",
        client_id="bench-client",
        scopes=["ops:write"],
        expires_at=int(time.time()) + 3600,
        resource=url_auth,
        subject="user:alice",
        claims={"iss": "https://auth.example.com"},
    )
    auth_srv = MCPServer(
        "bench-auth",
        token_verifier=BenchVerifier(tok),
        auth=AuthSettings(
            issuer_url="https://auth.example.com",
            resource_server_url=url_auth,
            required_scopes=["ops:write"],
            validate_token_resource=True,
        ),
        request_state_security=RequestStateSecurity(keys=[SEALING_KEY], ttl=300.0),
    )

    @auth_srv.tool()
    def ping_authed(tag: str = "") -> dict:
        return {"ok": True, "tag": tag}

    @auth_srv.tool()
    async def deploy_elicit(service: str, ctx: Context) -> dict | types.InputRequiredResult:
        if ctx.input_responses is None:
            return types.InputRequiredResult(
                input_requests={
                    "confirm": types.ElicitRequest(
                        params=types.ElicitRequestFormParams(
                            mode="form",
                            message="Confirm deploy",
                            requested_schema={
                                "type": "object",
                                "properties": {"ok": {"type": "boolean"}},
                                "required": ["ok"],
                            },
                        )
                    )
                },
                request_state=json.dumps({"service": service}),
            )
        return {"deployed": json.loads(ctx.request_state or "{}")["service"]}

    uv_auth, th_auth = start_uvicorn(
        auth_srv.streamable_http_app(stateless_http=True, json_response=True), p_auth
    )

    try:
        http_plain_ms: list[float] = []
        async with Client(url_plain) as c_plain:
            for _ in range(10):
                await c_plain.call_tool("ping", {"tag": "deploy"})
            for _ in range(200):
                t0 = time.perf_counter()
                await c_plain.call_tool("ping", {"tag": "deploy"})
                http_plain_ms.append((time.perf_counter() - t0) * 1000)

        async def auto_accept(_ctx, _params):
            return types.ElicitResult(action="accept", content={"ok": True})

        http_auth_ms: list[float] = []
        http_mrtr_ms: list[float] = []
        async with httpx2.AsyncClient(headers={"Authorization": "Bearer bench-tok"}) as authed_http:
            async with Client(
                streamable_http_client(url_auth, http_client=authed_http),
                elicitation_callback=auto_accept,
            ) as c_auth:
                for _ in range(10):
                    await c_auth.call_tool("ping_authed", {"tag": "deploy"})
                for _ in range(200):
                    t0 = time.perf_counter()
                    await c_auth.call_tool("ping_authed", {"tag": "deploy"})
                    http_auth_ms.append((time.perf_counter() - t0) * 1000)

                for _ in range(10):
                    await c_auth.call_tool("deploy_elicit", {"service": "billing-api"})
                for _ in range(200):
                    t0 = time.perf_counter()
                    await c_auth.call_tool("deploy_elicit", {"service": "billing-api"})
                    http_mrtr_ms.append((time.perf_counter() - t0) * 1000)
    finally:
        uv_plain.should_exit = True
        uv_auth.should_exit = True
        th_plain.join(timeout=5)
        th_auth.join(timeout=5)

    summarize("stdio cold spawn + 1 tools/call", cold_ms)
    summarize("stdio warm persistent tools/call", warm_stdio_ms)
    summarize("Streamable HTTP localhost (no auth)", http_plain_ms)
    summarize("Streamable HTTP localhost + OAuth/RFC8707", http_auth_ms)
    summarize("Streamable HTTP + OAuth + MRTR elicitation", http_mrtr_ms)


if __name__ == "__main__":
    asyncio.run(main())
