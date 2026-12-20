"""Localhost latency and wire bytes for MCP tool calls, MCP Apps UI loads and
A2A delegation, alone and composed.

No model runs anywhere: every agent and tool answers instantly, so the numbers
are protocol, serialization, crypto and streaming overhead only. All servers
run in background threads of this process; the client runs on the main thread.
"""

import asyncio
import json
import logging
import socket
import statistics
import threading
import time

import httpx
import mcp_types as types
import uvicorn
from cryptography.hazmat.primitives.asymmetric import ec
from google.protobuf.json_format import ParseDict
from jwt.algorithms import ECAlgorithm
from jwt.api_jwk import PyJWK
from mcp import Client
from mcp.server.mcpserver import MCPServer
from starlette.applications import Starlette

from a2a.helpers.proto_helpers import new_data_part, new_task_from_user_message
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.request_handlers.default_request_handler_v2 import DefaultRequestHandlerV2
from a2a.server.routes.agent_card_routes import create_agent_card_routes
from a2a.server.routes.jsonrpc_routes import create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import AgentCard
from a2a.utils.signing import create_agent_card_signer, create_signature_verifier

logging.disable(logging.WARNING)

N, WARMUP = 200, 20
UI_URI = "ui://notebook/citation-explorer"
KEY = ec.derive_private_key(0x5EED_A2A_0001, ec.SECP256R1())
JWK = json.loads(ECAlgorithm.to_jwk(KEY.public_key()))
NOTES = [
    {"id": f"note-{i}", "title": f"Note {i}", "claim": f"claim {i} about the KV cache", "status": "verified"}
    for i in range(8)
]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Meter:
    """ASGI middleware that counts HTTP request and response body bytes."""

    total = 0

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        async def rx():
            msg = await receive()
            Meter.total += len(msg.get("body", b""))
            return msg

        async def tx(msg):
            Meter.total += len(msg.get("body", b""))
            await send(msg)

        await self.app(scope, rx, tx)


def serve(app, port: int) -> uvicorn.Server:
    s = uvicorn.Server(uvicorn.Config(Meter(app), host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=s.run, daemon=True).start()
    while not s.started:
        time.sleep(0.02)
    return s


# ------------------------------------------------------------- MCP server
mcp_server = MCPServer("notebook-assistant")


@mcp_server.tool(meta={"ui": {"resourceUri": UI_URI, "visibility": ["model", "app"]}})
def search_citations(query: str) -> types.CallToolResult:
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=f"{len(NOTES)} citations, 0 without a verified source.")],
        structured_content={"query": query, "hits": NOTES},
    )


@mcp_server.resource(UI_URI, name="citation_explorer", mime_type="text/html;profile=mcp-app",
                     meta={"ui": {"csp": {"connectDomains": []}, "prefersBorder": True}})
def citation_explorer() -> str:
    # A realistic single-file view: markup, styles and a small script, about 24 KB.
    row = "<tr><td class='t'></td><td class='s'></td><td><button>open</button></td></tr>"
    style = "".join(f".c{i}{{padding:{i % 7}px;color:var(--color-text-primary)}}" for i in range(400))
    return f"<!DOCTYPE html><html><head><style>{style}</style></head><body><table>{row * 60}</table><script>/* bridge */</script></body></html>"


# ------------------------------------------------------------- A2A server
class Auditor(AgentExecutor):
    def __init__(self, mcp_url: str):
        self.mcp_url, self.mcp = mcp_url, None

    async def execute(self, context: RequestContext, event_queue) -> None:
        task = context.current_task or new_task_from_user_message(context.message)
        if context.current_task is None:
            await event_queue.enqueue_event(task)
        up = TaskUpdater(event_queue, task.id, task.context_id)
        await up.start_work()
        if context.get_user_input() == "compose":  # the remote agent calls its own MCP tool
            if self.mcp is None:
                self.mcp = await Client(self.mcp_url).__aenter__()
            r = await self.mcp.call_tool("search_citations", {"query": "cache"})
            audit = {"checked": len(r.structured_content["hits"]), "hits": r.structured_content["hits"]}
        else:
            audit = {"checked": 3, "verified": 3}
        await up.add_artifact([new_data_part(audit)], name="citation-audit.json")
        await up.complete()

    async def cancel(self, context, event_queue) -> None:
        await TaskUpdater(event_queue, context.task_id, context.context_id).cancel()


def a2a_app(base: str, mcp_url: str) -> Starlette:
    card = ParseDict(
        {
            "name": "citation-auditor",
            "description": "Audits a blog post's citations against the notes corpus.",
            "supportedInterfaces": [{"url": f"{base}/a2a/v1", "protocolBinding": "JSONRPC", "protocolVersion": "1.0"}],
            "version": "1.0.0",
            "capabilities": {"streaming": True},
            "defaultInputModes": ["text/plain"],
            "defaultOutputModes": ["application/json"],
            "skills": [{"id": "audit-citations", "name": "Audit citations",
                        "description": "Check each cited claim and return a JSON audit.", "tags": ["citations"]}],
        },
        AgentCard(),
    )
    create_agent_card_signer(PyJWK(json.loads(ECAlgorithm.to_jwk(KEY)), "ES256"),
                             {"alg": "ES256", "typ": "JOSE", "kid": "k1"})(card)
    handler = DefaultRequestHandlerV2(agent_executor=Auditor(mcp_url), task_store=InMemoryTaskStore(), agent_card=card)
    return Starlette(routes=create_agent_card_routes(card) + create_jsonrpc_routes(handler, "/a2a/v1"))


# ------------------------------------------------------------- measurement
def summarize(label: str, ms: list[float], nbytes: float) -> float:
    s = sorted(ms)
    med, p95 = statistics.median(s), s[int(0.95 * (len(s) - 1))]
    print(f"{label:<44} median={med:6.2f} ms  p95={p95:6.2f} ms  bytes/op={nbytes:7.0f}  (n={len(s)})")
    return med


async def measure(fn, label: str) -> tuple[list[float], float]:
    for _ in range(WARMUP):
        await fn()
    Meter.total, out = 0, []
    for _ in range(N):
        t0 = time.perf_counter()
        await fn()
        out.append((time.perf_counter() - t0) * 1000)
    return out, Meter.total / N


async def main() -> None:
    p_mcp, p_a2a = free_port(), free_port()
    mcp_url, base = f"http://127.0.0.1:{p_mcp}/mcp", f"http://127.0.0.1:{p_a2a}"
    servers = [serve(mcp_server.streamable_http_app(stateless_http=True, json_response=True), p_mcp),
               serve(a2a_app(base, mcp_url), p_a2a)]
    verifier = create_signature_verifier(lambda kid, jku: PyJWK(JWK, "ES256"), ["ES256"])
    http = httpx.AsyncClient(timeout=10)
    seq = iter(range(10**9))

    def rpc(method: str, text: str) -> dict:
        return {"jsonrpc": "2.0", "id": next(seq), "method": method,
                "params": {"message": {"role": "ROLE_USER", "parts": [{"text": text}], "messageId": f"m{next(seq)}"}}}

    hdr = {"A2A-Version": "1.0"}
    med = {}
    async with Client(mcp_url) as mcp:
        ui_cache: dict[str, str] = {}

        async def mcp_call():
            await mcp.call_tool("search_citations", {"query": "cache"})

        async def ui_first_load():
            await mcp.call_tool("search_citations", {"query": "cache"})
            await mcp.read_resource(UI_URI)

        async def ui_cached():
            await mcp.call_tool("search_citations", {"query": "cache"})
            if UI_URI not in ui_cache:
                ui_cache[UI_URI] = (await mcp.read_resource(UI_URI)).contents[0].text

        async def card_fetch_verify():
            r = await http.get(base + "/.well-known/agent-card.json")
            verifier(ParseDict(r.json(), AgentCard()))

        async def unary():
            r = await http.post(base + "/a2a/v1", json=rpc("SendMessage", "audit"), headers=hdr)
            assert r.json()["result"]["task"]["status"]["state"] == "TASK_STATE_COMPLETED"

        first_event: list[float] = []
        events_per_stream: list[int] = []

        async def streaming():
            t0, events = time.perf_counter(), []
            async with http.stream("POST", base + "/a2a/v1", json=rpc("SendStreamingMessage", "audit"),
                                   headers=hdr | {"Accept": "text/event-stream"}) as r:
                async for line in r.aiter_lines():
                    if line.startswith("data:"):
                        events.append((time.perf_counter() - t0) * 1000)
            first_event.append(events[0])
            events_per_stream.append(len(events))

        async def composed():
            r = await http.post(base + "/a2a/v1", json=rpc("SendMessage", "compose"), headers=hdr)
            task = r.json()["result"]["task"]
            hits = task["artifacts"][0]["parts"][0]["data"]["hits"]
            html = ui_cache.get(UI_URI) or (await mcp.read_resource(UI_URI)).contents[0].text
            ui_cache[UI_URI] = html
            payload = json.dumps({"jsonrpc": "2.0", "method": "ui/notifications/tool-result",
                                  "params": {"structuredContent": {"hits": hits}}})
            assert len(payload) > 0 and html

        print(f"Localhost, {N} timed calls after {WARMUP} warmup calls each; bytes are HTTP bodies, headers excluded.")
        med["mcp"] = summarize("MCP tools/call (JSON result)", *await measure(mcp_call, "mcp"))
        med["ui1"] = summarize("MCP tools/call + resources/read ui://", *await measure(ui_first_load, "ui1"))
        med["ui2"] = summarize("MCP tools/call, UI bundle cached", *await measure(ui_cached, "ui2"))
        med["card"] = summarize("A2A Agent Card GET + ES256 verify", *await measure(card_fetch_verify, "card"))
        t = []
        for _ in range(N):
            r = await http.get(base + "/.well-known/agent-card.json")
            card = ParseDict(r.json(), AgentCard())
            t0 = time.perf_counter()
            verifier(card)
            t.append((time.perf_counter() - t0) * 1000)
        print(f"{'  of which ES256 verify alone':<44} median={statistics.median(t):6.2f} ms")
        med["unary"] = summarize("A2A SendMessage (blocking, completed task)", *await measure(unary, "unary"))
        st, st_bytes = await measure(streaming, "stream")
        ttfe = first_event[WARMUP:WARMUP + N]
        med["ttfe"] = summarize("A2A SendStreamingMessage, first SSE event", ttfe, st_bytes)
        med["stream"] = summarize("A2A SendStreamingMessage, stream closed", st, st_bytes)
        print(f"{'  SSE events per stream':<44} {sorted(set(events_per_stream))}")
        med["compose"] = summarize("Composed: A2A -> MCP tool -> UI payload", *await measure(composed, "compose"))

    print()
    print(f"UI first load costs {med['ui1'] / med['ui2']:.2f}x a cached-UI call")
    print(f"first SSE event arrives at {100 * med['ttfe'] / med['stream']:.0f}% of the stream's duration")
    print(f"composed path = {med['compose'] / med['mcp']:.1f}x a direct MCP tool call")
    await http.aclose()
    for s in servers:
        s.should_exit = True


if __name__ == "__main__":
    asyncio.run(main())
