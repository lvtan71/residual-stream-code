"""A2A v1.0 delegation on localhost: a signed Agent Card, a streamed task that
pauses for input, cancellation, push-notification SSRF screening and per-owner
task scoping.

The remote agent is built on the official Python SDK (a2a-sdk 1.4.1). The lead
side talks raw JSON-RPC over HTTP and parses the SSE stream by hand, so the
output shows what crosses the wire.
"""

import asyncio
import base64
import copy
import json
import logging
import socket
import threading
import time

import httpx
import uvicorn
from cryptography.hazmat.primitives.asymmetric import ec
from google.protobuf.json_format import ParseDict
from jwt.algorithms import ECAlgorithm
from jwt.api_jwk import PyJWK
from starlette.applications import Starlette
from starlette.authentication import AuthCredentials, AuthenticationBackend, SimpleUser
from starlette.middleware import Middleware
from starlette.middleware.authentication import AuthenticationMiddleware
from starlette.responses import JSONResponse

from a2a.helpers.proto_helpers import new_data_part, new_task_from_user_message, new_text_message
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.request_handlers.default_request_handler_v2 import DefaultRequestHandlerV2
from a2a.server.routes.agent_card_routes import create_agent_card_routes
from a2a.server.routes.jsonrpc_routes import create_jsonrpc_routes
from a2a.server.tasks import InMemoryPushNotificationConfigStore, InMemoryTaskStore, TaskUpdater
from a2a.types import AgentCard, Role
from a2a.utils._jcs import canonicalize
from a2a.utils.push_url_validator import validate_push_notification_url
from a2a.utils.signing import (
    InvalidSignaturesError,
    NoSignatureError,
    _canonicalize_agent_card,
    create_agent_card_signer,
    create_signature_verifier,
)

logging.disable(logging.WARNING)

KID = "citation-auditor-2026-12"
# Fixed demo keys so every run signs with the same key pair. Never hard-code a real key.
SIGNING_KEY = ec.derive_private_key(0x5EED_A2A_0001, ec.SECP256R1())
OTHER_KEY = ec.derive_private_key(0x5EED_A2A_0002, ec.SECP256R1())
TOKENS = {"tok-lead-alice": "alice", "tok-bob": "bob"}  # bearer token -> user


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ---------------------------------------------------------------- remote agent
class CitationAuditor(AgentExecutor):
    """Checks a post's citations; pauses when a claim has two candidate sources."""

    async def execute(self, context: RequestContext, event_queue) -> None:
        task = context.current_task
        if task is None:  # first message: publish the Task before any update
            task = new_task_from_user_message(context.message)
            await event_queue.enqueue_event(task)
        up = TaskUpdater(event_queue, task.id, task.context_id)
        text = context.get_user_input()

        if text.startswith("audit all posts"):  # long job, used for cancellation
            await up.start_work(up.new_agent_message([new_data_part({"progress": 0})]))
            for i in range(1, 10_000):
                await asyncio.sleep(0.02)
                await up.update_status(2, up.new_agent_message([new_data_part({"progress": i})]))
            return

        if task.status.state == 6:  # TASK_STATE_INPUT_REQUIRED: this is the answer
            await up.start_work()
            canonical = text.split(":", 1)[1].strip()
            audit = {
                "post": "prompt-caching",
                "claims_checked": 3,
                "verified": 2,
                "fixed": [{"claim": 2, "cite": f"/posts/{canonical}/"}],
            }
            await up.add_artifact([new_data_part(audit)], name="citation-audit.json")
            await up.complete()
            return

        await up.start_work(new_text_message("reading 3 cited claims", role=Role.ROLE_AGENT))
        await up.requires_input(
            new_text_message(
                "claim 2 matches kv-cache-explained and paged-attention-explained; which is canonical?",
                role=Role.ROLE_AGENT,
            )
        )

    async def cancel(self, context: RequestContext, event_queue) -> None:
        up = TaskUpdater(event_queue, context.task_id, context.context_id)
        await up.cancel()


class BearerBackend(AuthenticationBackend):
    async def authenticate(self, conn):
        auth = conn.headers.get("authorization", "")
        user = TOKENS.get(auth.removeprefix("Bearer "))
        return (AuthCredentials(["authenticated"]), SimpleUser(user)) if user else None


class RequireAuthOnRpc:
    """Every JSON-RPC call needs a bearer token; the public card does not."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"].startswith("/a2a/"):
            if not scope["user"].is_authenticated:
                resp = JSONResponse(
                    {"error": "unauthenticated"},
                    status_code=401,
                    headers={"WWW-Authenticate": 'Bearer realm="citation-auditor"'},
                )
                return await resp(scope, receive, send)
        await self.app(scope, receive, send)


def build_cards(base: str) -> tuple[AgentCard, AgentCard]:
    card_json = {
        "name": "citation-auditor",
        "description": "Audits a blog post's citations against the notes corpus.",
        "supportedInterfaces": [
            {"url": f"{base}/a2a/v1", "protocolBinding": "JSONRPC", "protocolVersion": "1.0"}
        ],
        "version": "1.0.0",
        "capabilities": {"streaming": True, "pushNotifications": True, "extendedAgentCard": True},
        "securitySchemes": {"bearer": {"httpAuthSecurityScheme": {"scheme": "Bearer"}}},
        "securityRequirements": [{"schemes": {"bearer": {}}}],
        "defaultInputModes": ["text/plain"],
        "defaultOutputModes": ["application/json"],
        "skills": [
            {
                "id": "audit-citations",
                "name": "Audit citations",
                "description": "Check each cited claim and return a JSON audit.",
                "tags": ["citations", "audit"],
            }
        ],
    }
    public = ParseDict(card_json, AgentCard())
    extended = AgentCard()
    extended.CopyFrom(public)
    extended.skills.add(
        id="audit-drafts",
        name="Audit unpublished drafts",
        description="Same audit over drafts the caller may read.",
        tags=["drafts"],
    )
    signer = create_agent_card_signer(
        signing_key=PyJWK(json.loads(ECAlgorithm.to_jwk(SIGNING_KEY)), "ES256"),
        protected_header={"alg": "ES256", "typ": "JOSE", "kid": KID},
    )
    return signer(public), signer(extended)


def start_remote_agent(port: int) -> uvicorn.Server:
    base = f"http://127.0.0.1:{port}"
    public, extended = build_cards(base)
    store, push_store = InMemoryTaskStore(), InMemoryPushNotificationConfigStore()

    def handler(validator):
        return DefaultRequestHandlerV2(
            agent_executor=CitationAuditor(),
            task_store=store,
            agent_card=public,
            push_config_store=push_store,
            extended_agent_card=extended,
            push_url_validator=validator,
        )

    routes = (
        create_agent_card_routes(public)
        + create_jsonrpc_routes(handler(validate_push_notification_url), "/a2a/v1")
        # The SDK's default is no URL screening; this second endpoint shows what that admits.
        + create_jsonrpc_routes(handler(None), "/a2a/unscreened")
    )
    app = Starlette(
        routes=routes,
        middleware=[Middleware(AuthenticationMiddleware, backend=BearerBackend()), Middleware(RequireAuthOnRpc)],
    )
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.02)
    return server


# ------------------------------------------------------------------ lead side
class Wire:
    def __init__(self, base: str):
        self.base, self.http, self.n = base, httpx.Client(timeout=10), 0
        self.labels: dict[str, str] = {}

    def label(self, kind: str, ident: str) -> str:
        return self.labels.setdefault(ident, f"{kind}{sum(v[0] == kind for v in self.labels.values()) + 1}")

    def rpc(self, method: str, params: dict, token="tok-lead-alice", path="/a2a/v1"):
        self.n += 1
        headers = {"A2A-Version": "1.0", "Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        body = {"jsonrpc": "2.0", "id": self.n, "method": method, "params": params}
        r = self.http.post(self.base + path, json=body, headers=headers)
        return r.status_code, (r.json() if r.headers.get("content-type", "").startswith("application/json") else r.text)

    def stream(self, params: dict):
        """SendStreamingMessage: yield each SSE `data:` payload's StreamResponse."""
        self.n += 1
        body = {"jsonrpc": "2.0", "id": self.n, "method": "SendStreamingMessage", "params": params}
        headers = {"A2A-Version": "1.0", "Authorization": "Bearer tok-lead-alice", "Accept": "text/event-stream"}
        with self.http.stream("POST", self.base + "/a2a/v1", json=body, headers=headers) as r:
            assert r.headers["content-type"].startswith("text/event-stream")
            for line in r.iter_lines():
                if line.startswith("data:"):
                    yield json.loads(line[5:])["result"]


def describe(ev: dict, wire: Wire) -> str:
    (kind, obj), = ev.items()
    if kind == "task":
        return f"task            id={wire.label('T', obj['id'])} context={wire.label('C', obj['contextId'])} {obj['status']['state']}"
    if kind == "statusUpdate":
        msg = obj["status"].get("message", {}).get("parts", [{}])[0].get("text", "")
        return f"statusUpdate    {obj['status']['state']:<26} {msg}".rstrip()
    if kind == "artifactUpdate":
        art = obj["artifact"]
        return f"artifactUpdate  {art['name']} {json.dumps(art['parts'][0]['data'], separators=(',', ':'), sort_keys=True)}"
    return kind


def verify(card_json: dict, public_key) -> str:
    def key_provider(kid, jku):
        if kid != KID:  # pinned key store: only this kid is trusted
            raise InvalidSignaturesError(f"unknown kid {kid}")
        return PyJWK(json.loads(ECAlgorithm.to_jwk(public_key)), "ES256")

    card = ParseDict(card_json, AgentCard(), ignore_unknown_fields=False)
    try:
        create_signature_verifier(key_provider, ["ES256"])(card)
        return "PASS"
    except NoSignatureError:
        return "FAIL: no signature"
    except InvalidSignaturesError:
        return "FAIL: signature mismatch"


def main() -> None:
    port = free_port()
    server = start_remote_agent(port)
    base = f"http://127.0.0.1:{port}"
    wire = Wire(base)
    msg = lambda text, mid, **ids: {"message": {"role": "ROLE_USER", "parts": [{"text": text}], "messageId": mid, **ids}}

    print("== 1. Discovery and trust")
    r = wire.http.get(base + "/.well-known/agent-card.json")
    card = r.json()
    sig = card["signatures"][0]
    header = json.loads(base64.urlsafe_b64decode(sig["protected"] + "=="))
    payload = _canonicalize_agent_card(ParseDict(card, AgentCard()))
    print(f"GET /.well-known/agent-card.json -> {r.status_code}, {len(r.content)} bytes, ETag {r.headers['etag'] != ''}")
    print(f"protected header: {json.dumps(header, separators=(',', ':'))}")
    print(f"JCS payload signed: {len(payload.encode())} bytes, starts {payload[:58]}")
    print(f"verify with pinned key:          {verify(card, SIGNING_KEY.public_key())}")
    tampered = copy.deepcopy(card)
    tampered["description"] = tampered["description"].replace("blog", "blot")  # one byte
    print(f"verify after 1-byte edit:        {verify(tampered, SIGNING_KEY.public_key())}")
    print(f"verify with another key:         {verify(card, OTHER_KEY.public_key())}")
    stripped = {k: v for k, v in card.items() if k != "signatures"}
    print(f"verify with signatures removed:  {verify(stripped, SIGNING_KEY.public_key())}")
    assert canonicalize({"b": 1, "a": [True, None]}) == '{"a":[true,null],"b":1}'

    status, _ = wire.rpc("GetExtendedAgentCard", {}, token=None)
    print(f"GetExtendedAgentCard, no token:   HTTP {status}")
    status, body = wire.rpc("GetExtendedAgentCard", {})
    ext = body["result"]
    print(f"GetExtendedAgentCard, bearer:     HTTP {status}, skills {[s['id'] for s in ext['skills']]}, {verify(ext, SIGNING_KEY.public_key())}")

    print("\n== 2. A task that pauses for input (SendStreamingMessage, SSE)")
    events = list(wire.stream(msg("audit citations in prompt-caching", "m-1")))
    for i, ev in enumerate(events, 1):
        print(f"  event {i}: {describe(ev, wire)}")
    task_id = events[0]["task"]["id"]
    context_id = events[0]["task"]["contextId"]
    print("stream closed at TASK_STATE_INPUT_REQUIRED; lead answers with the same taskId and contextId")
    resumed = list(wire.stream(msg("canonical: kv-cache-explained", "m-2", taskId=task_id, contextId=context_id)))
    for i, ev in enumerate(resumed, len(events) + 1):
        print(f"  event {i}: {describe(ev, wire)}")
    first = next(iter(resumed[0].values()))
    print(f"same task: {first.get('id', first.get('taskId')) == task_id}, same context: {first['contextId'] == context_id}")
    _, g1 = wire.rpc("GetTask", {"id": task_id})
    _, g2 = wire.rpc("GetTask", {"id": task_id})
    t = g1["result"]
    print(f"GetTask: {t['status']['state']}, artifacts {len(t['artifacts'])}, history {len(t.get('history', []))} messages, repeat identical {g1['result'] == g2['result']}")
    _, late = wire.rpc("SendMessage", msg("one more thing", "m-3", taskId=task_id))
    print(f"SendMessage to the completed task: error {late['error']['code']} {late['error']['message'].replace(task_id, 'T1')}")

    print("\n== 3. Cancellation, push-notification URLs and task scoping")
    params = msg("audit all posts", "m-4") | {"configuration": {"returnImmediately": True}}
    _, sent = wire.rpc("SendMessage", params)
    slow = sent["result"]["task"]
    print(f"SendMessage(returnImmediately): {wire.label('T', slow['id'])} {slow['status']['state']}")
    time.sleep(0.1)
    hooks = [
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.7/hook",
        "http://127.0.0.1:9/hook",
        "file:///etc/passwd",
    ]
    for path in ("/a2a/v1", "/a2a/unscreened"):
        verdicts = []
        for url in hooks:
            _, b = wire.rpc("CreateTaskPushNotificationConfig", {"taskId": slow["id"], "url": url, "token": "hook-secret"}, path=path)
            verdicts.append("accepted" if "result" in b else f"rejected {b['error']['code']}")
        print(f"push configs via {path:<16} " + ", ".join(f"{u.split('/')[2] or 'file'}: {v}" for u, v in zip(hooks, verdicts)))
    _, mine = wire.rpc("GetTask", {"id": slow["id"]})
    _, theirs = wire.rpc("GetTask", {"id": slow["id"]}, token="tok-bob")
    _, guess = wire.rpc("GetTask", {"id": "00000000-0000-4000-8000-000000000000"})
    print(f"GetTask as alice: {mine['result']['status']['state']}; as bob: error {theirs['error']['code']}; random id: error {guess['error']['code']}")
    _, c1 = wire.rpc("CancelTask", {"id": slow["id"]})
    print(f"CancelTask: {c1['result']['status']['state']}")
    _, c2 = wire.rpc("CancelTask", {"id": slow["id"]})
    print(f"CancelTask again: error {c2['error']['code']} {c2['error']['message']}")
    print(f"\nJSON-RPC requests sent: {wire.n}")
    server.should_exit = True


if __name__ == "__main__":
    main()
