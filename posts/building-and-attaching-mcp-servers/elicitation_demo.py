import asyncio
import json
import secrets
import socket
import threading
import time
import httpx2
import mcp_types as types
import uvicorn
from starlette.requests import Request
from starlette.responses import JSONResponse
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken, TokenVerifier
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.request_state import RequestStateSecurity

# Shared AES-256-GCM sealing key so any replica in a stateless fleet can unseal
# requestState minted by another replica (deterministic here for reproducibility).
SEALING_KEY = b"demo-32-byte-request-state-key!!"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class StaticVerifier(TokenVerifier):
    def __init__(self, tokens: dict[str, AccessToken]) -> None:
        self._tokens = tokens

    async def verify_token(self, token: str) -> AccessToken | None:
        return self._tokens.get(token)


def build_elicitation_app(base: str, resource_url: str):
    now = int(time.time())
    tokens = {
        "tok-alice": AccessToken(
            token="tok-alice",
            client_id="demo-client",
            scopes=["ops:write"],
            expires_at=now + 3600,
            resource=resource_url,
            subject="user:alice",
            claims={"iss": "https://auth.example.com"},
        ),
        "tok-bob": AccessToken(
            token="tok-bob",
            client_id="demo-client",
            scopes=["ops:write"],
            expires_at=now + 3600,
            resource=resource_url,
            subject="user:bob",
            claims={"iss": "https://auth.example.com"},
        ),
    }

    # Server-side state for URL-mode out-of-band credential binding.
    pending_connects: dict[str, dict[str, str]] = {}
    linked_secrets: dict[tuple[str, str], str] = {}

    server = MCPServer(
        "deploy-ops",
        token_verifier=StaticVerifier(tokens),
        auth=AuthSettings(
            issuer_url="https://auth.example.com",
            resource_server_url=resource_url,
            required_scopes=["ops:write"],
            validate_token_resource=True,
        ),
        request_state_security=RequestStateSecurity(keys=[SEALING_KEY], ttl=300.0),
    )

    @server.custom_route("/connect", methods=["POST"])
    async def connect_third_party_page(request: Request) -> JSONResponse:
        """Out-of-band HTTPS endpoint where a user submits a third-party secret.

        Binds the browser session's authenticated user (`X-Browser-Session-Sub`)
        to the MCP subject (`sub`) that initiated the elicitation, defeating
        session-fixation / phishing where Alice tricks Bob into opening her link.
        """
        state_id = request.query_params.get("state", "")
        pending = pending_connects.get(state_id)
        if not pending:
            return JSONResponse({"error": "unknown_state"}, status_code=404)
        browser_sub = request.headers.get("x-browser-session-sub")
        if browser_sub != pending["subject"]:
            return JSONResponse(
                {"error": "subject_mismatch", "detail": "Browser user does not match MCP caller"},
                status_code=403,
            )
        body = await request.json()
        linked_secrets[(pending["subject"], pending["provider"])] = body["api_key"]
        pending_connects.pop(state_id, None)
        return JSONResponse({"status": "linked", "provider": pending["provider"]})

    @server.tool()
    async def deploy_service(service: str, ctx: Context) -> dict | types.InputRequiredResult:
        """Deploy a service after form-mode MRTR elicitation for environment and replicas."""
        if ctx.input_responses is None:
            schema = {
                "type": "object",
                "properties": {
                    "environment": {
                        "type": "string",
                        "title": "Target environment",
                        "enum": ["staging", "production"],
                        "default": "staging",
                    },
                    "replicas": {"type": "integer", "title": "Replica count", "minimum": 1, "maximum": 10},
                },
                "required": ["environment", "replicas"],
            }
            return types.InputRequiredResult(
                input_requests={
                    "deploy_confirm": types.ElicitRequest(
                        params=types.ElicitRequestFormParams(
                            mode="form",
                            message=f"Choose target environment and replica count for {service}.",
                            requested_schema=schema,
                        )
                    )
                },
                request_state=json.dumps({"service": service, "step": "awaiting_confirm"}),
            )

        state = json.loads(ctx.request_state or "{}")
        reply = ctx.input_responses["deploy_confirm"]
        if not isinstance(reply, types.ElicitResult) or reply.action != "accept":
            action = reply.action if isinstance(reply, types.ElicitResult) else "error"
            return {"status": action, "service": state["service"]}
        content = reply.content or {}
        return {
            "status": "deployed",
            "service": state["service"],
            "environment": content["environment"],
            "replicas": content["replicas"],
        }

    @server.tool()
    async def check_provider_quota(provider: str, ctx: Context) -> dict | types.InputRequiredResult:
        """Use a user's third-party API key; elicit it out-of-band via URL mode if missing."""
        tok = get_access_token()
        assert tok is not None and tok.subject is not None
        secret = linked_secrets.get((tok.subject, provider))
        if secret is not None:
            return {"provider": provider, "subject": tok.subject, "quota_remaining": 4200, "secret_in_mcp": False}

        if ctx.input_responses is not None:
            reply = ctx.input_responses.get("link_account")
            if isinstance(reply, types.ElicitResult) and reply.action != "accept":
                return {"provider": provider, "status": reply.action}
            return {"provider": provider, "status": "not_linked_yet"}

        connect_id = secrets.token_urlsafe(12)
        pending_connects[connect_id] = {"subject": tok.subject, "provider": provider}
        return types.InputRequiredResult(
            input_requests={
                "link_account": types.ElicitRequest(
                    params=types.ElicitRequestURLParams(
                        mode="url",
                        message=f"Sign in to link your {provider} API key directly with deploy-ops.",
                        url=f"{base}/connect?state={connect_id}",
                    )
                )
            },
            request_state=json.dumps({"provider": provider, "connect_id": connect_id}),
        )

    app = server.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
    )
    return app


async def main() -> None:
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    resource_url = f"{base}/mcp"
    app = build_elicitation_app(base, resource_url)

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    uv = uvicorn.Server(config)
    thread = threading.Thread(target=uv.run, daemon=True)
    thread.start()
    while not uv.started:
        await asyncio.sleep(0.02)

    meta = {
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {"elicitation": {"form": {}, "url": {}}},
        "io.modelcontextprotocol/clientInfo": {"name": "elicit-demo", "version": "0.1"},
    }
    base_headers = {
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": "2026-07-28",
        "Mcp-Method": "tools/call",
        "Mcp-Name": "deploy_service",
    }

    try:
        # 1. Raw MRTR wire trace (Form mode) + requestState tamper & cross-user replay checks.
        async with httpx2.AsyncClient() as http:
            alice_h = {**base_headers, "Authorization": "Bearer tok-alice"}
            bob_h = {**base_headers, "Authorization": "Bearer tok-bob"}

            round1_req = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "deploy_service", "arguments": {"service": "billing-api"}, "_meta": meta},
            }
            r1 = (await http.post(resource_url, headers=alice_h, json=round1_req)).json()["result"]
            sealed_state = r1["requestState"]
            req_keys = list(r1["inputRequests"].keys())
            print(
                f"1a. MRTR round 1 -> resultType={r1['resultType']} "
                f"inputRequests={req_keys} sealed_requestState_len={len(sealed_state)}"
            )

            # Tamper with 1 character of sealed AES-256-GCM requestState.
            bad_char = "A" if sealed_state[-1] != "A" else "B"
            tampered_req = {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "deploy_service",
                    "arguments": {"service": "billing-api"},
                    "inputResponses": {"deploy_confirm": {"action": "accept", "content": {"environment": "staging", "replicas": 2}}},
                    "requestState": sealed_state[:-1] + bad_char,
                    "_meta": meta,
                },
            }
            r_tamper = (await http.post(resource_url, headers=alice_h, json=tampered_req)).json()["error"]
            print(f"1b. tampered requestState -> code={r_tamper['code']} message={r_tamper['message']!r}")

            # Cross-user replay: Bob tries to echo Alice's valid sealed requestState.
            replay_req = {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "deploy_service",
                    "arguments": {"service": "billing-api"},
                    "inputResponses": {"deploy_confirm": {"action": "accept", "content": {"environment": "staging", "replicas": 2}}},
                    "requestState": sealed_state,
                    "_meta": meta,
                },
            }
            r_replay = (await http.post(resource_url, headers=bob_h, json=replay_req)).json()["error"]
            print(f"1c. cross-user replay (bob using alice state) -> code={r_replay['code']} message={r_replay['message']!r}")

            # Valid Round 2 retry under a fresh JSON-RPC id (id=4).
            round2_req = {**replay_req, "id": 4}
            r2 = (await http.post(resource_url, headers=alice_h, json=round2_req)).json()["result"]
            print(f"1d. MRTR round 2 (id=4) -> resultType={r2['resultType']} content={r2['content'][0]['text']}")

        # 2. High-level SDK Client driving Form mode (decline path) automatically.
        async def decline_callback(_ctx, params):
            return types.ElicitResult(action="decline")

        async with httpx2.AsyncClient(headers={"Authorization": "Bearer tok-alice"}) as alice_http:
            async with Client(
                streamable_http_client(resource_url, http_client=alice_http),
                elicitation_callback=decline_callback,
            ) as client:
                declined = await client.call_tool("deploy_service", {"service": "billing-api"})
                print(f"2. SDK form decline -> {declined.content[0].text}")

        # 3. URL mode out-of-band credential flow + phishing defense + zero-leak wire check.
        secret_value = "sk-live-secret-999"
        mcp_wire_frames: list[bytes] = []

        async def record_request(request: httpx2.Request) -> None:
            mcp_wire_frames.append(await request.aread())

        async def record_response(response: httpx2.Response) -> None:
            mcp_wire_frames.append(await response.aread())

        async def url_callback(_ctx, params):
            assert isinstance(params, types.ElicitRequestURLParams)
            async with httpx2.AsyncClient() as browser:
                # Phishing check: Bob opens Alice's URL with Bob's browser session -> 403.
                r_phish = await browser.post(
                    params.url,
                    headers={"X-Browser-Session-Sub": "user:bob"},
                    json={"api_key": "sk-bob-stolen"},
                )
                print(f"3a. phishing attempt (bob on alice URL) -> status={r_phish.status_code} body={r_phish.text}")

                # Legitimate user Alice submits the secret directly to the server's /connect page.
                r_link = await browser.post(
                    params.url,
                    headers={"X-Browser-Session-Sub": "user:alice"},
                    json={"api_key": secret_value},
                )
                print(f"3b. out-of-band connect (alice) -> status={r_link.status_code} body={r_link.text}")
            return types.ElicitResult(action="accept")  # URL mode accept carries no content

        async with httpx2.AsyncClient(
            headers={"Authorization": "Bearer tok-alice"},
            event_hooks={"request": [record_request], "response": [record_response]},
        ) as alice_http:
            async with Client(
                streamable_http_client(resource_url, http_client=alice_http),
                elicitation_callback=url_callback,
            ) as client:
                quota = await client.call_tool("check_provider_quota", {"provider": "acme-cloud"})
                leaked = any(secret_value.encode() in frame for frame in mcp_wire_frames)
                print(
                    f"3c. URL-mode retry result -> {quota.content[0].text} "
                    f"(mcp_frames_inspected={len(mcp_wire_frames)}, secret_in_mcp_frames={leaked})"
                )
    finally:
        uv.should_exit = True
        thread.join(timeout=5)


if __name__ == "__main__":
    asyncio.run(main())
