import asyncio
import json
import socket
import threading
import time
import httpx2
import uvicorn
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken, TokenVerifier
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import MCPServer


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class DemoTokenVerifier(TokenVerifier):
    """In-memory stand-in for JWT validation or RFC 7662 token introspection."""

    def __init__(self, tokens: dict[str, AccessToken]) -> None:
        self._tokens = tokens

    async def verify_token(self, token: str) -> AccessToken | None:
        return self._tokens.get(token)


def build_auth_app(resource_url: str) -> tuple[MCPServer, object]:
    now = int(time.time())
    tokens = {
        "tok-alice-valid": AccessToken(
            token="tok-alice-valid",
            client_id="https://client.example/oauth/metadata.json",
            scopes=["notes:read"],
            expires_at=now + 3600,
            resource=resource_url,
            subject="user:alice",
            claims={"iss": "https://auth.example.com"},
        ),
        "tok-wrong-audience": AccessToken(
            token="tok-wrong-audience",
            client_id="https://client.example/oauth/metadata.json",
            scopes=["notes:read"],
            expires_at=now + 3600,
            resource="https://other-mcp.example/mcp",  # RFC 8707 mismatch
            subject="user:alice",
            claims={"iss": "https://auth.example.com"},
        ),
        "tok-missing-scope": AccessToken(
            token="tok-missing-scope",
            client_id="https://client.example/oauth/metadata.json",
            scopes=["profile"],  # missing notes:read -> 403 insufficient_scope
            expires_at=now + 3600,
            resource=resource_url,
            subject="user:alice",
            claims={"iss": "https://auth.example.com"},
        ),
    }

    server = MCPServer(
        "protected-notes",
        token_verifier=DemoTokenVerifier(tokens),
        auth=AuthSettings(
            issuer_url="https://auth.example.com",
            resource_server_url=resource_url,
            required_scopes=["notes:read"],
            validate_token_resource=True,  # enforce RFC 8707 audience binding
        ),
    )

    @server.tool()
    def whoami() -> dict:
        """Return the authenticated caller's subject, scopes and resource binding."""
        tok = get_access_token()
        assert tok is not None
        return {"subject": tok.subject, "client_id": tok.client_id, "scopes": tok.scopes, "resource": tok.resource}

    app = server.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
    )
    return server, app


async def main() -> None:
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    resource_url = f"{base}/mcp"
    _, app = build_auth_app(resource_url)

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    uv = uvicorn.Server(config)
    thread = threading.Thread(target=uv.run, daemon=True)
    thread.start()
    while not uv.started:
        await asyncio.sleep(0.02)

    meta = {
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {},
        "io.modelcontextprotocol/clientInfo": {"name": "auth-demo", "version": "0.1"},
    }
    headers = {
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": "2026-07-28",
        "Mcp-Method": "server/discover",
    }
    discover = {"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": {"_meta": meta}}

    try:
        async with httpx2.AsyncClient() as http:
            # 1. No token -> 401 + WWW-Authenticate pointing to RFC 9728 metadata.
            r1 = await http.post(resource_url, headers=headers, json=discover)
            www_auth = r1.headers["www-authenticate"].replace(f":{port}", ":<port>")
            print(f"1. unauthenticated -> status={r1.status_code} www-authenticate={www_auth}")

            # 2. Fetch RFC 9728 Protected Resource Metadata.
            r_meta = await http.get(f"{base}/.well-known/oauth-protected-resource/mcp")
            prm = r_meta.json()
            prm["resource"] = prm["resource"].replace(f":{port}", ":<port>")
            print(f"2. RFC 9728 metadata -> status={r_meta.status_code} body={json.dumps(prm)}")

            # 3. Token minted for another MCP server (wrong RFC 8707 resource) -> 401.
            r_aud = await http.post(
                resource_url,
                headers={**headers, "Authorization": "Bearer tok-wrong-audience"},
                json=discover,
            )
            print(f"3. wrong RFC 8707 resource -> status={r_aud.status_code} body={r_aud.text}")

            # 4. Token missing required scope -> 403 insufficient_scope (step-up trigger).
            r_scope = await http.post(
                resource_url,
                headers={**headers, "Authorization": "Bearer tok-missing-scope"},
                json=discover,
            )
            www_403 = r_scope.headers["www-authenticate"].replace(f":{port}", ":<port>")
            print(f"4. missing scope -> status={r_scope.status_code} www-authenticate={www_403}")

        # 5. Valid audience-bound token attached via SDK streamable_http_client.
        async with httpx2.AsyncClient(headers={"Authorization": "Bearer tok-alice-valid"}) as authed_http:
            async with Client(streamable_http_client(resource_url, http_client=authed_http)) as client:
                res = await client.call_tool("whoami", {})
                info = json.loads(res.content[0].text)
                info["resource"] = info["resource"].replace(f":{port}", ":<port>")
                print(f"5. valid OAuth token -> {json.dumps(info)}")
    finally:
        uv.should_exit = True
        thread.join(timeout=5)


if __name__ == "__main__":
    asyncio.run(main())
