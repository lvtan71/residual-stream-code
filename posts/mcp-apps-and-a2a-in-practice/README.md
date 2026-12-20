# MCP Apps and A2A in Practice

Companion scripts for [MCP Apps and A2A in Practice: Sandboxed Tool UIs and Cross-Framework Delegation](https://residual-stream.lvtan71.workers.dev/posts/mcp-apps-and-a2a-in-practice/).

Run in this directory, in order. Everything runs on `127.0.0.1` and `localhost`: no model, no API key, no external network call from the scripts. The first `uv` invocation of each line may download dependencies, and the browser test needs Playwright's Chromium once.

```sh
uv run --no-project --python 3.12 --with playwright==1.61.0 playwright install chromium
uv run --no-project --python 3.12 --with mcp==2.3.0 --with playwright==1.61.0 python mcp_app_sandbox_demo.py > mcp_app_sandbox_demo.out
uv run --no-project --python 3.12 --with "a2a-sdk[http-server,signing]==1.4.1" --with uvicorn==0.58.0 python a2a_delegation_demo.py > a2a_delegation_demo.out
uv run --no-project --python 3.12 --with mcp==2.3.0 --with "a2a-sdk[http-server,signing]==1.4.1" python protocol_overhead_bench.py > protocol_overhead_bench.out
```

`protocol_overhead_bench_rerun.out` is a second run of the last line, kept to show how much the timings move between runs.

Reference run: Apple M4, macOS 27.3, Python 3.12.13, `mcp` 2.3.0, `a2a-sdk` 1.4.1, Playwright 1.61.0 with headless Chromium 149. The MCP App demo takes about 2 s, the A2A demo under 1 s and the benchmark about 5 s. The two demos print no timings and no random identifiers; rerunning them reproduced both files byte for byte. The benchmark's timings vary from run to run; its byte counts do not.

## Versions the scripts follow

- MCP Apps: SEP-1865, stable specification `2026-01-26` in `modelcontextprotocol/ext-apps` (`specification/2026-01-26/apps.mdx`), extension id `io.modelcontextprotocol/ui`. The draft specification relaxes the double-iframe requirement; the security requirements tested here are in both.
- MCP core: specification `2026-07-28` through the Python SDK `mcp` 2.3.0, stateless Streamable HTTP with JSON responses.
- A2A: specification v1.0 (tag `v1.0.1` of `a2aproject/A2A`), JSON-RPC binding, through the official Python SDK `a2a-sdk` 1.4.1.

## What `mcp_app_sandbox_demo.py` does

- An MCP server with three tools: `search_citations` (`visibility: ["model", "app"]`, linked to `ui://notebook/citation-explorer`), `open_note` (`["app"]`) and `publish_post` (`["model"]`). The UI resource has MIME type `text/html;profile=mcp-app` and declares one `connectDomains` origin.
- A Python host lists the tools, gives the model only the ones whose visibility includes `model`, reads the UI resource and builds the Content-Security-Policy with the construction in the spec's "Content Security Policy Enforcement" section.
- Four small web servers stand in for the browser side: the host page (`http://127.0.0.1:<port>`, sets a cookie and a `localStorage` token, both readable by script on purpose), a host-controlled sandbox origin (`http://localhost:<port>`, serves the view with the CSP header), a declared API origin, and an undeclared "exfiltration" origin that counts the requests it receives.
- Headless Chromium loads the host page three ways: the view on the separate sandbox origin with `sandbox="allow-scripts allow-same-origin"` (the spec's requirement), the view on the host's own origin with the same flags, and the view on the host's origin with `allow-scripts` only (an opaque origin).
- The view is untrusted. It tries to read the host's cookie and token, reach `frameElement`, use its own storage, call `parent.fetch` to the exfiltration origin, fetch the declared and the undeclared origin, load an image from the undeclared origin, complete the `ui/initialize` handshake, render the tool result, call an app-only and a model-only tool through the host, and push text with `ui/update-model-context`.
- "Carrying host secrets" counts the host-to-view and view-to-host messages whose JSON contains the cookie or token value.

Simplifications: one MCP server and one view; the host bridge is a page script plus a Python endpoint, not a production host; the host's own MCP connection has no OAuth (the point tested is that the view never holds the host's credentials, whatever they are). The cookie is not `HttpOnly` so that a same-origin escape can read it; with `HttpOnly` the escape still reads `localStorage` and still calls `parent.fetch`.

## What `a2a_delegation_demo.py` does

- A remote `citation-auditor` agent on the SDK's `DefaultRequestHandlerV2`, `InMemoryTaskStore` and Starlette routes. Its Agent Card is signed with ES256 by the SDK's `create_agent_card_signer` (JCS, RFC 8785, then JWS, RFC 7515). The key is derived from a fixed integer so every run signs with the same key pair; ECDSA signatures still differ per run, so the output does not print them.
- Every JSON-RPC call needs a bearer token (Starlette `AuthenticationMiddleware`); the public card at `/.well-known/agent-card.json` does not. Two tokens map to two users, `alice` and `bob`. The SDK's task store keys tasks by the authenticated user.
- The lead side uses `httpx` and parses `data:` lines of the SSE stream itself. Task and context IDs are printed as `T1`, `C1`.
- Push-notification URLs go to two endpoints that share one task store: `/a2a/v1` passes the SDK's `validate_push_notification_url` as `push_url_validator`; `/a2a/unscreened` uses the SDK's default, which is no screening.

## What `protocol_overhead_bench.py` measures

- 200 timed operations after 20 warmup operations for each path; median and p95 (the value at index `int(0.95 * 199)` of the sorted samples).
- Bytes are HTTP request and response bodies counted by an ASGI middleware on every server, divided by the number of operations. Headers, TCP and TLS are excluded.
- The UI resource is a synthetic 24 KB single-file view. "Cached" means the host keeps the HTML after the first `resources/read`.
- The agent and the tool answer at once. The streaming path emits four events (task, working, artifact, completed). The composed path is one A2A `SendMessage` whose executor makes one MCP `tools/call` over a persistent client, then the lead builds a `ui/notifications/tool-result` payload with the cached view.
- Servers run in background threads of the same process as the client and share its interpreter. There is no network round trip, no TLS and no model inference.
