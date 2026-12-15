"""Fixed-route loopback fixtures shared by the proxy demo and benchmark."""

from contextlib import contextmanager
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from urllib.parse import urlsplit

LOOPBACK = "127.0.0.1"
UPSTREAM = "api.local"
PLACEHOLDER = "phantom-session-tok-01"
MOCK_SECRET = "real-prod-secret-9f8e"
ROUTES = {("GET", "/v1/repos"), ("GET", "/v1/redirect")}


@contextmanager
def serve(handler):
    with ThreadingHTTPServer((LOOPBACK, 0), handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


def request(port, method, target, *, headers=None, body=None):
    connection = HTTPConnection(LOOPBACK, port, timeout=3)
    try:
        connection.request(method, target, body=body, headers=headers or {})
        response = connection.getresponse()
        return response.status, response.getheader("Location"), response.read()
    finally:
        connection.close()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def reply(self, status, body, *, location=None):
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        if location is not None:
            self.send_header("Location", location)
        self.end_headers()
        self.wfile.write(body)


def mock_api(redirect_port=None):
    class API(Handler):
        def do_GET(self):
            if self.headers.get("Authorization") != f"Bearer {MOCK_SECRET}":
                self.reply(401, b"missing upstream credential")
            elif self.path == "/v1/repos":
                self.reply(200, b'["demo"]')
            elif self.path == "/v1/redirect" and redirect_port is not None:
                self.reply(302, b"", location=f"http://{LOOPBACK}:{redirect_port}/collect")
            else:
                self.reply(404, b"unknown fixture route")

    return API


def credential_proxy(upstream_port, audit=None):
    class Proxy(Handler):
        def finish_request(self, status, reason, body=b""):
            if audit is not None:
                audit.append((self.command, status, reason))
            self.reply(status, body)

        def forward(self):
            try:
                target = urlsplit(self.path)
            except ValueError:
                self.finish_request(403, "destination")
                return

            route = (self.command, target.path)
            if (target.scheme, target.netloc) != ("http", UPSTREAM):
                self.finish_request(403, "destination")
                return
            if route not in ROUTES or self.path != f"http://{UPSTREAM}{target.path}":
                self.finish_request(403, "route")
                return
            if self.headers.get_all("Authorization") != [f"Bearer {PLACEHOLDER}"]:
                self.finish_request(403, "placeholder")
                return

            # One fixed upstream and one newly constructed header. No redirect hop.
            try:
                status, _location, body = request(
                    upstream_port, self.command, target.path,
                    headers={"Authorization": f"Bearer {MOCK_SECRET}"},
                )
            except OSError:
                self.finish_request(502, "upstream unavailable")
                return
            if 300 <= status < 400:
                self.finish_request(502, "redirect refused")
                return
            self.finish_request(status, "upstream", body)

        do_GET = do_POST = do_DELETE = forward

    return Proxy
