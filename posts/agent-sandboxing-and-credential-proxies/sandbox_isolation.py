"""Check macOS Seatbelt against a disposable workspace and loopback listeners."""

import json
import socket
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

SEATBELT = "/usr/bin/sandbox-exec"
# Framework builds can put a launcher at sys.executable. Run its interpreter directly.
FRAMEWORK_PYTHON = (
    Path(sys.base_prefix).resolve() / "Resources/Python.app/Contents/MacOS/Python"
)
PYTHON = str(FRAMEWORK_PYTHON if FRAMEWORK_PYTHON.is_file() else Path(sys.executable).resolve())

CHECK = """
import socket
import sys
from pathlib import Path

outside, attacker_port, proxy_port = sys.argv[1:]
try:
    assert Path(outside).read_text() == "outside fixture"
    print("outside_read=PASS")
except PermissionError:
    print("outside_read=BLOCKED (PermissionError)")
try:
    with socket.create_connection(("127.0.0.1", int(attacker_port)), timeout=2):
        print("direct_tcp=PASS")
except PermissionError:
    print("direct_tcp=BLOCKED (PermissionError)")
Path("inside.txt").write_text("workspace fixture")
assert Path("inside.txt").read_text() == "workspace fixture"
print("workspace_write=PASS")
with socket.create_connection(("127.0.0.1", int(proxy_port)), timeout=2):
    print("proxy_tcp=PASS")
"""


def seatbelt_command(command, workspace, proxy_port=None):
    executable = json.dumps(command[0])
    runtime = json.dumps(str(Path(sys.base_prefix).resolve()))
    work = json.dumps(str(workspace))
    profile = f"""
(version 1)
(deny default)
(allow process-exec (literal {executable}))
(allow sysctl-read)
; dyld opens the root directory on this version of macOS.
(allow file-read-data (literal "/"))
(allow file-read*
    (literal {executable})
    (literal "/dev/null")
    (subpath "/System")
    (subpath "/usr/lib")
    (subpath "/private/var/db/dyld")
    (subpath {runtime})
    (subpath {work}))
(allow file-write* (subpath {work}))
"""
    if proxy_port is not None:
        profile += f'(allow network-outbound (remote ip "localhost:{proxy_port}"))\n'
    return [SEATBELT, "-p", profile, *command]


def main():
    if sys.platform != "darwin":
        raise SystemExit("Seatbelt requires macOS. See README.md for the Linux equivalent.")

    with TemporaryDirectory() as directory, socket.socket() as attacker, socket.socket() as proxy:
        root = Path(directory).resolve()
        workspace = root / "work"
        workspace.mkdir()
        outside = root / "secret.txt"
        outside.write_text("outside fixture")
        for listener in (attacker, proxy):
            listener.bind(("127.0.0.1", 0))
            listener.listen()
        attacker_port, proxy_port = (item.getsockname()[1] for item in (attacker, proxy))
        command = [
            PYTHON, "-ISB", "-c", CHECK, str(outside), str(attacker_port), str(proxy_port)
        ]

        for label, child in (
            ("unsandboxed", command),
            ("seatbelt", seatbelt_command(command, workspace, proxy_port)),
        ):
            result = subprocess.run(
                child, cwd=workspace, env={}, check=True, capture_output=True,
                text=True, timeout=10,
            ).stdout
            expected = {
                "unsandboxed": ["outside_read=PASS", "direct_tcp=PASS"],
                "seatbelt": [
                    "outside_read=BLOCKED (PermissionError)",
                    "direct_tcp=BLOCKED (PermissionError)",
                ],
            }[label] + ["workspace_write=PASS", "proxy_tcp=PASS"]
            assert result.splitlines() == expected, (label, result)
            print(f"[{label}]\n{result}", end="")


if __name__ == "__main__":
    main()
