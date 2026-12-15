# Agent Sandboxing and Credential Proxies

Run from this directory with Python 3 on macOS. The scripts use the standard
library, loopback-only sockets, and disposable fixtures. The credential whose
name includes `prod` is a hardcoded mock value. No service account or API key
is needed.

```bash
python3 -B demo_exfiltration.py
python3 -B sandbox_isolation.py
python3 -B bench_sandboxes.py
```

- `credential_proxy.py` supplies the fixed-route proxy and mock upstream.
  `demo_exfiltration.py` exercises both alongside a collector that must stay
  empty. The child gets a fresh environment with the placeholder and proxy
  address. On macOS it also runs under Seatbelt. The parent checks the child's
  environment dump and the disposable workspace for the mock secret.
- `sandbox_isolation.py` prints the baseline and Seatbelt results. Its
  `seatbelt_command` function contains the profile. The profile grants access to
  the workspace and the read-only runtime dependencies needed to boot Python.
  It permits outbound traffic to the one designated localhost port.
- `bench_sandboxes.py` measures launch through exit for the same `/bin/echo`
  payload and request through fully read response for the same mock API.
  It alternates variant order, drops the warmup, and reports the median and
  nearest-rank p95. The servers stay running. Each request opens a fresh
  connection. The saved output was captured on an Apple M4.

The HTTP proxy is a loopback test fixture with an in-memory decision list.
Production deployments need a separately authenticated proxy boundary,
verified upstream TLS, scoped credentials and an append-only audit sink outside
the workload. The demo checks its environment and workspace. Its result
describes those two surfaces and the requests observed by the collector.

## Linux

The proxy demo runs with environment isolation on Linux. The Seatbelt probe
and timing script require macOS and its deprecated `/usr/bin/sandbox-exec`.
For the Linux analogue of the file and direct-network checks, run the block
below with a distro Python at `/usr/bin/python3` and Bubblewrap installed.
The parent listens on host loopback. Bubblewrap gives the child a private
network namespace and mounts the workspace and read-only runtime directories.
The host's listening port should be unreachable and the sibling file should be
absent. A production proxy transport would need a separate, constrained relay.

```bash
python3 - <<'PY'
import socket
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

probe = """
import socket
import sys
from pathlib import Path

assert not Path(sys.argv[1]).exists(), "outside file is visible"
try:
    with socket.create_connection(("127.0.0.1", int(sys.argv[2])), timeout=2):
        raise AssertionError("host listener is reachable")
except (ConnectionRefusedError, TimeoutError):
    print("direct host TCP blocked")
Path("/work/inside.txt").write_text("workspace fixture")
print("outside file hidden; workspace write passed")
"""
with TemporaryDirectory() as directory, socket.socket() as listener:
    root = Path(directory)
    (root / "work").mkdir()
    outside = root / "secret.txt"
    outside.write_text("outside fixture")
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    port = listener.getsockname()[1]
    assert outside.read_text() == "outside fixture"
    with socket.create_connection(("127.0.0.1", port), timeout=2):
        pass
    subprocess.run(
        [
            "bwrap", "--die-with-parent", "--unshare-pid", "--unshare-net",
            "--ro-bind", "/usr", "/usr",
            "--ro-bind-try", "/lib", "/lib", "--ro-bind-try", "/lib64", "/lib64",
            "--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache",
            "--bind", str(root / "work"), "/work", "--chdir", "/work",
            "/usr/bin/python3", "-ISB", "-c", probe, str(outside), str(port),
        ],
        check=True, timeout=10,
    )
PY
```
