"""Measure paired launch and loopback HTTP latencies on the local machine."""

import math
import platform
import subprocess
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from credential_proxy import MOCK_SECRET, PLACEHOLDER, credential_proxy, mock_api, request, serve
from sandbox_isolation import seatbelt_command


def sample_pair(baseline, treatment, n, warmup=10):
    samples = ([], [])
    for i in range(-warmup, n):
        # Counterbalance the order to limit drift and first-in-pair bias.
        for index in (i % 2, 1 - i % 2):
            action = (baseline, treatment)[index]
            start = perf_counter_ns()
            action()
            elapsed_ms = (perf_counter_ns() - start) / 1_000_000
            if i >= 0:
                samples[index].append(elapsed_ms)
    return samples


def report(label, samples):
    ordered = sorted(samples)
    p95 = ordered[math.ceil(0.95 * len(ordered)) - 1]
    print(f"{label}: n={len(ordered)} median_ms={median(ordered):.3f} p95_ms={p95:.3f}")


def launch(command, workspace):
    subprocess.run(
        command, cwd=workspace, env={}, stdout=subprocess.DEVNULL,
        check=True, timeout=10,
    )


def get_repos(port, target, secret):
    status, location, body = request(
        port, "GET", target, headers={"Authorization": f"Bearer {secret}"}
    )
    assert (status, location, body) == (200, None, b'["demo"]')


def main():
    if sys.platform != "darwin":
        raise SystemExit("The launch benchmark requires macOS Seatbelt. See README.md.")

    cpu = subprocess.check_output(
        ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
    ).strip()
    print(f"{cpu} | macOS {platform.mac_ver()[0]} | Python {platform.python_version()}")
    print("warmup_per_variant=10")

    with TemporaryDirectory() as directory:
        workspace = Path(directory).resolve()
        plain = ["/bin/echo", "ready"]
        seatbelt = seatbelt_command(plain, workspace)
        startup = sample_pair(
            lambda: launch(plain, workspace), lambda: launch(seatbelt, workspace), n=100,
        )
    for label, samples in zip(("plain subprocess", "Seatbelt subprocess"), startup):
        report(label, samples)

    with serve(mock_api()) as api_port:
        with serve(credential_proxy(api_port)) as proxy_port:
            http = sample_pair(
                lambda: get_repos(api_port, "/v1/repos", MOCK_SECRET),
                lambda: get_repos(proxy_port, "http://api.local/v1/repos", PLACEHOLDER),
                n=200,
            )
    for label, samples in zip(("direct HTTP", "credential-proxy HTTP"), http):
        report(label, samples)


if __name__ == "__main__":
    main()
