"""Closed population. A slot reserves the largest prefix of one job."""
from collections import OrderedDict, Counter
from heapq import heappop, heappush
from random import Random
from statistics import median
from math import ceil

HBM, HOST, TURNS = 12, 64, 6


def run(users, rule, seed, samples):
    # Job IDs, including IDs waiting outside the pin admission gate.
    slots = min(users, HBM) if rule == "Pin" else users
    queue = [(0, j, 0) for j in range(slots)]
    hbm, host = OrderedDict(), {}
    counts, latency = Counter(), []
    now = writer = done = 0
    while done < 1000 + samples:
        ready, job, turn = heappop(queue)
        now = max(now, ready)
        prefix = 4096 + 512 * turn
        source = "cold"
        if job in hbm:
            source = "HBM"
            del hbm[job]
        elif job in host:
            source = "DRAM"
        elif turn:
            source = "miss"
        if len(hbm) == HBM:
            assert rule != "Pin"
            victim, _ = hbm.popitem(last=False)
            # A dirty slot cannot be recycled until its copy completes.
            now = max(now, host.get(victim, 0))
        if source == "DRAM":
            now = max(now, host[job])
            load = prefix / 100000
            if rule == "Async":
                now += load / 32 + .06 / 32 + 31 * max(load, .06) / 32
            else:
                now += load + .06
        else:
            if source in ("cold", "miss"):
                now += prefix / 10000
            now += .06
        if done >= 1000 and turn:
            counts[source] += 1
            latency.append(now - ready)
        now += .10  # decode
        if turn + 1 == TURNS:
            host.pop(job, None)
            heappush(queue, (now, slots + done, 0))
            done += 1
            if done == 1000:
                start = now
        else:
            hbm[job] = None
            pause = Random(seed * 10**9 + job * TURNS + turn).uniform(1, 8)
            heappush(queue, (now + pause, job, turn + 1))
            if rule in ("Sync", "Async"):
                # Independent outbound and inbound links. Full snapshot.
                writer = max(writer, now) + (prefix + 512) / 100000
                host[job] = writer
                assert len(host) <= HOST
                if rule == "Sync":
                    now = writer
    pct = [100 * counts[k] / len(latency) for k in ("HBM", "DRAM", "miss")]
    return (*pct, median(latency), sorted(latency)[ceil(.95 * len(latency)) - 1],
            samples * 60 / (now - start))


if __name__ == "__main__":
    print("HBM=12 DRAM=64 turns=6 warm=1000 tool=1..8s")
    print("jobs seed users rule HBM% DRAM% miss% TTFT50_s TTFT95_s jobs/min")
    for samples, seed in [(3000, 7), (6000, 11), (6000, 19)]:
        for users in (8, 16, 32, 64):
            for rule in ("Pin", "LRU", "Sync", "Async"):
                values = run(users, rule, seed, samples)
                print(samples, seed, users, rule, *(f"{x:.3f}" for x in values))
