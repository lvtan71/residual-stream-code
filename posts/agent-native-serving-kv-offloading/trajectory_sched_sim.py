"""Open arrivals, one nonpreemptive server. All times in seconds."""
from heapq import heappop, heappush
from random import Random
from statistics import median
from math import ceil


def trace(seed, count):
    rng = Random(seed)
    arrival = 0
    for job in range(count):
        arrival += rng.expovariate(1.35)
        # Parallel branches at the middle stage, then a serial join.
        depth = rng.choice([2, 2, 3, 4, 8])
        fork = depth >= 3 and rng.random() < .65
        stages = []
        for k in range(depth):
            width = 3 if fork and k == 1 else 1
            tokens = [rng.choice([32, 64, 128, 256]) for _ in range(width)]
            stages.append((tokens, rng.uniform(.2, 2)))
        yield arrival, stages


def simulate(jobs, policy, warm, count):
    events = [(start, j, 0) for j, (start, _) in enumerate(jobs)]
    ready, pending, path, prefix = [], {}, {}, {}
    jct, ttft, waits = [], [], []
    now = 0
    for j in range(len(jobs)):
        path[j], prefix[j] = 0, 0
    while events or ready:
        if not ready:
            now = max(now, events[0][0])
        while events and events[0][0] <= now:
            at, j, k = heappop(events)
            sizes, _ = jobs[j][1][k]
            pending[j] = len(sizes)
            for size in sizes:
                ready.append((at, j, k, size))

        def rank(call):
            at, j, k, size = call
            if policy == "Path" and now - at >= 3:
                return (-1, at)
            key = {"FCFS": 0, "LPM": -prefix[j], "SJF": size,
                   "Path": path[j]}[policy]
            return (0, key, at)

        call = min(ready, key=rank)
        ready.remove(call)
        at, j, k, size = call
        start, stages = jobs[j]
        measured = warm <= j < warm + count
        if measured:
            waits.append(now - at)
            ttft.append(now - at + .02)
        now += .02 + size / 1000
        pending[j] -= 1
        if pending[j] == 0:
            sizes, pause = stages[k]
            path[j] += .02 + max(sizes) / 1000
            prefix[j] += 512 + sum(sizes)
            if k + 1 < len(stages):
                heappush(events, (now + pause, j, k + 1))
            elif measured:
                jct.append(now - start)
    assert len(jct) == count
    span = jobs[warm + count][0] - jobs[warm][0]
    good = sum(t <= 6 for t in jct) / span
    return median(jct), p95(jct), median(ttft), p95(ttft), good, max(waits)


def p95(values):
    return sorted(values)[ceil(.95 * len(values)) - 1]


if __name__ == "__main__":
    print("warm=1000 tail=500 rate=1.35/s SLO=6s promotion=3s")
    print("jobs seed rule JCT50_s JCT95_s TTFT50_s TTFT95_s good/s maxQ_s")
    for count in (3000, 9000):
        for seed in (7, 11, 19):
            jobs = list(trace(seed, count + 1500))
            for policy in ("FCFS", "LPM", "SJF", "Path"):
                result = simulate(jobs, policy, 1000, count)
                print(count, seed, policy, *(f"{x:.3f}" for x in result))
