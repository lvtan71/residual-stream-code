"""Synchronous colocated RL vs asynchronous disaggregated RL on 16 GPUs.

A discrete-event simulation with an equal GPU budget. Stdlib only.

- Colocated synchronous: all 16 GPUs generate one batch, wait for its slowest
  episode, reshard weights, then train together on that batch.
- Disaggregated asynchronous: rollout GPUs (12 or 8) generate continuously,
  trainer GPUs (4 or 8) train whenever a batch is ready, with training time
  scaled linearly by GPU count, and each new weight version pauses all
  GPUs while it loads. Admission follows AReaL's staleness rule,
  floor((N_r - 1) / B) <= i + eta.

Each GPU-second of the 16-GPU budget is assigned to one of: generating
(a rollout slot holds an episode), training, sync (resharding or weight
loading) and idle. The shares sum to 100%.
"""

import heapq
import math
import random
import statistics

GPUS = 16
SLOTS_PER_GPU = 16          # concurrent episodes one rollout GPU holds
BATCH = 256                 # trajectories per training step (32 prompts x G = 8)
TRAIN_16 = 15.0             # seconds for one training step on 16 GPUs
RESHARD = 5.0               # colocated switch: reshard weights, swap KV memory
SPLITS = [(12, 4), (8, 8)]   # (rollout GPUs, trainer GPUs); AReaL used 3:1
WEIGHT_LOAD = 2.0           # async: publish a version, all GPUs pause
STEPS, WARMUP = 300, 50
SEEDS = [0, 1, 2, 3, 4]


def lognormal(rng, median, sigma):
    return median * math.exp(sigma * rng.gauss(0.0, 1.0))


def single_turn(rng):
    # one generation call, no tools: a light tail
    return lognormal(rng, 12.0, 0.2)


def multi_turn(rng, tool_sigma):
    # 1 + Geometric turns (capped at 8); each turn generates, then waits on a
    # tool (search, code check). The last turn writes the answer, no tool call.
    turns = 1
    while turns < 8 and rng.random() < 0.6:
        turns += 1
    t = 0.0
    for k in range(turns):
        t += lognormal(rng, 4.0, 0.3)
        if k < turns - 1:
            t += min(lognormal(rng, 1.5, tool_sigma), 120.0)  # sandbox timeout
    return t


REGIMES = {
    "single-turn, light tail": single_turn,
    "multi-turn, moderate tail": lambda rng: multi_turn(rng, 0.8),
    "multi-turn, heavy tail": lambda rng: multi_turn(rng, 1.6),
}


def sync_colocated(rng, sample):
    acc = {"gen": 0.0, "train": 0.0, "sync": 0.0, "idle": 0.0, "wall": 0.0}
    for step in range(STEPS):
        lat = [sample(rng) for _ in range(BATCH)]
        barrier = max(lat)                       # every slot waits for the slowest
        gen = sum(lat) / SLOTS_PER_GPU           # GPU-seconds spent generating
        if step < WARMUP:
            continue
        acc["gen"] += gen
        acc["idle"] += GPUS * barrier - gen
        acc["sync"] += GPUS * RESHARD
        acc["train"] += GPUS * TRAIN_16
        acc["wall"] += barrier + RESHARD + TRAIN_16
    acc["steps"] = STEPS - WARMUP
    acc["stale"] = [0]
    return acc


def async_disaggregated(rng, sample, eta, rollout_gpus, trainer_gpus):
    slots = rollout_gpus * SLOTS_PER_GPU
    train_time = TRAIN_16 * GPUS / trainer_gpus
    t = 0.0                  # wall clock
    roll = 0.0               # rollout clock: stops while weights load
    paused_until = 0.0
    running = []             # heap of (rollout-clock finish, start version)
    done = []                # heap of (start version, finish wall time)
    started = version = 0
    train_end = None
    stale = []
    acc = {"gen": 0.0, "train": 0.0, "sync": 0.0, "idle": 0.0, "wall": 0.0}
    mark = None

    while version < STEPS:
        # admit new episodes while slots are free and the staleness rule allows
        if t >= paused_until:
            while len(running) < slots and started // BATCH <= version + eta:
                heapq.heappush(running, (roll + sample(rng), version))
                started += 1
            if train_end is None and len(done) >= BATCH:
                batch = [heapq.heappop(done) for _ in range(BATCH)]   # oldest first
                if version >= WARMUP:
                    stale += [version - v for v, _ in batch]
                train_end = t + train_time

        # next event: an episode finishes, training ends, or a pause ends
        cands = []
        if running:
            gap = running[0][0] - roll
            cands.append((paused_until if t < paused_until else t) + gap)
        if train_end is not None:
            cands.append(train_end)
        if t < paused_until:
            cands.append(paused_until)
        nxt = min(cands)
        dt = nxt - t

        # charge the interval [t, nxt) to the four GPU-time buckets
        paused = t < paused_until
        busy = len(running)
        if paused:
            acc["sync"] += rollout_gpus * dt
        else:
            acc["gen"] += busy / SLOTS_PER_GPU * dt
            acc["idle"] += (slots - busy) / SLOTS_PER_GPU * dt
            roll += dt
        if train_end is not None:
            acc["train"] += trainer_gpus * dt
        elif paused:
            acc["sync"] += trainer_gpus * dt         # trainer sends the weights
        else:
            acc["idle"] += trainer_gpus * dt         # trainer waits for a batch
        acc["wall"] += dt
        t = nxt

        while running and running[0][0] <= roll + 1e-7:
            _, v = heapq.heappop(running)
            heapq.heappush(done, (v, t))
        if train_end is not None and t >= train_end - 1e-7:
            train_end = None
            version += 1
            paused_until = t + WEIGHT_LOAD
            if version == WARMUP:                    # start measuring here
                mark = dict(acc)
    for k in ("gen", "train", "sync", "idle", "wall"):
        acc[k] -= mark[k]
    acc["steps"] = STEPS - WARMUP
    acc["stale"] = stale
    return acc


def summarize(runs):
    rows = []
    for a in runs:
        total = a["gen"] + a["train"] + a["sync"] + a["idle"]
        assert abs(total - GPUS * a["wall"]) < 1e-6 * total   # every GPU-second counted once
        rows.append({
            "traj_h": a["steps"] * BATCH / a["wall"] * 3600,
            "gen": 100 * a["gen"] / total,
            "train": 100 * a["train"] / total,
            "sync": 100 * a["sync"] / total,
            "idle": 100 * a["idle"] / total,
            "stale_mean": statistics.mean(a["stale"]),
            "stale_max": max(a["stale"]),
        })
    return rows


def main():
    print(f"{GPUS} GPUs, batch {BATCH} trajectories, {SLOTS_PER_GPU} slots per rollout GPU, "
          f"train {TRAIN_16:g} s on 16 GPUs (x16/n on n), reshard {RESHARD:g} s, "
          f"weight load {WEIGHT_LOAD:g} s")
    print(f"{STEPS} training steps per run, first {WARMUP} discarded, seeds {SEEDS}")
    for name, sample in REGIMES.items():
        rng = random.Random(1234)
        lat = sorted(sample(rng) for _ in range(100_000))
        p50, p99 = lat[50_000], lat[99_000]
        print()
        print(f"[{name}] episode latency p50 {p50:.1f} s, p99 {p99:.1f} s, "
              f"p99/p50 {p99 / p50:.2f}, median batch max "
              f"{statistics.median(max(sample(rng) for _ in range(BATCH)) for _ in range(400)):.1f} s")
        print(f"{'system':<24}{'traj/hour':>16}{'gen%':>7}{'train%':>8}{'sync%':>7}"
              f"{'idle%':>7}{'stale mean':>12}{'max':>5}")
        systems = [("sync colocated 16", lambda r: sync_colocated(r, sample))]
        for (ro, tr), etas in zip(SPLITS, [(0, 1, 4), (1, 4)]):
            for eta in etas:
                systems.append((f"async {ro}+{tr}, eta={eta}",
                                lambda r, e=eta, a=ro, b=tr: async_disaggregated(r, sample, e, a, b)))
        for label, run in systems:
            rows = summarize([run(random.Random(s)) for s in SEEDS])
            th = [r["traj_h"] for r in rows]
            m = {k: statistics.mean(r[k] for r in rows) for k in rows[0]}
            print(f"{label:<24}{statistics.mean(th):>9,.0f} ± {statistics.stdev(th):>4,.0f}"
                  f"{m['gen']:>7.1f}{m['train']:>8.1f}{m['sync']:>7.1f}{m['idle']:>7.1f}"
                  f"{m['stale_mean']:>12.2f}{max(r['stale_max'] for r in rows):>5}")


if __name__ == "__main__":
    main()
