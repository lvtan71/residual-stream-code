"""Ideal state and payload counts, decimal GB. See README for the boundaries."""
from fractions import Fraction as Q

# Nominal parameters (billions), layers, width, expert layers
models = [(8, 32, 4096, 0), (70, 80, 8192, 0), (671, 61, 7168, 58)]
dp = 8
tokens = 4096


def state(params, stage, dp):
    weights = 2 * params / (dp if stage >= 3 else 1)
    gradients = 2 * params / (dp if stage >= 2 else 1)
    optimizer = 12 * params / (dp if stage >= 1 else 1)
    return weights, gradients, optimizer


def sent(params, stage, group):
    # One forward/backward, BF16, ring, send side only.
    return (3 if stage == 3 else 2) * 2 * params * (group - 1) / group


def show(model, name, stage, tp=1, pp=1, cp=1, ep=1):
    size, layers, width, moe_layers = model
    # EP subdivides DP. Each expert has dp/ep replicas to shard over.
    routed = Q(3 * width * 2048 * 256 * moe_layers, 10**9)
    dense = (size - routed) / (tp * pp)
    experts = routed / (tp * pp * ep)
    shards = [(dense, dp), (experts, dp // ep)]
    w, g, o = map(sum, zip(*(state(n, stage, d) for n, d in shards)))
    traffic = sum(sent(n, stage, d) for n, d in shards)
    # One saved BF16 layer input, sequence-parallel, per micro-batch.
    activations = Q(2 * tokens * width * layers, 10**9 * tp * pp * cp)
    sent_gb = f"{float(traffic):.9f}".rstrip("0").rstrip(".")
    print(f"{name:8} {float(w):7g} {float(g):7g} {float(o):8g}"
          f" {float(w+g+o):7g} {float(activations):.9f} {sent_gb}")
    if cp > 1:
        # Separate forward payloads: full-width K and V proxy, no GQA/MLA.
        local = Q(2 * tokens * width, 10**9 * tp * cp)
        ring = 2 * local * (cp - 1) * layers / pp
        # One activation per TP all-gather or reduce-scatter, four per layer.
        sp = 4 * local * (tp - 1) * layers / pp
        edge = local
        # Dispatch after TP all-gather, combine before TP reduce-scatter.
        dispatch = 2 * local * tp * 8 * (ep - 1) / ep * moe_layers / pp
        print("forward GB: TP/SP %.9f  PP/edge %.9f  CP %.9f  EP %.9f"
              % (sp, edge, ring, dispatch))


for model in models:
    size, _, _, moe_layers = model
    print(f"{size}B, GB per rank: weights, gradients, optimizer, state, saved, DP sent")
    for stage, name in enumerate(["DDP", "ZeRO-1", "ZeRO-2", "FSDP2"]):
        show(model, name, stage)
    show(model, "2D", 3, tp=2)
    show(model, "3D", 3, tp=2, pp=2)
    show(model, "5D", 3, tp=2, pp=2, cp=2, ep=4 if moe_layers else 1)

# DeepSeek-V3 Table 2, synthetic chunk times, no speedup credited to overlap.
p, m = 8, 32
f, b, w, pair = 1, 2, 1, 3
busy = m * (f + b)
for name, idle in [("1F1B", (p - 1) * (f + b)),
                   ("DualPipe", (p // 2 - 1) * (pair + b - 3 * w))]:
    print(f"{name} p={p} m={m} busy={busy} idle={idle} bubble={idle/(busy+idle):.2%}")

# Five iterations, three square matrix products per iteration, one update.
d, batch_tokens = 4096, 2**22
print(f"Muon extra matmul FLOPs / training FLOPs: {5*6*d**3/(6*d*d*batch_tokens):.4%}")
