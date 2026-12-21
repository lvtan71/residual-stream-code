"""Logical cache payload. Source fields copied from pinned configs for offline runs."""
from fractions import Fraction
from random import Random

MIB = 2**20

# https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/resolve/9c7f2fbe84465e40164a94cc16cd30b6999b0cc7/config.json
NEXT = dict(
    num_hidden_layers=48,
    num_key_value_heads=2,
    max_position_embeddings=262144,
    head_dim=256,
    full_attention_interval=4,
    linear_key_head_dim=128,
    linear_value_head_dim=128,
    linear_num_key_heads=16,
    linear_num_value_heads=32,
    linear_conv_kernel_dim=4,
)

# https://huggingface.co/nvidia/Nemotron-H-8B-Base-8K/resolve/94ea861e008c2dfced3e8e1302094024077aa04e/config.json
NEM = dict(
    num_hidden_layers=52,
    num_key_value_heads=8,
    max_position_embeddings=8192,
    attention_head_dim=128,
    hybrid_override_pattern='M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M-',
    mamba_num_heads=128,
    mamba_head_dim=64,
    ssm_state_size=128,
    n_groups=8,
    conv_kernel=4,
)

# https://huggingface.co/Qwen/Qwen3-32B/resolve/9216db5781bf21249d130ec9da846c4624c16137/config.json
BASE = dict(
    num_hidden_layers=64,
    num_key_value_heads=8,
    max_position_embeddings=40960,
    head_dim=128,
)


def shapes():
    q, h = NEXT, NEM
    full = q["num_hidden_layers"] // q["full_attention_interval"]
    linear = q["num_hidden_layers"] - full
    kd, vd = q["linear_key_head_dim"], q["linear_value_head_dim"]
    vwidth = vd * q["linear_num_value_heads"]
    conv = 2 * kd * q["linear_num_key_heads"] + vwidth
    pattern = h["hybrid_override_pattern"]
    assert len(pattern) == h["num_hidden_layers"]
    width = h["mamba_num_heads"] * h["mamba_head_dim"]
    state = h["ssm_state_size"]
    channels = width + 2 * h["n_groups"] * state
    # Name, BF16 KV bytes/token, temporal elements, convolution elements
    yield "GQA", 4 * BASE["num_hidden_layers"] * BASE["num_key_value_heads"] * BASE["head_dim"], 0, 0
    yield ("Next", 4 * full * q["num_key_value_heads"] * q["head_dim"],
           linear * vwidth * kd, linear * conv * (q["linear_conv_kernel_dim"] - 1))
    yield ("Nem", 4 * pattern.count("*") * h["num_key_value_heads"] * h["attention_head_dim"],
           pattern.count("M") * width * state, pattern.count("M") * channels * (h["conv_kernel"] - 1))


def trace(snapshot):
    rng = Random(8)
    turns = [rng.randint(128, 1024) for _ in range(64)]
    print("seed=8 turns=64 new=128..1024")
    print("K peak_MiB mean_tail saved_pct")
    for interval in (None, 64, 256, 1024, 4096):
        prefix = reused = total = slots = 0
        for new in turns:
            reused += slots * (interval or 0)
            total += prefix + new
            prefix += new
            slots = prefix // interval if interval else 0
        tail = (total - prefix - reused) / len(turns)
        print(interval or "none", slots * snapshot / MIB, f"{tail:.2f} {100*reused/total:.2f}")
    print("draft extra_slots extra_MiB replay_bound_with_one_backup")
    for k in (1, 4, 8):
        print(k, k, k * snapshot / MIB, k - 1)


if __name__ == "__main__":
    base, *hybrids = shapes()
    lengths = [1024 * i for i in (1, 4, 16, 64, 128, 256)]
    print("model bytes/token fixed_MiB L* MiB@1K 4K 16K 64K 128K 256K")
    print("GQA", base[1], 0, "-", *(base[1]*n//MIB for n in lengths))
    for name, slope, temporal, conv in hybrids:
        for dtype, size in (("BF16", 2), ("FP32", 4)):
            fixed = size * temporal + 2 * conv
            crossing = Fraction(fixed, base[1] - slope)
            print(name + "-" + dtype, slope, fixed/MIB, crossing,
                  *((fixed + n*slope)/MIB for n in lengths))
    trace(2 * sum(hybrids[0][2:]))
