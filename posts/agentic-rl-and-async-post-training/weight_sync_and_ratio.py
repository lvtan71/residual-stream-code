"""Two costs of separating rollout from training.

1. Weight sync: time to move BF16 weights to the rollout engines, at the
   one-direction link rates used in Distributed Training from the Inside.
2. Train-inference mismatch: how small per-token log-prob differences between
   the inference engine and the trainer compound into importance ratios at the
   token level, the raw sequence level, and GSPO's length-normalized level.
"""

import numpy as np

GB = 1e9
LINKS = {                       # one direction, before protocol overhead
    "NVLink, H100 SXM": 450 * GB,
    "400 Gb/s IB/RoCE, 1 port": 400e9 / 8,
    "400 Gb/s IB/RoCE, 8 ports": 8 * 400e9 / 8,   # one port per GPU, sharded
}


def weight_sync():
    print("BF16 weight transfer, lower bound = bytes / one-direction bandwidth")
    print(f"{'model':<6}{'bytes':>9}  " + "".join(f"{k:>28}" for k in LINKS))
    for name, params in [("8B", 8e9), ("70B", 70e9)]:
        nbytes = 2 * params
        cells = "".join(f"{nbytes / bw * 1000:>25,.1f} ms" for bw in LINKS.values())
        print(f"{name:<6}{nbytes / GB:>6.0f} GB  {cells}")


def ratios(sigma, T, n, rng):
    # per-token log pi_train - log pi_infer, independent N(0, sigma^2)
    d = rng.normal(0.0, sigma, size=(n, T))
    token = np.exp(d).ravel()                 # one ratio per token
    seq = np.exp(d.sum(axis=1))               # product over the sequence
    gspo = np.exp(d.mean(axis=1))             # geometric mean (GSPO)
    return token, seq, gspo


def ess(w):
    return w.sum() ** 2 / (len(w) * (w ** 2).sum())   # normalized, 1 = no loss


def mismatch():
    rng = np.random.default_rng(0)
    n = 4000
    print()
    print(f"importance ratios under train-inference mismatch, {n:,} sequences per row")
    print(f"{'sigma':>6}{'T':>6} {'level':<9}{'p95':>9}{'max':>11}{'ESS/N':>8}"
          f"{'ESS/N exact':>13}{'outside 0.8-1.2':>17}")
    for sigma in (0.005, 0.02):
        for T in (64, 512, 4096):
            token, seq, gspo = ratios(sigma, T, n, rng)
            # lognormal with log-sd s has E[w]^2 / E[w^2] = exp(-s^2)
            exact = {"token": sigma ** 2, "sequence": sigma ** 2 * T,
                     "GSPO": sigma ** 2 / T}
            for level, w in (("token", token), ("sequence", seq), ("GSPO", gspo)):
                out = np.mean((w < 0.8) | (w > 1.2))
                print(f"{sigma:>6}{T:>6} {level:<9}{np.quantile(w, 0.95):>9.4f}"
                      f"{w.max():>11.4f}{ess(w):>8.4f}{np.exp(-exact[level]):>13.4f}"
                      f"{out:>17.2%}")


if __name__ == "__main__":
    weight_sync()
    mismatch()
