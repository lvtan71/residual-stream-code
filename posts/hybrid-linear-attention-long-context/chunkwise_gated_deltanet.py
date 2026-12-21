"""One square head on one CPU thread, including chunk preparation."""
import statistics
import time
import torch
from torch.nn.functional import normalize


def recurrent(q, k, v, a, b):
    s = q.new_zeros(q.size(1), q.size(1))
    out = []
    for qi, ki, vi, ai, bi in zip(q, k, v, a, b):
        s = ai * s
        s = s + torch.outer(bi * (vi - s @ ki), ki)
        out.append(s @ qi)
    return torch.stack(out), s


def chunked(q, k, v, a, b, C=64):
    n, d = q.shape
    q, k, v = (x.view(-1, C, d) for x in (q, k, v))
    g = a.view(-1, C, 1).cumprod(1)
    b = b.view(-1, C, 1)
    ratio = g / g.mT
    L = (b * (k @ k.mT) * ratio).tril(-1)
    T = torch.linalg.solve_triangular(L, torch.cat((b * g * k, b * v), -1),
                                      upper=False, unitriangular=True)
    W, U = T.split(d, dim=-1)
    A = ((q @ k.mT) * ratio).tril()
    tail = k * (g[:, -1:] / g)
    s = q.new_zeros(d, d)
    out = []
    for i in range(n // C):
        R = U[i] - W[i] @ s.T
        out.append((g[i] * q[i]) @ s.T + A[i] @ R)
        s = g[i, -1] * s + R.T @ tail[i]
    return torch.cat(out), s


def dense(q, k, v, a, b):
    scores = (q @ k.T) / q.size(1)**0.5
    mask = torch.ones_like(scores, dtype=torch.bool).triu(1)
    return scores.masked_fill_(mask, -torch.inf).softmax(1) @ v


def inputs(n, d=64):
    return (normalize(torch.randn(n, d)), normalize(torch.randn(n, d)),
            torch.randn(n, d), .96 + .04 * torch.rand(n), torch.rand(n))


def timed(fn, args):
    fn(*args)
    samples = []
    for _ in range(7):
        start = time.perf_counter()
        fn(*args)
        samples.append(1000 * (time.perf_counter() - start))
    return statistics.median(samples)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(8)
    print(torch.__version__, "CPU threads=1 seed=8 width=64 n_check=4096")
    data = inputs(4096)
    print("dtype C max_output max_state")
    for dtype, tol in [(torch.float64, 1e-12), (torch.float32, 1e-5)]:
        args = tuple(x.to(dtype) for x in data)
        ref = recurrent(*args)
        for C in (16, 32, 64, 128):
            errors = [(x-y).abs().max().item() for x, y in zip(ref, chunked(*args, C))]
            print(dtype, C, *(f"{e:.3e}" for e in errors))
            assert max(errors) < tol
    print("FP32 C=64 warmup=1 median_ms=7")
    print("pass n recurrent chunk dense rec/chunk")
    for run in (1, 2):
        for n in (256, 512, 1024, 2048, 4096):
            args = tuple(x[:n] for x in data)
            r, c, f = [timed(fn, args) for fn in (recurrent, chunked, dense)]
            print(run, n, f"{r:.3f} {c:.3f} {f:.3f} {r/c:.2f}")
