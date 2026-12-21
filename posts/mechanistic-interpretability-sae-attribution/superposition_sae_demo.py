import torch as t
from torch.nn.functional import normalize

t.set_num_threads(1)
t.manual_seed(7)
M, d, D = 24, 6, 32


def sample(p, n=512):
    return (t.rand(n, M) < p) * t.rand(n, M)


def fit(params, loss, steps):
    opt = t.optim.Adam(params, lr=0.01 if steps == 3000 else 0.002)
    for _ in range(steps):
        opt.zero_grad()
        loss().backward()
        opt.step()


print("p capacity mean_nearest_abs_cos loads(|unit component|>=0.3)")
for p in [0.5, 0.05]:
    w = t.nn.Parameter(t.randn(M, d) * 0.1)
    b = t.nn.Parameter(t.zeros(M))

    def task():
        x = sample(p)
        return ((x @ w @ w.T + b).relu() - x).square().mean()

    fit([w, b], task, 3000)
    W = w.detach()
    u = normalize(W[W.norm(dim=1) > 0.5])
    near = (u @ u.T).abs().fill_diagonal_(0).amax(1)
    print(p, len(u), f"{near.mean():.4f}", (u.abs() >= 0.3).sum(0).tolist())

x = sample(p, 20000)
h = x @ W
print(f"true L0 {x.count_nonzero()/len(x):.4f}")
print("seed method L0 recovered mean_cos ratio R2 dead")
for seed in range(3):
    for method in ["L1", "TopK", "JumpReLU"]:
        t.manual_seed(seed)
        A = t.nn.Parameter(normalize(t.randn(d, D), dim=0))
        B = t.nn.Parameter(A.T.detach().clone())
        bias = t.nn.Parameter(t.full((D,), -0.25))
        logtheta = t.nn.Parameter(t.full((D,), -1.6))

        def encode(h):
            z = (h @ A + bias).relu()
            if method == "L1":
                return z, 0.2 * z
            if method == "TopK":
                v, i = z.topk(2)
                return t.zeros_like(z).scatter(1, i, v), 0 * z
            theta = logtheta.exp()
            gate = (z > theta).float()
            # Box kernel for threshold gradients only.
            ramp = ((z.detach() - theta) / 0.1).clamp(-0.5, 0.5)
            proxy = ramp - ramp.detach()
            return z * gate + theta.detach() * proxy, 0.04 * (gate + proxy)

        def loss():
            batch = sample(p) @ W
            z, penalty = encode(batch)
            return ((z @ normalize(B) - batch).square().sum(1) + penalty.sum(1)).mean()

        fit([A, B, bias, logtheta], loss, 2500)
        with t.no_grad():
            z, _ = encode(h)
            cos, idx = (normalize(W) @ normalize(B).T).max(1)
            ok = cos >= 0.95
            true = x * W.norm(dim=1)
            mask = (true > 0.1) & ok
            ratio = (z[:, idx][mask] / true[mask]).mean()
            r2 = (
                1
                - (z @ normalize(B) - h).square().sum() / (h - h.mean(0)).square().sum()
            )
            print(
                seed,
                method,
                f"{z.count_nonzero()/len(z):.4f} {ok.float().mean():.4f} {cos.mean():.4f} {ratio:.4f} {r2:.4f}",
                int((z.amax(0) == 0).sum()),
            )
