"""Paired channels implement a zero-mean residual stream."""

import torch as t
import torch.nn as nn
import torch.nn.functional as F

t.manual_seed(42)
t.set_num_threads(1)
e, r = t.cartesian_prod(t.arange(24), t.arange(3)).T
g = e % 4
y = (g + r) % 4
test = e // 4 % 3 == r
train = ~test
row = t.arange(len(e))
D = 40


def put(x, start):
    v = F.pad(x, (start, D - start - x.size(-1)))
    return t.cat([v, -v], -1)


def one(i, n):
    return F.one_hot(i, n).float()


tokens = t.stack(
    [put(one(e, 24), 0), put(one(r, 3), 24), put(t.ones(len(e), 1), 27)], 1
)


def norm(x):
    return F.layer_norm(x, (2 * D,))


# Fixed uniform attention over a custom mask (relation attends only to itself).
pattern = t.ones(3, 3).tril()
pattern /= pattern.sum(1, keepdim=True)
pattern[1] = t.tensor([0.0, 1.0, 0.0])  # isolate relation from entity


def route(x, start, n):
    return pattern @ put(norm(x)[..., start : start + n], start)


def mlp(n):
    return nn.Sequential(nn.Linear(n, 64), nn.ReLU(), nn.Linear(64, 4))


first, second = mlp(24), mlp(7)
a = tokens + route(tokens, 0, 24)
u = norm(a)[:, :, :24]


def downstream(code):
    b = a + put(code, 28)
    c = b + route(b, 24, 3)
    z = norm(c)
    return t.cat([z[..., 28:32], z[..., 24:27]], -1)


def fit(net, fn, steps):
    opt = t.optim.Adam(net.parameters(), lr=0.01)
    for _ in range(steps):
        opt.zero_grad()
        loss = fn()
        loss.backward()
        opt.step()


fit(first, lambda: F.mse_loss(first(u[train, -1]), one(g[train], 4)), 400)
h = first(u).detach()
v = downstream(h)
fit(second, lambda: F.cross_entropy(second(v[train, -1]), y[train]), 500)
out = second(v).detach()


class Dictionary(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.enc = nn.Linear(n, 32, bias=False)
        self.dec = nn.Linear(32, 4, bias=False)

    def encode(self, x):
        z = self.enc(x).relu()
        val, i = z.topk(5)
        return t.zeros_like(z).scatter(-1, i, val)

    def forward(self, x):
        return self.dec(self.encode(x))


def learn(x, target):
    net = Dictionary(x.size(-1))
    fit(net, lambda: F.mse_loss(net(x[train, -1]), target[train, -1]), 85)
    net.requires_grad_(False)
    a = target[test, -1]
    print(f"R2 {1-((a-net(x[test,-1]))**2).sum()/((a-a.mean(0))**2).sum():.5f}")
    return net


print("TC1 TC2 output-SAE2")
f = learn(u, h)
q = learn(v, out)
sae = learn(out, out)


def acc(l):
    return (l[test].argmax(-1) == y[test]).float().mean()


for label, L in dict(
    clean=out, zero=out * 0, SAE=sae(out), TC=q(downstream(f(u)))
).items():
    l = L[:, -1]
    print(label, f"CE {F.cross_entropy(l[test],y[test]):.5f} acc {acc(l):.5f}")

z = f.encode(u)
w = q.encode(v)
err = h - f(u)
res = out - q(v)
i = int(row[test][0])
other = (y + 1) % 4
contrast = one(y, 4) - one(other, 4)


def margin(l):
    return (contrast * l).sum(-1)


direct = w[:, -1] * (contrast @ q.dec.weight)
j = int(direct[i].argmax())


# Norm denominators are constants. Paired writes already have zero mean.
def scale(x):
    return (x.square().mean(-1, keepdim=True) + 1e-5).rsqrt()


b = a + put(h, 28)
c = b + route(b, 24, 3)
S = scale(c)[i, -1]
read = q.enc.weight[j] * S
edges = z[i, -1] * (read[:4] @ f.dec.weight)
k = int(edges.argmax())
src = tokens[i, 0, :24] * scale(tokens)[i, 0] * pattern[-1, 0] * scale(a)[i, -1]
rel = tokens[i, 1, 24:27] * scale(b)[i, 1] * pattern[-1, 1]
assert t.allclose(src @ f.enc.weight[k], z[i, -1, k])
error = err[i, -1] @ read[:4]
assert t.allclose(edges.sum() + error + rel @ read[4:], w[i, -1, j], atol=1e-5)
m = margin(out[:, -1])
E = margin(res[:, -1])
assert t.allclose(direct.sum(1) + E, m, atol=1e-5)
print("entity region relation target foil", *[int(x[i]) for x in (e, g, r, y, other)])
print("source destination contribution")
print("entity", f"A{k}", f"{z[i,-1,k]:.5f}")
for idx in edges.abs().argsort(descending=True)[:3]:
    print(f"A{idx}", f"B{j}", f"{edges[idx]:.5f}")
print("relation", f"B{j}", f"{rel@read[4:]:.5f}")
print("error1", f"B{j}", f"{error:.5f}")
for idx in direct[i].abs().argsort(descending=True)[:3]:
    print(f"B{idx} margin {direct[i,idx]:.5f}")
print(f"error2 margin {E[i]:.5f}")
# Partition through active B gates to include propagated A error.
grad = (contrast[i] @ q.dec.weight * (w[i, -1] > 0)) @ q.enc.weight * S
indirect = err[i, -1] @ grad[:4]
share = (indirect + E[i]) / m[i]
print(
    f"margin {m[i]:.5f} via_error1 {indirect:.5f} feature_share {1-share:.5f} error_share {share:.5f}"
)

# Remove a decoded write from the clean output, retaining residual error.
top = direct.argmax(1)
act = w[:, -1]
distance = (act - act[row, top, None]).abs()
distance[act == 0] = t.inf
distance[row, top] = t.inf
assert distance[test].isfinite().sum(1).min() >= 2
pool = distance.topk(2, largest=False).indices
random = pool[row, t.randint(2, (len(e),))]
for name, index in [("top", top), ("random", random)]:
    amp = act[row, index]
    edited = out[:, -1] - amp[:, None] * q.dec.weight.T[index]
    print(
        name,
        f"norm {amp[test].mean():.5f} drop {(m-margin(edited))[test].mean():.5f} acc {acc(edited):.5f}",
    )

donor = (e // 4 * 4 + (g + 1) % 4) * 3 + r
patched = h.clone()
patched[:, -1] += f.dec(z[donor, -1] - z[:, -1])
edited = second(downstream(patched)).detach()
# Apply the same edit vectors to unrelated entities with another query.
control = ((e + 6) % 24) * 3 + (r + 1) % 3
extra = h.clone()
extra[control, -1] += patched[:, -1] - h[:, -1]
changed = second(downstream(extra)).detach()
idx = control[test]
kl = F.kl_div(
    changed[idx, -1].log_softmax(1), out[idx, -1].softmax(1), reduction="batchmean"
)
print(
    f"flip {(edited[test,-1].argmax(1)==other[test]).float().mean():.5f} control_KL {kl:.5f}"
)
