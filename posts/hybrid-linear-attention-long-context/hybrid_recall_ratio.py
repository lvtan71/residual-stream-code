"""Structured memory task. All queries read the same completed write stream."""
import torch
from torch import nn
from torch.nn.functional import normalize, cross_entropy

D = 16
STEPS = 400
SEEDS = (8, 9, 10)


def batch(n, size):
    ids = torch.rand(size, 128).argsort()[:, :n]
    old = torch.randint(D, (size, n))
    m = n // 2
    new = (old[:, :m] + torch.randint(1, D, (size, m))) % D
    keys = torch.cat((ids, ids[:, :m]), 1)
    values = torch.cat((old, new), 1)
    return keys, torch.eye(D)[values], torch.cat((new, old[:, m:]), 1)


class Layer(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.keys = nn.Embedding(128, D)
        self.value = nn.Linear(D, D, bias=False)
        nn.init.eye_(self.value.weight)
        self.params = nn.Parameter(torch.tensor([3., 1.]))

    def forward(self, ids, x, n):
        k = normalize(self.keys(ids), dim=-1)
        v = self.value(x)
        length = ids.size(1)
        pos = torch.arange(length)
        # Contextualize writes causally, then read all original keys at the end.
        q = torch.cat((k, k[:, :n]), 1)
        age = torch.cat((pos, pos.new_full((n,), length - 1)))[:, None] - pos
        sim = q @ k.mT
        a, b = self.params.unbind()
        if self.kind == "S":
            logits = a.exp() * sim - b.exp() * age / length
            return logits.masked_fill(age < 0, -torch.inf).softmax(-1) @ v
        decay = a.sigmoid() ** age.clamp_min(0)
        scores = (sim * decay).masked_fill(age < 0, 0)
        beta = b.sigmoid()
        if self.kind == "G":
            lower = (beta * scores[:, :length]).tril(-1)
            v = torch.linalg.solve_triangular(lower + torch.eye(length), v, upper=False)
        return scores @ (beta * v)


class Memory(nn.Module):
    def __init__(self, kinds):
        super().__init__()
        self.layers = nn.ModuleList(map(Layer, kinds))
        self.mix = nn.Parameter(torch.zeros(len(kinds)))

    def forward(self, ids, x, n, skip_last=False):
        logits = 0
        stop = 3 if skip_last else 4
        for layer, weight in zip(self.layers[:stop], self.mix[:stop].softmax(0)):
            y = layer(ids, x, n)
            x = x + 0.1 * y[:, :-n]
            logits = logits + weight * y[:, -n:]
        return 10 * logits


def train(kinds, seed):
    torch.manual_seed(seed)
    model = Memory(kinds)
    opt = torch.optim.Adam(model.parameters(), lr=.02)
    for step in range(STEPS):
        n = (8, 32)[step % 2]
        ids, x, target = batch(n, 32)
        loss = cross_entropy(model(ids, x, n).mT, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        for n in (8, 32):
            hits, ablated = [], []
            for _ in range(16):
                ids, x, target = batch(n, 64)
                hits.append(model(ids, x, n).argmax(-1) == target)
                if kinds == "GGGS":
                    ablated.append(model(ids, x, n, True).argmax(-1) == target)
            if ablated:
                u, e = torch.cat(ablated).float().chunk(2, 1)
                print("GGGS-minus-S", n, f"{100*u.mean():.2f} {100*e.mean():.2f}", seed)
            updated, earlier = torch.cat(hits).float().chunk(2, 1)
            full = kinds.count("S")
            size = 4 * ((4 - full) * D**2 + full * 2 * D * (n + n//2))
            yield torch.tensor([100 * updated.mean(), 100 * earlier.mean(), size])


if __name__ == "__main__":
    torch.set_num_threads(1)
    print("FP32 d=16 heads=1 layers=4 keys=128 classes=16 batch=32 steps=400 test=1024")
    print("model pairs updated% earlier% bytes (seeds 8 9 10, then mean)")
    for kinds in ("DDDD", "GGGG", "GGGS", "SSSS"):
        runs = torch.stack([torch.stack(list(train(kinds, s))) for s in SEEDS])
        for i, n in enumerate((8, 32)):
            for seed, row in zip((*SEEDS, "mean"), [*runs[:, i], runs[:, i].mean(0)]):
                print(kinds, n, f"{row[0]:.2f} {row[1]:.2f} {int(row[2])}", seed)
