"""One causal Transformer block learns to repeat an eight-token motif."""
import math
import time
import torch
from torch import nn
from torch.nn import functional as F

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
torch.set_num_threads(1)
D, vocab, length = 48, 16, 24
lr, decay, beta = 0.003, 0.01, 0.95


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(vocab, D)
        self.pos = nn.Parameter(torch.randn(length, D) * 0.2)
        self.norm = nn.LayerNorm(D)
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.proj = nn.Linear(D, D, bias=False)
        self.ff = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 2 * D),
                                nn.GELU(), nn.Linear(2 * D, D))
        self.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, vocab))

    def forward(self, tokens):
        x = self.embed(tokens[:, :-1]) + self.pos
        qkv = self.qkv(self.norm(x)).view(len(x), length, 3, 4, D // 4)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape_as(x))
        logits = self.head(x + self.ff(x))
        return F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())


def orthogonalize(momentum, steps=5):
    x = momentum / (momentum.norm() + 1e-7)
    tall = x.size(0) > x.size(1)
    if tall:
        x = x.T
    for _ in range(steps):
        gram = x @ x.T
        poly = -4.7750 * gram + 2.0315 * (gram @ gram)
        x = 3.4445 * x + poly @ x
    return x.T if tall else x


@torch.no_grad()
def update(buffers):
    for p, buf in buffers.items():
        buf.mul_(beta).add_(p.grad)
        direction = orthogonalize(p.grad + beta * buf)
        scale = 0.2 * math.sqrt(max(p.shape))
        p.mul_(1 - lr * decay).add_(direction, alpha=-lr * scale)


def sync():
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def optimizers(model, hybrid):
    matrices = {model.qkv.weight, model.proj.weight, model.ff[1].weight, model.ff[3].weight}
    buffers = {p: torch.zeros_like(p) for p in model.parameters() if hybrid and p in matrices}
    adam = torch.optim.AdamW([p for p in model.parameters() if p not in buffers],
                             lr=lr, betas=(0.9, 0.999), weight_decay=decay)
    return adam, buffers


def train(seed, hybrid, data, val):
    torch.manual_seed(seed)
    model = Model().to(device)
    adam, buffers = optimizers(model, hybrid)

    def step(batch):
        model.zero_grad(set_to_none=True)
        model(batch).backward()
        update(buffers)
        adam.step()

    # Warm both paths on a disposable model, then restore identical initialization.
    for batch in data[:5]:
        step(batch)
    with torch.no_grad():
        model(val).item()
    if hybrid and seed == 17:
        m = buffers[model.ff[1].weight].cpu()
        print("steps       min       p50       max  condition")
        for n in (0, 1, 3, 5):
            x = orthogonalize(m, n) if n else m
            s = torch.linalg.svdvals(x.double())
            print(f"{n:5} {s.min():9.6f} {s.quantile(.5):9.6f} {s.max():9.6f} {s.max()/s.min():10.3f}")

    torch.manual_seed(seed)
    model = Model().to(device)
    adam, buffers = optimizers(model, hybrid)
    sync()
    start = time.perf_counter()
    scores = []
    for i, batch in enumerate(data, 1):
        step(batch)
        if i in (25, 100, 200, 400):
            with torch.no_grad():
                scores.append(f"{model(val).item():.6f}")
    sync()
    elapsed = time.perf_counter() - start
    state = [v for group in adam.state.values() for v in group.values()] + list(buffers.values())
    size = sum(t.numel() * t.element_size() for t in state)
    name = "hybrid" if hybrid else "AdamW"
    print(f"{seed} {name:6} {size} bytes  {'  '.join(scores)}  {elapsed:.3f}s")


print(device, "validation nats/token at 25, 100, 200, 400 steps")
for seed in (17, 29):
    gen = torch.Generator().manual_seed(seed + 1)
    motifs = torch.randint(vocab, (400 * 16 + 128, 8), generator=gen)
    train_set, held_out = motifs[:-128], motifs[-128:]
    assert set(map(tuple, train_set.tolist())).isdisjoint(map(tuple, held_out.tolist()))
    data = train_set.repeat(1, 4)[:, :length + 1].reshape(400, 16, -1).to(device)
    val = held_out.repeat(1, 4)[:, :length + 1].to(device)
    for hybrid in ((True, False) if seed == 17 else (False, True)):
        train(seed, hybrid, data, val)
