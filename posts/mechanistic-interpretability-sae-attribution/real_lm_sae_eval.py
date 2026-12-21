import torch as t
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

t.manual_seed(7)
t.set_num_threads(2)
path = snapshot_download(
    "openai-community/gpt2",
    revision="607a30d783dfa663caf39e06633721c8d4cfcd7e",
    allow_patterns=[
        "model.safetensors",
        "config.json",
        "tokenizer.json",
        "vocab.json",
        "merges.txt",
    ],
)
tok = GPT2TokenizerFast.from_pretrained(path)
model = GPT2LMHeadModel.from_pretrained(path).eval().requires_grad_(False)
mlp = model.transformer.h[6].mlp
templates = [
    "The {a} left the {b} by the river. Later the {a} went back to the river to find the {b}.",
    "Where is the {b}? The {a} thinks it is in the kitchen, but the {b} is in the garden.",
    "On Monday the {a} bought a {b}. On Tuesday the {a} sold the {b} for ten dollars.",
    "Before sunrise, the {a} took a {b} to the station and waited for the first train to London.",
]
texts = [
    line.format(a=a, b=b)
    for a in "doctor farmer pilot teacher baker artist writer sailor nurse judge".split()
    for b in "book bag watch map hat key".split()
    for line in templates
]


def tokens(rows):
    return t.tensor([tok.encode(row)[:16] for row in rows])


cache = {}


def save(module, args, out):
    cache["x"] = out.flatten(0, 1)
    cache["raw"] = args[0].flatten(0, 1)


hook = mlp.c_proj.register_forward_hook(save)
train = tokens(texts[:-48])
for batch in train.split(32):
    model.transformer(batch, use_cache=False)
    cache.setdefault("train", []).append(cache["x"])
X = t.cat(cache["train"])
test = tokens(texts[-48:])


def run(ids, replace=None):
    handle = (
        mlp.register_forward_hook(lambda m, a, o: replace.reshape_as(o))
        if replace is not None
        else None
    )
    logits = model(ids, use_cache=False).logits[:, :-1].flatten(0, 1)
    if handle:
        handle.remove()
    return logits


clean = run(test)
hook.remove()
x = cache["x"]
mu = X.mean(0)
scale = (X - mu).norm(dim=1).mean()


def ce(logits):
    return F.cross_entropy(logits, test[:, 1:].flatten())


base = ce(clean)
zero = ce(run(test, t.zeros_like(x)))
print(f"train {len(X)} test {len(x)} clean {base:.5f} zero {zero:.5f}")


def contexts(label, z):
    for j in z.mean(0).topk(2).indices:
        print(
            label,
            int(j),
            *[
                repr(tok.decode(test[i // 16, max(0, i % 16 - 3) : i % 16 + 1]))
                for i in z[:, j].topk(3).indices.tolist()
            ],
        )


contexts("raw", cache["raw"])
for method in ["L1", "TopK"]:
    t.manual_seed(8)
    A = t.nn.Parameter(F.normalize(t.randn(1024, 768)))
    B = t.nn.Parameter(A.detach().clone())
    bias = t.nn.Parameter(t.full((1024,), -0.05))
    opt = t.optim.Adam([A, B, bias], lr=0.002)
    lam = 0.05

    def encode(y):
        z = ((y - mu) / scale @ A.T + bias).relu()
        if method == "TopK":
            v, i = z.topk(16)
            z = t.zeros_like(z).scatter(1, i, v)
        return z

    for step in range(600):
        y = X[t.randint(len(X), (64,))]
        z = encode(y)
        loss = (z @ F.normalize(B) - (y - mu) / scale).square().sum(1).mean()
        if method == "L1":
            loss = loss + lam * z.sum(1).mean()
            lam *= float(
                t.exp(0.04 * ((z > 0).sum(1).float().mean() / 16 - 1).clamp(-1, 1))
            )
        opt.zero_grad()
        loss.backward()
        opt.step()
    with t.no_grad():
        if method == "L1":
            # Match marginal sparsity on unlabeled evaluation activations.
            scores = (x - mu) / scale @ A.T + bias
            bias.sub_(scores.flatten().topk(len(x) * 16 + 1).values[-1])
        z = encode(x)
        dirs = F.normalize(B) * scale
        pred = z @ dirs + mu
        loss = ce(run(test, pred))
        r2 = 1 - (pred - x).square().sum() / (x - x.mean(0)).square().sum()
        print(
            method,
            f"L0 {(z>0).sum(1).float().mean():.4f} active {(z>0).float().mean():.5f} dead {(z.amax(0)==0).float().mean():.5f} R2 {r2:.5f} CE {loss:.5f} recovered {(zero-loss)/(zero-base):.5f}",
        )
        contexts(method, z)

target = tok.encode(" the")[0]
cal = train[:8]
ref = run(cal)
direction = t.autograd.functional.jacobian(
    lambda delta: run(cal, X[: cal.numel()] + delta)[:, target].mean(), t.zeros(768)
)
j = int((dirs @ direction).argmax())
print("latent", j, "alpha gain KL_other")
keep = t.arange(clean.size(1)) != target
for alpha in [0, 0.25, 0.5, 1, 2, 4]:
    changed = run(test, x + alpha * dirs[j])
    kl = F.kl_div(
        changed[:, keep].log_softmax(1),
        clean[:, keep].softmax(1),
        reduction="batchmean",
    )
    print(alpha, f"{(changed-clean)[:,target].mean():.5f} {kl:.5f}")
