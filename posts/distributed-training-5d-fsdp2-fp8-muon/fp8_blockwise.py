"""Native E4M3FN casts, simulated scaled matmul on CPU."""
import torch

torch.set_num_threads(1)
torch.manual_seed(17)
x = torch.randn(256, 1024)
w = torch.randn(1024, 512) / 32


def quantize(x, rows, cols, history=None):
    def groups(t):
        return t.reshape(t.size(0) // rows, rows, t.size(1) // cols, cols)

    peak = groups(x if history is None else history).abs().amax((1, 3), keepdim=True)
    scale = peak.clamp_min(1e-12) / 448
    values = (groups(x) / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return (values.float() * scale).reshape_as(x)


print("gain  scaling      relative_L2    max_abs")
for gain in (1, 50):
    a = x.clone()
    a[:, 7] *= gain
    ref = a @ w
    for name, aq, wq in [
        ("delayed", quantize(a, *a.shape, history=x), quantize(w, *w.shape)),
        ("tensor", quantize(a, *a.shape), quantize(w, *w.shape)),
        ("token", quantize(a, 1, 1024), quantize(w, *w.shape)),
        ("block", quantize(a, 1, 128), quantize(w, 128, 128)),
    ]:
        err = aq @ wq - ref
        print(f"{gain:4}  {name:10}   {err.norm()/ref.norm():.8f} {err.abs().max():10.6f}")
