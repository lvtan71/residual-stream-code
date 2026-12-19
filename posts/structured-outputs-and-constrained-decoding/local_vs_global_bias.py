"""Enumerate every path. Each leaf stops with probability one."""
from fractions import Fraction as F
from math import log, isclose

end, merged = '",', 'A",'
start = {"A": F(2, 5), "B": F(2, 5), merged: F(1, 5)}
next_token = {
    "A": {end: F(1, 10), "!": F(9, 10)},
    "B": {end: F(9, 10), "!": F(1, 10)},
    merged: {"": F(1)},  # already finished
}
language = ('A",', 'B",')

def normalize(weights):
    return {k: w / sum(weights.values()) for k, w in weights.items()}

def distribution(first, mask):
    result = dict.fromkeys(language, F(0))
    for token, p in normalize(first).items():
        row = next_token[token]
        if mask:
            row = {s: w for s, w in row.items() if token + s in language}
        for suffix, prob in normalize(row).items():
            result[token + suffix] = result.get(token + suffix, 0) + p * prob
    assert sum(result.values()) == 1
    return result

def kl(p, q):
    return sum(p[x] * log(p[x] / q[x]) for x in language)

for allow in (True, False):
    first = {k: w for k, w in start.items() if allow or k != merged}
    raw = distribution(first, False)
    valid = {x: raw[x] for x in language}
    local = distribution(first, True)
    exact = normalize(valid)
    print("merged", "allowed" if allow else "blocked", "valid mass", sum(valid.values()))
    print("text   raw   local   global")
    for x in language:
        print(f"{x:5} {str(raw[x]):5} {str(local[x]):7} {exact[x]}")
    print(f"KL(global || local) = {kl(exact, local):.6f} nats")
    print(f"KL(local || global) = {kl(local, exact):.6f} nats")
    if allow:
        assert isclose(kl(exact, local), log(1.5) / 5)
    else:
        assert exact[merged] == F(1, 10) and local[merged] == F(1, 2)
