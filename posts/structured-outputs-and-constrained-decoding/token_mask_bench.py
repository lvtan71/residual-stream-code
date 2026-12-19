"""One DFA state immediately after the topic value, before the closing quote."""
from statistics import median
from timeit import repeat

import tiktoken

enc = tiktoken.get_encoding("cl100k_base")
pieces = enc.token_byte_values()  # byte order, not ID order
vocab = [(enc.encode_single_token(b), b) for b in pieces]
words = (enc.n_vocab + 31) // 32
print(f"ordinary={len(vocab):,} special={len(enc.special_tokens_set)} ID slots={enc.n_vocab:,}")
for n in (enc.n_vocab, 128_000):
    count = (n + 31) // 32
    print(f"{n:,} slots -> {count:,} uint32 -> {4 * count:,} bytes = {4 * count / 1000:g} kB")

def crosses(b):
    return b'"' in b and any(c in b',:}] \t\n\r' for c in b)

print(f"quote + delimiter or JSON whitespace: {sum(map(crosses, pieces)):,}")
sample = '{"topic": "decoding", "score": 0.94}'
print([enc.decode_single_token_bytes(i).decode() for i in enc.encode(sample)])
for piece in [b'{"', b'": "', b'", "', b'"}', b'true,']:
    print(piece, piece in pieces)

# The only possible suffix in this fixed-format example.
suffix = b'", "score": 0.94}'

def scan():
    mask = bytearray(4 * words)
    for i, piece in vocab:
        if suffix.startswith(piece):
            mask[i // 8] |= 1 << (i % 8)
    return bytes(mask)

index = {suffix: scan()}

def lookup():
    return index[suffix]

# Independently construct the answer by looking up all byte prefixes.
ids = dict((b, i) for i, b in vocab)
valid = [suffix[:j] for j in range(1, len(suffix) + 1) if suffix[:j] in ids]
assert int.from_bytes(lookup(), "little") == sum(1 << ids[b] for b in valid)
print("allowed:", valid)
for fn, calls in [(scan, 1), (lookup, 100_000)]:
    seconds = median(repeat(fn, number=calls, repeat=21)) / calls
    print(f"{fn.__name__}: {seconds * 1e6:.3f} us")
