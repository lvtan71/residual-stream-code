"""Measure construction separately from masks along a fixed, checked path."""
import json
from statistics import median
from time import perf_counter_ns
from timeit import repeat

import tiktoken
from llguidance import LLMatcher
from llguidance.tiktoken import lltokenizer_from_encoding

enc = tiktoken.get_encoding("cl100k_base")
tok = lltokenizer_from_encoding(enc)
route = {"topic": "decoding", "score": 0.94}

def case(kind):
    topics = ["decoding", "training"]
    if kind == "enum":
        topics += [f"topic_{i:04d}" for i in range(998)]
    props = {"topic": {"enum": topics}, "score": {"type": "number"}}
    sample = route
    if kind == "recursive":
        props["children"] = {"type": "array", "items": {"$ref": "#"}}
        sample = dict(route, children=[dict(route, children=[])])
    schema = {"type": "object", "properties": props,
              "required": list(props), "additionalProperties": False}
    return json.dumps(schema), enc.encode(json.dumps(sample))

def run(schema, ids):
    start = perf_counter_ns()
    grammar = LLMatcher.grammar_from_json_schema(schema)
    matcher = LLMatcher(tok, grammar)
    setup = perf_counter_ns() - start
    assert not matcher.is_error(), matcher.get_error()
    assert not matcher.get_grammar_warnings(), matcher.get_grammar_warnings()
    elapsed, counts = [], []
    for i in ids:
        start = perf_counter_ns()
        mask = matcher.compute_bitmask()
        elapsed.append(perf_counter_ns() - start)
        bits = int.from_bytes(mask, "little")
        assert (bits >> i) & 1, (i, counts)
        counts.append(bits.bit_count())
        assert matcher.consume_token(i), matcher.get_error()
    assert matcher.is_accepting()
    return setup / 1e6, sum(elapsed) / len(ids) / 1e3, counts

for kind in ("flat", "recursive", "enum"):
    schema, ids = case(kind)
    expected = run(schema, ids)[2]
    trials = [run(schema, ids) for _ in range(31)]
    assert all(counts == expected for _, _, counts in trials)
    ms, us, _ = zip(*trials)
    print(f"{kind}: setup {median(ms):.3f} ms, mask {median(us):.2f} us/token ({len(ids)} tokens)")
    print("allowed:", *expected)

# Compare equal masks at the initial state. Neither call advances the matcher.

matcher = LLMatcher(tok, LLMatcher.grammar_from_json_schema(case("flat")[0]))
ordinary = [enc.encode_single_token(b) for b in enc.token_byte_values()]

def one_at_a_time():
    mask = bytearray(4 * ((enc.n_vocab + 31) // 32))
    for i in ordinary:
        if matcher.validate_tokens([i]):
            mask[i // 8] |= 1 << (i % 8)
    return bytes(mask)

assert one_at_a_time() == matcher.compute_bitmask()
for fn, calls in [(one_at_a_time, 1), (matcher.compute_bitmask, 100)]:
    seconds = median(repeat(fn, number=calls, repeat=21)) / calls
    print(f"flat start, {fn.__name__}: {seconds * 1e6:.2f} us")
