# Structured outputs and constrained decoding

Run these commands from this directory with uv. The first run fetches the hash-checked cl100k_base vocabulary through tiktoken. No model weights, API keys or GPU are needed.

```sh
uv run --no-project --python 3.12 --with tiktoken==0.12.0 python token_mask_bench.py > token_mask_bench.out
uv run --no-project --python 3.12 python local_vs_global_bias.py > local_vs_global_bias.out
uv run --no-project --python 3.12 --with tiktoken==0.12.0 --with llguidance==1.3.0 python pda_and_schema_bench.py > pda_and_schema_bench.out
```

Captured on Apple M4, macOS arm64, CPython 3.12.13. Inputs and paths are fixed. Timings vary. A kB is 1,000 bytes. ID slots include special IDs and gaps. Only ordinary pieces enter the delimiter count and scans.

- The first test matches a single forced byte suffix. Lookup returns the existing mask by reference. Both timings are medians of 21 batches divided by calls per batch.
- The second enumerates paths, sums identical strings and reports natural-log KL to six decimal places. Blocking the merged token renormalizes the starting distribution for all three columns.
- The third reuses one tokenizer. Setup includes converting serialized schema to grammar and constructing a fresh matcher. Lazy work can fall in mask calls. After one warm-up, report medians of 31 setups and of 31 per-path mean mask times. Counts precede each token in json.dumps order, excluding EOS. Assertions check every sampled bit, transition and final acceptance. The recursive route has one leaf child. The enum extends two labels to 1,000. The final comparison repeats one initial state (21 batches, like the first test), including Python binding costs and any internal caching. No model inference or GPU transfer is timed.
