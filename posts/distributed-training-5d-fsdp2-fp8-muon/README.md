# Distributed Training from the Inside

Run in this directory, in order. No model files, datasets or network calls from the scripts. The first uv invocation may fetch dependencies.

```sh
python3 memory_and_comm.py > memory_and_comm.out
uv run --no-project --python 3.12 --with torch==2.15.0 --with numpy==2.5.5 python fp8_blockwise.py > fp8_blockwise.out
uv run --no-project --python 3.12 --with torch==2.15.0 --with numpy==2.5.5 python muon_vs_adamw.py > muon_vs_adamw.out
```

Standard Python with PyTorch and NumPy installed also works. Reference run on Apple M4, macOS, Python 3.12.13 for PyTorch. With cached dependencies each script takes seconds or less. Times in the last file are synchronized wall seconds per run including validation, excluding setup, five disposable warmup steps, validation warmup and spectrum analysis. Two seeds reverse the run order. Repeating on Metal changed timings and some trailing digits even with fixed seeds.

## What the counts mean

- Decimal GB. Exact arithmetic on nominal parameter counts, equal average pipeline stages (even for 61 layers), no buffers, allocator overhead, padding or live unsharded parameters. AdamW includes the master copy in optimizer. One 4,096-token micro-batch, one saved BF16 input per layer. The model shapes use Llama 3 Table 3 and DeepSeek-V3 section 4.2. No multi-token prediction auxiliary model.
- DP 8 throughout. 2D adds TP 2 with sequence parallelism. 3D adds PP 2. The 5D layout adds CP 2 with replicated weights, and EP 4 inside DP only for the MoE (EP 1 for dense). Expert states split across EP and then the remaining DP group. DP sent counts ring payload per rank for one forward/backward and update, full reshard, equal BF16 gradient and weight sizes. Excludes extra CP gradient synchronization.
- The separate 5D forward line counts four TP sequence collectives per layer, one PP boundary send, ring rotation of full-width keys and values (a proxy, ignoring key/value compression), and balanced top-eight dispatch plus combine after TP gather and before TP scatter. No coalescing or metadata. Other axes' backward traffic is outside that line. These are accounting examples, not measured network loads.
- Bubble times follow DeepSeek-V3 Table 2 with F=1, B=2, W=1, paired time 3. Both schedules process 32 total micro-batches. DualPipe keeps two parameter copies. The last ratio counts only three square matrix products per iteration versus forward and backward at a specified global token count, one full update, no redundant work.

## Numerical experiments

- FP8 uses PyTorch CPU E4M3FN casts with saturation and FP32 multiplication after dequantization. The same Gaussian inputs are reused. The delayed baseline takes its activation maximum from the unamplified input and uses unchanged weights. This single surprise models neither an entire history nor GPU accumulation.
- The causal Transformer predicts the next token of repeated random eight-token motifs. It scores all 24 positions, including the unpredictable prefix. Per seed the two arms see identical parameters at initialization, batches and 128 disjoint validation motifs. FP32 training on CUDA, Metal or CPU. AdamW defaults except the explicit settings. Muon uses Nesterov momentum, five quintic iterations, approximate RMS matching and decoupled decay. Neither arm has a learning rate sweep or attention clipping. State counts sum live optimizer tensor payloads including Adam step scalars, excluding weights, gradients, temporary storage and Python metadata.
- Spectrum uses the actual first feed-forward momentum buffer after five warmup steps, before Nesterov lookahead. Iterates run in FP32 on CPU for the diagnostic, singular values in double precision. The condition number divides unrounded extremes. The tiny task cannot establish large-model quality or speed.
