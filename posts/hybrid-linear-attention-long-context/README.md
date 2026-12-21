# Hybrid linear attention at long context

From this directory, use Python 3.12 with PyTorch 2.16.0.
Both tensor studies intentionally use one CPU thread for the small triangular
solves and the float64 reference. No accelerator, model weights or network
access required. Run on an idle machine. Redirect to fresh filenames to
preserve the recorded timings.

```sh
python3 -m pip install torch==2.16.0
python3 chunkwise_gated_deltanet.py > chunkwise_gated_deltanet.out
python3 hybrid_recall_ratio.py > hybrid_recall_ratio.out
python3 hybrid_state_serving.py > hybrid_state_serving.out
```

Apple M4, Python 3.12.13. Wall times were 3.534 s, 13.688 s and 0.015 s.
Timing varies. Seed 8 fixes the inputs across both timing passes. The dense
baseline materializes scores and a causal mask. No backward or projections.
The positive gates keep cumulative products representable in this experiment.

D, G and S denote additive decay, gated delta and softmax. Each seed resets
the same initialization and data stream for all architectures. Odd and even
training batches alternate loads. Independent test sequences reuse the same
vocabulary. The last-layer ablation renormalizes the remaining read weights.
Reported bytes model persistent FP32 storage after writes, excluding queries,
weights and temporary matrices. Each layer uses its own key embedding.

The serving calculator embeds only fields used for shapes and context limits
from the linked config revisions. K means 1024 tokens in length columns.
Beyond configured lengths the calculation is hypothetical. BF16 KV and
short convolutions stay fixed. Only temporal state changes precision. Each
checkpoint holds all recurrent layers including convolution history. The trace
has a single growing conversation, no eviction or branching and no rounding
to allocator pages. Draft rollback counts complete copies, independently of
prefix snapshots. No throughput or model-quality equivalence is assumed.
