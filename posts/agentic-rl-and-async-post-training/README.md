# Agentic RL and Async Post-Training

Run in this directory, in order. No model files, datasets or network calls from the scripts. The first uv invocation may fetch dependencies.

```sh
python3 rollout_stragglers.py > rollout_stragglers.out
uv run --no-project --python 3.12 --with torch==2.15.0 --with numpy==2.5.5 python turn_masking_and_staleness.py > turn_masking_and_staleness.out
uv run --no-project --python 3.12 --with numpy==2.5.5 python weight_sync_and_ratio.py > weight_sync_and_ratio.out
```

`rollout_stragglers.py` uses the standard library only. Reference run on Apple M4, macOS 27.3: Python 3.15.2 for the first script (about 6 s), Python 3.12.13 with PyTorch 2.15.0 on CPU for the second (about 96 s, one thread), NumPy 2.5.5 for the third (under 1 s). All seeds are fixed. Rerunning on the same machine reproduced every file byte for byte. Another CPU or PyTorch build may change trailing digits of the second file.

## What the simulation assumes (`rollout_stragglers.py`)

- 16 GPUs in both systems. Each rollout GPU holds 16 concurrent episodes, and an episode's latency does not depend on how many others share the GPU (no batching speedup or slowdown, no KV-cache pressure).
- One training step consumes 256 trajectories (32 prompts with groups of 8) and takes 15 s on 16 GPUs. Training time scales linearly with GPU count (30 s on 8, 60 s on 4) and does not depend on trajectory length.
- Colocated synchronous: all 256 episodes start together, the batch waits for the slowest, then 5 s of resharding (switching the same GPUs between inference and training layouts) and the training step. No overlap between phases.
- Disaggregated asynchronous: rollout GPUs refill a slot as soon as an episode ends. Admission follows AReaL's rule `floor((N_r - 1) / B) <= i + eta`. The trainer takes the 256 oldest finished episodes. Each new version pauses all rollout GPUs and the trainer for 2 s while weights load; in-flight episodes resume afterwards and keep their start version (no partial-rollout version mixing).
- Episode latency regimes: one lognormal call (median 12 s, sigma 0.2); or 1 + geometric turns (continue probability 0.6, at most 8), each a lognormal generation (median 4 s, sigma 0.3) followed by a lognormal tool call (median 1.5 s, sigma 0.8 or 1.6, capped at 120 s) except after the last turn.
- 300 training steps per run, the first 50 discarded, 5 seeds. GPU-time shares split the 16-GPU budget into generating (a slot holds an episode, counted per GPU as busy slots / 16), training, sync (resharding or weight loading) and idle. A tool wait counts as generating because the episode holds its slot.
- Staleness is the trainer's version at the start of the step minus the version that started the episode.

## What the experiment does (`turn_masking_and_staleness.py`)

- Vocabulary: 24 question tokens, 8 query tokens, 24 note ids, `ERR`, `NONE` and 8 filler tokens. Question q is answered by query `3q mod 8`. A sequence is `[question, query, obs1, obs2, obs3, citation]`.
- Policy: embedding 32, one GRU layer of 64, linear head over the whole vocabulary. Format fine-tuning first: 300 Adam steps on random queries with the citation copied from the observation (or `NONE` after `ERR`), loss on the two assistant tokens only. The output's first lines report reward right after this fine-tuning, the starting point of every run.
- RL: 300 steps, 8 questions per step with groups of 8, GRPO advantages with population standard deviation, 4 minibatch updates per step, clip 0.2, Adam lr 0.003, token-mean loss over the masked tokens, no KL term.
- Part A compares the assistant-only mask with no mask at tau = 0. "Tool-token mass" is the probability the policy puts on `ERR` and filler tokens at the two assistant positions, averaged. "Tool-token log p" is the mean log-probability of the three observation tokens.
- Part B samples each step's rollouts from the weights saved tau steps earlier. `naive` uses the unclipped ratio against the behavior policy; `clip` uses the PPO clip against the behavior policy; `decoupled` is AReaL's Equation 5 with the proximal policy taken as the weights at the start of the step. Clip fraction is the share of assistant tokens with |ratio - 1| > 0.2 in each minibatch (for `naive` nothing is clipped). ESS/N is (sum w)^2 / (N sum w^2) for w = pi_prox / pi_behav over assistant tokens, per step, averaged.
- Evaluation: 32 sampled episodes per question at the end, on the same 24 questions (there is no held-out split; the environment's filler tokens are fresh).

## What the accounting assumes (`weight_sync_and_ratio.py`)

- Decimal GB, 2 bytes per parameter. Time is bytes divided by one-direction bandwidth: 450 GB/s NVLink on H100 SXM, 50 GB/s for one 400 Gb/s port, 400 GB/s for eight ports each carrying one shard. No protocol overhead, no pipelining across receivers, no resharding between training and inference layouts.
- Per-token log-ratio between the trainer and the inference engine is drawn independently from N(0, sigma^2). Real mismatch is correlated and not centered; this isolates how length compounds it. 4,000 sequences per row, seed 0. "Exact" ESS uses exp(-s^2) for a lognormal with log-standard deviation s.
