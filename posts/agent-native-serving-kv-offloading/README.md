# Agent-native serving

Run in this directory with Python 3.10+ on macOS or Linux. Standard library only.
The host test needs 128 MiB of free disk space and memory for random data and copies.

```sh
python3 trajectory_sched_sim.py > trajectory_sched_sim.out
python3 tiered_kv_breakeven.py > tiered_kv_breakeven.out
python3 tool_wait_kv_sim.py > tool_wait_kv_sim.out
```

On an Apple M4 with local SSD, macOS and CPython 3.15.2 these took about
2, 2 and 9 seconds respectively. No GPU or downloads required. Seeds and
workloads are fixed. Only the last two rate rows of the second capture
depend on timing. Linux uses buffered reads and can serve data from RAM.
The temporary file is deleted on close. Run on a quiet machine.

The first table compares open-loop cohorts by arrival ID. Path uses service
on completed stages and FIFO promotion. The second script uses a common
compute rate and hypothetical decimal GB/s, then times actual host operations.
The last script uses a closed population, a warmup by completions and
time-window statistics on returning turns. Pin gates excess work outside
the worker. The other policies admit everyone. Seed 7 supplies the figures.
