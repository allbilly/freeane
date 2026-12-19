# M1 performance work

- Measure prefill and decode separately with the same SmolLM2 F16 build,
  CPU affinity and Flash Attention settings. Compare CPU, single-tile ANE
  and tiled ANE runs, including the vocabulary projection.
- Alternate CPU and ANE trials. Record clock and thermal conditions, separate
  one-shot and prepared latency, and establish per-runner variance before
  enforcing a regression threshold.
- Reduce the cost of short prompts and single-token decode. Measure the
  cost of padding to 32 rows, and test smaller schedules (N/K now pad to
  multiples of 32 instead of 768).
- Measure SRAM capacity, bank conflicts and engine utilization before tuning
  L2 strides, coefficient slices, DMA overlap and the four-task schedule.
- Benchmark reusing packed inputs across N tiles and reducing host traffic
  for K accumulation. Compare numerical error against the FP32 reference
  before adopting an on-device reduction.
