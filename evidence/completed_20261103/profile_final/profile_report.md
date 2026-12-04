# Synthetic complete-pipeline profiling

Completed 42 timed subprocess runs: N = 100,000 / 1,000,000; E = 1 / 16 / 256; W = 1 / 2 / 4 with W > E skipped; three repetitions. Two frozen Ridge candidates execute real inference every run. This measures a synthetic execution workload, not financial or retail deployment throughput.

| Events | Entities | Workers | Wall mean ± SD (s) | CPU mean (s) | Max aggregate RSS (MiB) | Mean input events/s |
|---:|---:|---:|---:|---:|---:|---:|
| 100,000 | 1 | 1 | 0.953 ± 0.078 | 0.327 | 47.7 | 105,372 |
| 100,000 | 16 | 1 | 0.922 ± 0.150 | 0.358 | 47.6 | 110,551 |
| 100,000 | 16 | 2 | 1.106 ± 0.451 | 0.401 | 114.7 | 100,918 |
| 100,000 | 16 | 4 | 1.058 ± 0.270 | 0.380 | 184.3 | 99,073 |
| 100,000 | 256 | 1 | 0.750 ± 0.086 | 0.378 | 47.2 | 134,535 |
| 100,000 | 256 | 2 | 0.587 ± 0.055 | 0.405 | 114.7 | 171,385 |
| 100,000 | 256 | 4 | 0.790 ± 0.162 | 0.445 | 184.0 | 129,876 |
| 1,000,000 | 1 | 1 | 2.625 ± 1.004 | 1.368 | 137.2 | 415,180 |
| 1,000,000 | 16 | 1 | 1.552 ± 0.135 | 1.036 | 134.7 | 647,508 |
| 1,000,000 | 16 | 2 | 1.459 ± 0.049 | 1.029 | 322.0 | 686,005 |
| 1,000,000 | 16 | 4 | 1.308 ± 0.134 | 1.071 | 532.2 | 769,572 |
| 1,000,000 | 256 | 1 | 1.586 ± 0.130 | 1.136 | 129.1 | 633,367 |
| 1,000,000 | 256 | 2 | 1.606 ± 0.278 | 1.074 | 319.1 | 636,963 |
| 1,000,000 | 256 | 4 | 1.850 ± 0.196 | 1.154 | 525.8 | 544,363 |

## Interpretation and measurement

- N denotes source events; both candidates are evaluated, yielding 2N candidate-event updates.
- Training, threshold mapping, and development candidate selection were performed once and frozen; their separate timings are in `development_costs.json`.
- Timed wall spans Popen creation to process exit after the paired report, including interpreter startup, input decompression, preprocessing, model loading, inference, state accounting, output, bootstrap, and hashes.
- Parent stage wall times are elapsed times. Inference and state-ledger substage wall times are worker-seconds summed across parallel processes; they overlap and must not be added to elapsed parent timings.
- Aggregate CPU comes from wait4, including reaped descendants. RSS is the 20 ms sampled sum over the process tree; shared pages are counted in each process and brief peaks can be missed.
- Read/write bytes and logical read/write characters use per-PID I/O counters, supplemented by worker final snapshots. Cache state is uncontrolled; physical read bytes can be zero. Final exit I/O may be missed.
- Temporary disk is a 20 ms sampled peak, so short-lived output staging files may be missed. Uncompressed events and predictions are processed in memory; only compressed inputs and small daily outputs remain.
- Workers partition independent entities. A single entity remains sequential with state carried across chunks. Extra workers may be slower for this small model and workload; these observations do not establish general scaling.

## Scientific and reproducibility checks

Scalar-reference accounting, chunk boundaries, once-only terminal fees, candidate state independence, and future-outcome guards pass. The checks are repeated before each N tier. Across worker counts and repetitions, aligned pseudo-date outputs agree to rtol = atol = 1e-12.

Each paired report resamples common blocks of 64 synthetic relative-horizon bins with B = 1,999 and block length 4. Within each bin, per-entity mean reward is averaged equally across entities. These are pseudo-dates, not calendar dates, and the interval is a computational output with no real-data coverage or profitability claim.

`protocol.json`, `frozen_models.json`, input manifests, `environment.json`, and per-run SHA-256 records retain seeds and provenance. `grid_summary.json` contains all run-level/stage-level/resource measurements.

## Execution audit

This directory is the authoritative completed grid. The earlier `../profile/` directory is retained as development attempt 1. During that attempt, temporary-file sampling raced with an atomic rename; the filesystem sampler was fixed to ignore a file that disappeared during a sample. The same-source final grid was then repeated in full here. Source, environment, model, protocol, and input hashes match across every final run; all 42 paired reports have verified artifact hashes.

The host was shared with existing background services. Background CPU load and filesystem cache state were not controlled. Run-to-run wall-time variation and worker comparisons must therefore be interpreted as observations on this shared host, not dedicated-machine speedups.

Five meaningful automated tests pass in the frozen CPU environment, including scalar ledger equivalence, once-only settlement, chunk/state continuity, future-outcome independence of actions, candidate independence, actual model computation, paired bootstrap reproducibility, and real subprocess serial/parallel equality.
