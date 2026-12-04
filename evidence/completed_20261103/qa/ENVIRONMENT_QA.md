# PEG-Bench CPU environment recovery

New isolated environment: `/data-hk/active/peg_public_datasets/envs/peg_bench_cpu_20261103`.

The original scientific dependency versions were installed successfully, including CPU-only torch 2.5.1+cpu. No repository source or existing environment was modified. Openpyxl 3.1.5 and psutil 6.1.1 support the new retail/profiling work. All packages import from the new isolated environment.

Quick verification: **48 tests passed** (29 reference/recording/inference/exact-MDP, 8 empirical accounting/timing, 11 finite-task evaluation). `pip check` reports no broken requirements. These checks establish implementation consistency, not full retraining or real-market effectiveness.

`quick_check_results.json` records exact commands, logs, exit status and elapsed wall time; `requirements.lock.txt` freezes all installed versions; `environment_imports.json` records module origins; `cpu_torch_wheel_manifest.json` records downloaded CPU torch wheel hashes.

Re-run: `PYTHONDONTWRITEBYTECODE=1 /data-hk/active/peg_public_datasets/envs/peg_bench_cpu_20261103/bin/python /data-hk/active/peg_public_datasets/experiments/peg_bench_continuation_20261103/qa/run_fast_checks.py`
