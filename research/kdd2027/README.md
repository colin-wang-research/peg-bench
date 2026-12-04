# PEG-Bench research implementations

This directory releases the incremental inventory ledger, paired inference,
matched October 2026 financial/cloud/retail experiments, finite synthetic task,
and the completed [November 2026 extension](prospective_20261103/README.md).
The original benchmark implementation remains in the repository's `src/`.
The experiment names identify separate studies; the newer ledger results do not
replace the historical forward-target proxy scores.

The Python files and frozen protocols are preserved byte for byte from the
research workspace. [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json) records their
SHA-256 digests and the normalized result tables included in this directory.
The repository MIT license applies to code; external datasets retain their own
licenses and attribution requirements.

## Install and test

Use Python 3.10 or later on Linux and a separate environment for these research
dependencies. The recorded experiments used CPU PyTorch. The requirements file
includes the official CPU wheel index; no CUDA installation is needed.

```bash
python3 -m venv .venv-research
.venv-research/bin/python -m pip install -r research/kdd2027/requirements.txt
source .venv-research/bin/activate
python -m pip check
python -S -m unittest discover -s research/kdd2027/tests -v
python -m unittest discover -s research/kdd2027/empirical_tests -v
python research/kdd2027/minimal_mechanism/test_evaluation.py
python research/kdd2027/minimal_mechanism/test_mechanism.py
python -m unittest discover -s research/kdd2027/prospective_20261103 -p 'test_*.py' -v
```

These commands cover 29 standard-library checks, 8 empirical accounting checks,
11 independent finite-task evaluation checks, 6 mechanism-training checks and
20 November-extension checks. They use synthetic inputs and do not download
datasets or refit the empirical financial, cloud or retail models. The historical
retail/cloud modules import helpers from `financial_empirical.py`, which imports
PyTorch; install the complete requirements for that suite.

## Offline ledger and exact reference

Run all commands from the repository root. Choose new output paths for each run.

```bash
python -S research/kdd2027/run_software_demo.py --output-dir /tmp/peg-software-demo
python -S research/kdd2027/finite_mdp.py --output /tmp/peg-exact-mdp.json
python -S research/kdd2027/reference_replay.py \
  --sizes 10000 100000 --repeats 3 --output /tmp/peg-replay-scaling.json
python -S research/kdd2027/recorded_replay.py \
  --input-csv research/kdd2027/aligned_session_example.csv \
  --output-dir /tmp/peg-recorded-example --candidate-id example_sign \
  --model-id example --horizon-id h20 --session-id example \
  --family sign --fee-bps 3 --policy-fee-bps 3
```

`reference_replay.py` carries cash, inventory, fees and equity across a continuous
session, with one terminal close. `recorded_replay.py` writes comparable event
and UTC-day ledgers. Inputs describe one entity and require contiguous observed
prices/timestamps and predictions available by the decision time. The example
CSV illustrates two synthetic intervals; it cannot establish statistical coverage.
P&L is in price currency for fixed asset quantities, not a capital-normalized
portfolio return. Margin, financing, market impact and queue execution are absent.

For real aligned daily results, copy and fill in
[comparison_plan.example.json](comparison_plan.example.json), then run:

```bash
python -S research/kdd2027/paired_inference.py \
  --daily-csv /path/to/reference/daily.csv /path/to/candidate/daily.csv \
  --plan /path/to/frozen-plan.json --output /tmp/peg-paired.json
```

The [statistical protocol](STATISTICAL_PROTOCOL.md) defines the estimand,
common-date resampling, multiplicity and exploration limits. Candidate market
fingerprints, entity/date coverage and terminal treatment must agree.

## Matched financial, cloud and retail tasks

The small CSV files under `experiments/` are normalized summaries from the
completed October 2026 runs. Raw datasets, processed market arrays, model
checkpoints and per-observation predictions are excluded. The code can rerun
these tasks when the corresponding authorized inputs are supplied:

```bash
python research/kdd2027/financial_empirical.py \
  --source /path/to/authorized/BTCUSDT --output /tmp/peg-financial-new
python research/kdd2027/cloud_empirical.py \
  --source /path/to/observed_cpu_30min.npz --output /tmp/peg-cloud-new
python research/kdd2027/cloud_transfer.py \
  --source /path/to/observed_cpu_30min.npz \
  --fitted /tmp/peg-cloud-new --output /tmp/peg-cloud-transfer-new
python research/kdd2027/retail_empirical.py \
  --csv /path/to/uci-online-retail.csv --output /tmp/peg-retail-new
```

Read the adjacent frozen protocols before running:
[financial](EMPIRICAL_PROTOCOL_20261015.md),
[cloud](CLOUD_EMPIRICAL_PROTOCOL_20261015.md), and
[retail](RETAIL_EMPIRICAL_PROTOCOL_20261015.md). Financial inputs are the exact
11 complete snapshot dates from 2025-09-28 through 2025-10-08, using a 5/2/4-day
train/validation/test split. Original event arrival timing was not recovered, so
the snapshot comparison does not establish a causal, leakage-free feed replay.
The four test days give exploratory uncertainty estimates.

Cloud source data come from the
[Alibaba 2018 cluster trace](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2018).
Obtain its [machine-usage archive](https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2018Traces/machine_usage.tar.gz)
under the source project's research/study terms. The aggregation script verifies
SHA-256 `3e6ee87fd204bb85b9e234c5c75a5096580fdabc8f085b224033080090753a7a`
and writes the input required by `cloud_empirical.py`:

```bash
python research/kdd2027/prepare_alibaba2018.py \
  --archive /path/to/machine_usage.tar.gz --output /tmp/peg-alibaba-prepared
```

The separate `probe_google2011.py` tool reads a bounded public trace prefix only
when explicitly run; its offline parsing tests require no network.
Historical retail uses Daqing Chen's
[UCI Online Retail](https://doi.org/10.24432/C5BW33), CC BY 4.0, with 541,909 input
rows in the [official CSV](https://archive.ics.uci.edu/static/public/352/data.csv).
The recorded CSV SHA-256 is
`a2f79bbdd4463df6db8a3f5a50b9c980ae8f645a370bf5e2c0d6097f9e817b05`.
November replication uses a different, earlier-year dataset described
in its own README. Cloud capacity and retail inventory are scenario simulations,
not identified production savings or counterfactual business outcomes.

`verify_saved_results.py` checks complete local experiment state artifacts. The
summary-only checkout deliberately lacks those inputs; run it only against a
complete local artifact tree with the documented historical experiment names.

## Finite synthetic task

The finite task compares continuous and four-code VQ representations in a
12-step environment with switching and terminal costs. See
[minimal_mechanism/README.md](minimal_mechanism/README.md) for a complete new-run
recipe. Training and evaluation need no external data. The released summary
tables preserve the negative results: at primary cost 0.2 the VQ policies are
inactive, selection gain is zero, and conditional coverage at 16 episodes is
92.0%. These are findings for a single fixed task and fitted library.
