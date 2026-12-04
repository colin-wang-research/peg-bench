# PEG-Bench

**Auditing Predictive Rankings Against Post-Cost Performance**

[中文说明](README.zh-CN.md) · [Paper PDF](paper/main.pdf) · [Research code](research/kdd2027/README.md) · [Frozen evidence](evidence/completed_20261103/README.md) · [Validation](release_validation/README.md)

PEG-Bench is an offline evaluation research project. It follows predictions through actions, candidate-specific state and costs, then asks what the resulting comparisons actually support. This README uses **START: Situation, Task, Action, Result, Takeaways** to explain the motivation, implemented architecture and development status.

**Release status — 2026-12-04:** the supported research suite passed 74 tests. The legacy root suite passed 16 tests and retains two missing-module import errors. The paper is a working preprint. The sections below distinguish completed experiments, runnable code and incomplete historical artifacts.

## S — Situation: why prediction rankings need another check

Forecasting benchmarks rank models by prediction errors or correlations. A decision system also has to choose an action, carry state forward and pay costs. A smaller forecast error can therefore coexist with worse cash P&L or inventory cost. Conversely, observing a different winner does not establish a statistically reliable improvement or a better model-selection rule.

The project began with a historical cryptocurrency limit-order-book comparison. Inspection exposed a deeper evaluation problem: the historical score, a nonoverlapping financial cash ledger and an inventory simulation measure different quantities. Their rankings and uncertainty cannot be substituted for one another.

The historical proxy is:

```text
position × h-step forward log-return − fee/impact proxy × absolute position change
```

Its overlapping forward labels are not reconciled into a portfolio holding schedule, and the historical impact-volatility proxy includes the current forward target. The field named `sharpe` is a sample-count-scaled proxy score, not an annualized portfolio Sharpe ratio. Headline scores average within dates and then across dates; the separate mapping audit concatenates splits. These archived results remain descriptive, with their original interpretation limits.

## T — Task: separate three questions

| Evaluation question | Required output | What it does not establish by itself |
| --- | --- | --- |
| Which candidate leads in this evaluation? | Predictive and post-cost rankings with explicit units and rules | A persistent advantage or profitability |
| Is a candidate difference distinguished from sampling variation? | Paired differences, intervals and a declared resampling/multiplicity scheme | Valid coverage under arbitrary temporal dependence |
| Does a frozen selection rule improve decisions? | Independent test evaluation after model/rule selection is locked | A gain just because an observed test winner exists |

The engineering task is to make these questions inspectable: preserve each candidate's own state, align external paths for comparison, charge costs once, separate decisions from subsequent outcomes, and retain protocols, results and hashes. The research task is to test where these mechanisms succeed and where their statistical conclusions fail.

## A — Action: what was actually built

### Implementation shape

The current implementation is a collection of **Python command-line research programs**, using local files for protocols and artifacts. The callable reference evaluator and experiment-specific implementations coexist. There is no single unified task-adapter API across finance, cloud and retail.

The reference accounting path is implemented as follows. Arrows below show the movement of inputs and recorded results, not a claim that every experiment calls these modules.

```mermaid
flowchart LR
    I["Aligned session CSV\ncurrent observations + available predictions"] --> L["reference_replay.py\nMapping + candidate ReplayState"]
    O["Subsequent observed prices"] -->|"accounting only"| L
    L -->|"LedgerEvent callback"| R["recorded_replay.py\nevents.csv + daily.csv + summary.json"]
    P["Declared comparison plan\ndates, weights, contrasts, block lengths"] --> B["paired_inference.py\npaired date-block intervals"]
    R -->|"aligned daily records"| B
    B --> E["Differences + intervals\nassumptions + provenance"]
```

`recorded_replay.record_session()` invokes `reference_replay.replay()` and receives its event callbacks. `run_software_demo.py` exercises this complete recording-to-inference path with synthetic fixtures.

- **Decision time:** `Mapping.target()` receives the current `Decision`, the candidate's previous position and configured fee input. The subsequent price is separate in `MarketStep` and enters realized accounting after the target is chosen. Declared prediction availability, timestamps and price continuity are checked; this does not certify upstream feature construction.
- **Own state:** each candidate/entity needs its own `ReplayState`, including cash, position, accumulated charges and boundary information. Ordered chunks carry that state forward; the session has one terminal close. Independent entities can be processed separately when no shared portfolio constraint is imposed.
- **Comparable records:** event and UTC-day summaries retain market fingerprints and coverage information. The inference module checks common dates, entity weights, market paths and terminal treatment. It resamples already realized paired daily outcomes; it does not rerun policies inside bootstrap samples.
- **Declared scope:** the reference ledger uses current-price accounting and linear fees. It does not model exchange order matching, verified fills, queues, financing or endogenous market impact.

### Modules and their actual responsibilities

Paths in this table are under [`research/kdd2027/`](research/kdd2027/).

| Implementation | What it does | Relationship to the reference path |
| --- | --- | --- |
| [`reference_replay.py`](research/kdd2027/reference_replay.py), [`recorded_replay.py`](research/kdd2027/recorded_replay.py), [`paired_inference.py`](research/kdd2027/paired_inference.py) | Stateful single-session accounting, comparable saved ledgers and paired date-block analysis | The composable reference path shown above; core logic uses the Python standard library |
| [`financial_empirical.py`](research/kdd2027/financial_empirical.py) | Trains/evaluates the matched snapshot predictors; implements vectorized cash accounting with lagged spread charges and its own paired analysis | Checks its fee-only vectorized ledger against the scalar reference; the full empirical calculation is separate |
| [`cloud_empirical.py`](research/kdd2027/cloud_empirical.py), [`cloud_transfer.py`](research/kdd2027/cloud_transfer.py) | Simulates capacity decisions and evaluates frozen models on additional machines | Separate capacity-state simulator; shares file/hash helpers with the financial script |
| [`retail_empirical.py`](research/kdd2027/retail_empirical.py) | Runs the 2011 observed-sales inventory scenario | Separate inventory-state simulator; shares file/hash helpers, not the financial ledger |
| [`minimal_mechanism/`](research/kdd2027/minimal_mechanism/README.md), [`finite_mdp.py`](research/kdd2027/finite_mdp.py) | Fits finite-task policies, computes exact values and checks inference/selection; supplies a separate exact MDP reference | Controlled synthetic tasks with their own transition and reward definitions |
| [`prospective_20261103/dependence.py`](research/kdd2027/prospective_20261103/dependence.py) | Generates persistent paths and measures interval coverage against exact finite-horizon values | Standalone evaluator-calibration experiment |
| [`prospective_20261103/retail_replication.py`](research/kdd2027/prospective_20261103/retail_replication.py) | Freezes protocol, develops predictors/mappings, locks selection and evaluates the 2010 retail window | Separate integer-inventory implementation with one-day arrivals and terminal rules |
| [`prospective_20261103/profile_pipeline.py`](research/kdd2027/prospective_20261103/profile_pipeline.py) | Measures actual model inference, accounting, bootstrap, output and process overhead | Standalone synthetic pipeline; process workers handle independent entities |

The reference recorder carries positions across dates; the matched financial experiment closes at the end of each evaluated day. State boundaries are task-specific and should not be hidden behind a claim of one universal backtester.

The name `prospective_20261103` records the planning stage. Its three experiments **were completed on November 3, 2026**; the folder name is not an outstanding-work label.

### Stack, artifacts and repository layout

The verified research environment uses **Python 3.10, NumPy, pandas, SciPy, scikit-learn, LightGBM and CPU PyTorch**. `openpyxl` reads the retail workbook; `psutil` samples profiling resource use. Matplotlib generates numerical figures as PDF/SVG, and LaTeX builds the paper. Exact direct dependencies are in [research requirements](research/kdd2027/requirements.txt).

Protocols, selection locks and summaries are JSON; tabular results are CSV; numerical paths are NPZ. Source and artifact hashes support provenance checks. Frozen source bytes are retained so the experiment hash guards remain meaningful. No model API is needed to execute the benchmark or draw its statistical results.

| Location | Role and current status |
| --- | --- |
| [`research/kdd2027/`](research/kdd2027/README.md) | Supported research code, tests, frozen protocols and small historical result summaries |
| [`evidence/completed_20261103/`](evidence/completed_20261103/README.md) | Frozen November results and audits; 310 included files are listed in `PUBLIC_MANIFEST.json` |
| [`paper/`](paper/README.md) | Current 23-page working preprint, LaTeX, figures, tables and historical ancillary evidence |
| [`release_validation/`](release_validation/README.md) | Build, test, source-integrity and review records, including known failures |
| [`src/`](src/), [`configs/`](configs/), [`scripts/`](scripts/), [`tests/`](tests/) | Earlier implementation and utilities; some historical commands depend on an unavailable `peg_bench` package |
| [`artifact_snapshot/`](artifact_snapshot/), [`paper_tables/`](paper_tables/), [`review_bundle/`](review_bundle/) | Historical proxy evidence and audits, distinct from new cash/inventory ledgers |
| [`docs/`](docs/) | Existing GitHub Pages presentation of the earlier study; use `paper/main.pdf` for the updated paper |

### Run the supported code

From a fresh clone on Linux, use the verified Python 3.10 environment and the research dependency file:

```bash
git clone https://github.com/computational-decision-lab/peg-bench.git
cd peg-bench
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r research/kdd2027/requirements.txt
python -m pip check
make test-research
make check-evidence
```

The 74 research tests use synthetic inputs. They require no licensed market feed or dataset download. Run a small complete ledger-to-inference example without third-party Python packages:

```bash
# Choose an output path that does not already exist.
python -S research/kdd2027/run_software_demo.py --output-dir /tmp/peg-demo-new
```

This produces session ledgers, a declared comparison plan, paired results and a manifest. It is a software demonstration, not an additional empirical result. With TeX Live and `latexmk` installed, `make paper` rebuilds the manuscript.

For full runs, use the [task-specific instructions](research/kdd2027/README.md), [finite-task recipe](research/kdd2027/minimal_mechanism/README.md) and [November extension recipe](research/kdd2027/prospective_20261103/README.md). Retail needs the official UCI input; cloud needs its source trace; financial reruns need authorized snapshots in the expected format. Always choose fresh output directories. Six large synthetic profiling inputs are omitted from the release and regenerated from recorded seeds.

## R — Result: completed work and observed findings

The rows below are separate studies. Their metrics, time periods and resampling units are not interchangeable. Values are documented in the [paper](paper/main.pdf), [historical task summaries](research/kdd2027/experiments/) and [November evidence](evidence/completed_20261103/).

| Completed study | Observed result | Interpretation limit |
| --- | --- | --- |
| Matched finance, four test dates | At 5 s under validation-selected combined mappings and 3 bps plus lagged spread, VQ64 minus LightGBM mean daily cash difference is **+66.7 USDT**; pointwise 95% interval with one-day blocks **[−83.7, 245.5]** | The interval spans zero and mean cash results remain negative. Snapshot construction/event availability remain unverified |
| Retail, 2011 window | LightGBM simulated cost is **2.57%** below Ridge; paired date-block intervals exclude zero | Exploratory comparison in one observed-sales scenario; no causal business-savings claim |
| Cloud-capacity simulation | Relative model performance reverses across two test dates | Date-sensitive simulation evidence, not established production savings |
| Independent-episode finite task | Nominal 95% coverage is **92.0%, 94.2%, 94.2%** at 16, 64, 256 episodes; primary-cost selection gain is zero | The 16-episode result undercovers; larger-sample estimates are compatible with 95% within Monte Carlo uncertainty, not a guarantee |
| Dependent-path calibration | At persistence **0.98**, 256 days: null coverage **47.6% / 77.0%** for one- / four-day blocks | Fixed short blocks fail in this controlled process; rates do not establish coverage for empirical series |
| Frozen retail assessment, 2010 window | Selected LightGBM cost is **3.90%** below selected Ridge; MSE and utility select the same LightGBM, so selection gain is **zero** | Same merchant as 2011, not cross-business validation or a new ranking reversal |
| Complete-pipeline profiling | **14 configurations × 3 repeats = 42 runs**; million-event runs **1.180–3.770 s**; maximum sampled process-tree RSS **532.2 MiB** | Two small eight-feature Ridge predictors, uncontrolled cache/host load; not market-scale throughput or general parallel speedup |

**Engineering validation recorded on December 4, 2026:**

- **74 research tests passed:** 29 replay/inference, 8 empirical accounting, 11 finite evaluation, 6 mechanism training and 20 extension checks; dependency checks passed.
- **22 website checks passed.** The legacy root suite had **16 passes and two import errors**. `make test` still encounters these errors; `make test-research` is the supported research suite.
- **310 frozen-evidence files and 65 copied source/protocol/summary files** passed hash checks. The paper source archive compiled independently with matching extracted PDF text; no overfull boxes or unresolved references remained. Four underfull text-box warnings remain.
- A document/result review using Claude Opus found no confirmed blocking numerical or scientific-scope inconsistency in its supplied packet. This was not an experiment execution or acceptance assessment; see [the review and qualification](release_validation/opus_review.md).

## T — Takeaways: present scope and next development steps

The implemented evaluator makes comparisons auditable, but correct state accounting alone does not ensure calibrated inference or useful model selection. Undercoverage and zero selection gain are retained research results, not removed as unsuccessful experiments.

| Area | Current status | Next concrete step |
| --- | --- | --- |
| Reference ledger, paired inference and synthetic validation | Implemented and tested | Extend only with declared task semantics and corresponding checks |
| Unified software architecture | Independent task programs plus a composable reference path | A common task interface is future refactoring; it is not implemented in this release |
| Historical preprocessing package | `peg_bench.data.window_index` and `panel_builder` are missing; other archived commands also import missing modules | Recover original source or separately implement and validate replacements; do not claim historical equivalence from test success alone |
| Financial reconstruction | Matched forecasts, complete configurations and raw-event timing are not fully available | Recover authoritative inputs and timing provenance before claiming full replay or leakage-free evaluation |
| Statistical/generalization evidence | Fixed-block undercoverage and same-merchant limits documented | Freeze new interval-method studies and evaluate unseen periods or additional merchants |
| Paper | Buildable working preprint | Apply target-venue format, length and anonymization requirements before submission |

The legacy-source investigation is recorded in [the import diagnosis](release_validation/legacy_import_diagnosis.json). The archived [`reproduce_tables.py`](artifact_snapshot/scripts/reproduce_tables.py) prints a source map with original-machine paths; it does not regenerate the tables. Historical summaries support inspection, not complete score-path replay. The [release scope](RELEASE_SCOPE.md) specifies these boundaries.

Code is released under the [MIT license](LICENSE). External datasets keep their own terms: the UCI retail derivatives are attributed under [CC BY 4.0](evidence/completed_20261103/README.md). Raw commercial feeds and reconstructed commercial L2 tensors are excluded. The [Hugging Face evidence mirror](https://huggingface.co/datasets/colin-wang-research/peg-bench) requires approved authenticated downloads; it is not needed for the synthetic quick start.

[Earlier research website](https://computational-decision-lab.github.io/peg-bench/) · [Current paper source](paper/README.md) · [Full validation record](release_validation/README.md)
