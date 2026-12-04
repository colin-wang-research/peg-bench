# PEG-Bench

**Auditing predictive rankings against post-cost decision outcomes**

[中文说明](README.zh-CN.md) · [Working paper](paper/main.pdf) · [Research release](research/kdd2027/README.md) · [Frozen evidence](evidence/completed_20261103/README.md) · [Release validation](release_validation/README.md)

PEG-Bench is a research benchmark and software artifact for testing whether a model that ranks well on prediction metrics also performs well after decisions, state transitions, and modeled costs are included. This repository contains two related but separate lines of work: an experimental KAIROS-X/PEG-Bench modeling pipeline in the root `src/` tree, and a newer, bounded research release in `research/kdd2027/`. They do not share a universal task API or one common backtester.

The repository is for offline research and artifact inspection. It is not a trading service, exchange simulator, hosted API, or evidence of deployable live performance.

## Scope and Delivery Status

| Area | Status | What is actually available |
| --- | --- | --- |
| Root modeling pipeline | **Implemented / experimental** | Python modules and Make targets for data preparation, VQ-VAE, forecasting, preference construction, DPO, simulation, and evaluation; the synthetic demo exercises the flow on CPU |
| Stateful reference evaluator | **Implemented / supported research release** | Single-entity/session replay, candidate-specific ledgers, saved event/day records, paired date-block inference, and synthetic tests in `research/kdd2027/` |
| Financial, cloud, and retail studies | **Implemented / external-data dependent** | Task-specific code and frozen summaries; authorized source data and experiment-specific artifacts are needed for full reruns |
| Frozen November extensions | **Completed experiments** | Dependence calibration, a 2010 retail assessment, and pipeline profiling under `research/kdd2027/prospective_20261103/`; the directory name reflects the original plan, not pending work |
| Historical preprocessing/test path | **Partially implemented** | The repository retains preprocessing and tests, but the historical `peg_bench.data.window_index` and `panel_builder` modules are missing; the root test suite has import errors |
| Online service, authentication, deployment operations | **Not implemented** | No HTTP API, database, user authentication, RBAC, service health endpoints, or application deployment stack |
| Future work | **Proposed, not delivered** | Recover missing historical sources, strengthen data/event-time provenance, expand independent test periods, and add automated research CI |

No component is marked formally deprecated in repository metadata. “Legacy” below means an older experimental path with incomplete historical reproducibility, not a claim that every command has been removed.

## Research Motivation

Forecasting benchmarks often rank models by error or correlation. A sequential decision system also maps predictions to actions, carries state forward, and pays costs. Predictive and post-cost rankings can therefore differ. A ranking difference is not, by itself, evidence of statistical superiority, persistent benefit, or a better selection rule.

PEG-Bench grew out of an audit of a historical cryptocurrency limit-order-book comparison. The audit identified distinct estimands that must not be conflated: a forward-target proxy score, cash accounting under a specified non-overlapping ledger, simulated cloud capacity cost, and simulated retail inventory cost. The historical proxy was:

```text
position × h-step forward log-return − fee/impact proxy × absolute position change
```

Its overlapping forward labels are not reconciled into a portfolio holding schedule, and its historical impact-volatility proxy includes the current forward target. The field named `sharpe` is a sample-count-scaled proxy score, not an annualized portfolio Sharpe ratio. Headline scores average within dates and then across dates; a separate mapping audit concatenates splits. Historical proxy results remain descriptive under these limitations.

The benchmark separates three questions:

| Question | Evidence | Not established by that evidence alone |
| --- | --- | --- |
| Which candidate leads under a declared evaluation? | Predictive and post-cost rankings with units and fixed rules | Persistent advantage or profitability |
| Is a paired difference distinguishable from sampling variation? | Paired differences, intervals, resampling units, and multiplicity protocol | Correct coverage under arbitrary temporal dependence |
| Does a frozen selection rule improve decisions? | Independent test evaluation after selection is locked | A gain simply because a test-set winner was observed |

## System Architecture

The repository has two execution paths. The first is the earlier model-development pipeline; the second is the supported reference ledger and the independent empirical research implementations. The diagram intentionally does not connect them through a shared API.

### Experimental Modeling Pipeline

```mermaid
flowchart LR
    X["Raw L2 updates + trades<br/>or synthetic fixture"] --> D["src/data<br/>book reconstruction, features, time/volume bars"]
    D --> N["NPZ panel<br/>LOB tensors, timestamps, returns, metadata"]
    N --> V["VQ-VAE<br/>codes or continuous latents"]
    V --> B["Transformer baseline<br/>forward-return prediction"]
    B --> P["Trajectory rollout +<br/>preference-pair construction"]
    P --> T["Continuous-action DPO<br/>policy checkpoint"]
    B --> E["Baseline cost-scan<br/>evaluation"]
    ACI["Validation predictions<br/>ACI calibration"] --> PE["Artifact-driven policy<br/>backtest entrypoint"]
    VSET["Prepared validation/test panels<br/>and encoded arrays"] --> PE
    T --> PE
    E --> O["JSON / NPZ summaries,<br/>plots, Markdown report"]
    PE --> O
```

The CPU synthetic integration demo is [`scripts/run_demo.py`](scripts/run_demo.py). It generates toy L2/trade events, builds volume bars, trains a VQ-VAE and baseline, constructs preferences, trains DPO, then runs a **baseline** cost-scan backtest and writes plots/report artifacts. It does not report a DPO improvement. The separate [`scripts/run_peg_bench_dpo_stage.py`](scripts/run_peg_bench_dpo_stage.py) builds ACI calibration and preferences, trains DPO, and invokes policy backtesting from existing prepared panels/checkpoints.

### Supported Reference Evaluation Path

```mermaid
flowchart LR
    I["Aligned session CSV<br/>observations and available predictions"] --> V["reference_replay.py<br/>validate decision and next outcome"]
    S["Candidate-specific ReplayState<br/>prior position, cash, charges"] --> M["Mapping.target()<br/>uses information available at decision time"]
    V --> M
    M --> A["Apply action"]
    A --> U["Settle and update ledger"]
    O["Subsequent observed price"] -->|"accounting after the decision"| U
    S --> U
    U -->|"LedgerEvent callback"| R["recorded_replay.py<br/>events.csv, daily.csv, summary.json"]
    R --> B["paired_inference.py<br/>saved daily outputs + frozen plan"]
    P["Comparison plan<br/>dates, weights, contrasts, blocks"] --> B
    B --> Q["Paired contrasts, intervals,<br/>assumptions, provenance"]
```

`recorded_replay.record_session()` calls `reference_replay.replay()` and receives ledger events. [`run_software_demo.py`](research/kdd2027/run_software_demo.py) exercises recording and paired inference with synthetic fixtures. `paired_inference.py` analyzes already-realized daily outputs; it does not replay policies within bootstrap samples.

### Component Responsibilities

| Component | Main responsibility | Boundary / relationship |
| --- | --- | --- |
| `src/data/` | Parse L2/trade streams, reconstruct book state, derive features and time/volume bars, create sequence datasets | Raw data and derived panels are local files; no database or stream service |
| `src/models/`, `src/train/` | VQ-VAE representation, Transformer return baseline, continuous Gaussian action policy, and training loops | Root dependencies are broad and unpinned; many configs default to CUDA |
| `src/preference/` | Roll out candidate trajectories, compare utility/risk metrics, filter and serialize preference pairs | Preference criteria are experiment rules, not human preference labels or market ground truth |
| `src/simulation/` | Apply position limits, risk stops, fees, and depth/volatility-based impact approximation | No order book matching, queue priority, verified fills, or endogenous market response |
| `src/eval/`, `src/evaluation/` | Baseline/policy backtests, realism-ladder summaries, metrics, plots, and reports | Offline analysis over prepared panels/checkpoints; not live monitoring |
| `research/kdd2027/reference_replay.py`, `recorded_replay.py`, `paired_inference.py` | Reference state ledger, event/day recording, and paired date-block inference | Separate composable research path; standard-library core |
| `research/kdd2027/*_empirical.py`, `finite_mdp.py`, `prospective_20261103/` | Separate finance, cloud, retail, finite-task, dependence, replication, and profiling studies | Task-specific implementations; they do not share a universal simulator |

## Data and Reproducibility

### Data Lifecycle

| Stage | Input/output | Integrity and limitation |
| --- | --- | --- |
| Source | Licensed market L2/trade files, public trace/retail datasets, or synthetic fixtures | Raw commercial data and complete reconstructed L2 tensors are not redistributed |
| Normalize | Order-book reconstruction and feature/bar generation; NPZ panels contain tensors, timestamps, targets, and related features | Multi-day preprocessing supports chronological splits, per-day manifests, checkpointing, and optional process workers; this does not independently verify vendor event-arrival semantics |
| Train/evaluate | Local checkpoints, encoded arrays, preference pickle files, JSON/CSV/NPZ reports, and figures | Outputs are local filesystem artifacts; run-specific input requirements are documented with each protocol |
| Freeze/audit | JSON protocols, source/artifact SHA-256 manifests, normalized paper tables | `make check-evidence` validates archive hashes/sizes; it does not numerically rerun every experiment |

The original multi-day preprocessor defines a four-pair BTC/ETH and Binance/OKX universe, time/volume bars, multiple return horizons, chronological train/validation/test splits, stress-day selection, process-pool workers, and checkpoint files. The public frozen evidence is narrower: a fixed 90-day crypto microstructure setting, with asset/venue/time-period bias. Do not infer broad market generalization from it.

The newer research release covers different inputs and estimands:

- **Finance:** exact authorized snapshots for 11 dates from 2025-09-28 to 2025-10-08, split 5/2/4 days. The original event-arrival timing was not recovered, so this is not a validated causal feed replay.
- **Cloud:** Alibaba 2018 machine-usage trace transformed into a capacity simulation; not measured production savings.
- **Retail:** [UCI Online Retail (2011)](https://doi.org/10.24432/C5BW33) and the separate [Online Retail II workbook (2010)](https://doi.org/10.24432/C5CG6D), both attributed under CC BY 4.0. The 2010 experiment is a same-merchant assessment, not cross-merchant validation.
- **Synthetic studies:** finite MDP and dependent-path coverage experiments use controlled artificial environments; their statistical results do not certify coverage for real series.

The public release excludes raw vendor feeds, full processed tensors, model checkpoints, and per-observation predictions. See the [research guide](research/kdd2027/README.md), [empirical protocols](research/kdd2027/EMPIRICAL_PROTOCOL_20261015.md), [cloud protocol](research/kdd2027/CLOUD_EMPIRICAL_PROTOCOL_20261015.md), [retail protocol](research/kdd2027/RETAIL_EMPIRICAL_PROTOCOL_20261015.md), and [release scope](RELEASE_SCOPE.md) before attempting a full rerun.

### Selected Completed Findings

These are distinct studies with different metrics and sampling units.

| Study | Observed result | Scope of inference |
| --- | --- | --- |
| Matched finance, four test dates | At 5 s, under validation-selected combined mappings and 3 bps plus lagged spread, VQ64 minus LightGBM mean daily cash difference is **+66.7 USDT**; pointwise 95% one-day-block interval **[−83.7, 245.5]** | Interval includes zero; mean cash outcomes remain negative; snapshot/event timing limitations apply |
| Retail, 2011 window | LightGBM simulated cost is **2.57%** below Ridge | Exploratory comparison; paired date-block intervals exclude zero, but this is not a causal savings estimate |
| Frozen retail assessment, 2010 window | Selected LightGBM cost is **3.90%** below selected Ridge; MSE and utility select the same LightGBM, so incremental selection gain is **zero** | Same merchant as 2011, fixed products and fitted policies |
| Independent-episode finite task | Nominal 95% coverage is **92.0%, 94.2%, 94.2%** at 16, 64, and 256 episodes; primary-cost selection gain is zero | The 16-episode result undercovers; larger estimates are compatible with 95% within Monte Carlo uncertainty |
| Controlled dependence calibration | At persistence 0.98 over 256 days, null coverage is **47.6% / 77.0%** for one- / four-day blocks | Synthetic-path result; short blocks under-cover in this design, not a measured empirical-series guarantee |
| Pipeline profiling | 14 configurations × 3 repeats = **42 runs**; million-event synthetic workloads took **1.180–3.770 s**, maximum sampled process-tree RSS **532.2 MiB** | Two small eight-feature Ridge predictors and uncontrolled host/cache load; not market throughput or a general speedup claim |

Cloud capacity results reverse relative performance across two test dates. See the source tables and qualifications in the [paper](paper/main.pdf) and [completed evidence](evidence/completed_20261103/README.md).

## Installation and Usage

### Supported Research Environment

The bounded research release is validated on Linux with Python 3.10+ and the pinned CPU dependencies in [`research/kdd2027/requirements.txt`](research/kdd2027/requirements.txt): NumPy 1.26.4, SciPy 1.14.1, scikit-learn 1.5.2, LightGBM 4.5.0, pandas 2.2.3, Matplotlib 3.9.2, PyTorch 2.5.1+cpu, openpyxl 3.1.5, and psutil 6.1.1. From a fresh clone:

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

The suite uses synthetic inputs and does not download or refit empirical datasets. Run the complete standard-library replay/inference demonstration in a fresh temporary directory:

```bash
demo_root="$(mktemp -d)"
python -S research/kdd2027/run_software_demo.py --output-dir "$demo_root/run"
```

This is software validation only, not an additional historical result. The [research README](research/kdd2027/README.md) documents reference replay, paired inference, empirical commands, input schemas, and output-directory requirements.

### Experimental Root Pipeline

The root [`requirements.txt`](requirements.txt) is unpinned and includes optional notebook/logging packages; it is not the supported reproducible environment. The pinned research environment includes the core libraries needed by the CPU synthetic demo. Run it outside the repository working tree so its fixed `outputs/demo` path cannot collide with existing artifacts:

```bash
source .venv/bin/activate
python -m pip install tqdm pyyaml  # root trainer and YAML-configured CLIs; omitted from the research lock file
repo_root="$(pwd)"
demo_root="$(mktemp -d)"
(cd "$demo_root" && "$repo_root/.venv/bin/python" "$repo_root/scripts/run_demo.py")
```

The demo writes synthetic data and model artifacts under `outputs/demo/` in that temporary directory. For the config-driven pipeline, Make targets are declared in [`Makefile`](Makefile): `make preprocess`, `make train-vqvae`, `make train-baseline`, `make build-preferences`, `make train-dpo`, and `make evaluate`. These require the expected raw panels, checkpoints, and intermediate files. Review YAML paths and device settings before running: several historical configs contain machine-specific absolute paths or default to CUDA. A new output directory is recommended for every run.

The separate [`scripts/run_peg_bench_dpo_stage.py`](scripts/run_peg_bench_dpo_stage.py) consumes prepared train/validation/test panels, encoded arrays, a baseline checkpoint, and validation predictions for ACI calibration. It freezes preference construction and trains a DPO checkpoint before calling the policy backtest. It is a research-stage command, not part of the minimal synthetic demo and not a service deployment.

There is no project package installer (`pyproject.toml`/`setup.py`), service process, database migration, or API server. `make paper` builds `paper/main.tex` and requires TeX Live with `latexmk`.

## Testing and Engineering Quality

### Recorded Validation

The release validation snapshot recorded on 2026-12-04 reports:

- **74 supported research tests passed:** 29 replay/inference, 8 empirical accounting, 11 finite-task evaluation, 6 mechanism-training, and 20 November-extension tests; pinned-environment dependency check passed.
- **22 static-site checks passed.**
- **Legacy root tests:** 16 passed and two import errors because `peg_bench.data.window_index` and `peg_bench.data.panel_builder` are missing. Four other archived modules import missing package components. `make test` therefore remains failing; this is not hidden by the supported research suite.
- **Integrity:** 310 frozen-evidence files passed manifest hash/size checks; 65 copied research sources/protocols/summaries passed recorded hash checks. Integrity checks do not rerun model fitting or numerical analyses.
- **Paper build:** the 23-page working preprint compiled with no unresolved references or overfull boxes in the recorded check; four underfull warnings remain. Target-venue checks are outstanding.

Run `make test-research` and `make check-evidence` for the supported path. The only GitHub Actions workflow, [`.github/workflows/pages.yml`](.github/workflows/pages.yml), deploys static `docs/` on pushes to `main` or manual dispatch. It does not run Python tests or build the paper.

### Performance, Reliability, and Observability

- The multi-day data builder supports bounded chunk processing, optional process workers, per-day checkpoints, and protocol/manifest outputs. The profiling experiment measures an offline synthetic workload; it does not establish exchange-scale throughput.
- Replay/inference paths validate input continuity, common coverage, market fingerprints, terminal treatment, and declared comparison plans. Hash manifests provide artifact integrity evidence, not semantic correctness on their own.
- Scripts generally emit console output and local JSON/CSV reports. There is no centralized logging, metrics backend, alerting, service health check, scheduler, or high-availability/recovery layer.
- Output artifacts are filesystem-based. No automated backup/restore, transactional artifact store, or operational rollback procedure is provided.
- Simulation uses fees and a visible-depth/volatility impact approximation, bounded by configured slippage; it does not perform matching-engine execution or model queue position, latency, financing, or market feedback.

## Security and Operational Boundaries

- This is a local/offline CLI research repository, not a network service. Authentication, authorization/RBAC, tenant isolation, and API access controls are not applicable implementations because those service surfaces do not exist.
- The legacy Tardis downloader reads `TARDIS_API_KEY` from the environment (and accepts a CLI argument). No API key or commercial raw feed is included. Prefer an environment/secret manager over command-line arguments, shell history, or committed config files; check vendor terms before downloading or redistributing data.
- Several old YAML/scripts retain machine-specific paths. Replace them with paths in your own environment before use; do not treat those values as portable defaults.
- No personal data is intentionally included. Public results are normalized evidence derived from licensed market sources; they are not trading advice or a guarantee of execution quality.

## Repository Map

```text
.
├── src/                         # Earlier data, model, preference, simulation, evaluation modules
├── scripts/                     # CLI entry points, experiment orchestration, audit utilities
├── configs/                     # YAML experiment configurations (some historical paths need editing)
├── tests/                       # Legacy root test suite; known missing-package import errors
├── research/kdd2027/            # Supported reference and task-specific research implementations
├── evidence/completed_20261103/ # Frozen normalized evidence, protocols, and audits
├── paper/                       # Working paper, LaTeX sources, figures, and tables
├── artifact_snapshot/           # Historical proxy artifacts; not a complete raw-data replay
├── docs/                        # Static research website deployed through GitHub Pages
├── site_tests/                  # Static-site contract tests
├── release_validation/          # Recorded tests, integrity, build, and review results
├── Makefile                     # Local demo/train/test/evidence/paper targets
└── .github/workflows/pages.yml  # Static Pages deployment only
```

## Known Gaps and Engineering Priorities

These are recommended priorities based on the inspected repository, not a promise of scheduled delivery.

1. **Restore or retire missing historical modules deliberately.** Recover the original `peg_bench.data.*` sources or validate a replacement and then repair the root tests; do not claim historical equivalence from a green research-only suite.
2. **Make the reproducible environment consistent.** Pin and document a supported environment for the root modeling pipeline, normalize machine-specific config paths, and add Python tests plus evidence checks to CI.
3. **Strengthen empirical provenance.** Recover authoritative finance event-time inputs, verify snapshot construction, and expand held-out periods/merchants with a frozen statistical protocol.
4. **Keep operational scope proportionate.** If the project becomes a service, first define its threat model and run lifecycle, then add credentials isolation, structured logs/metrics, health checks, recovery, and deployment controls. These are not needed to present the current offline artifact as a service.

## Further Documentation and License

- [Research implementation and commands](research/kdd2027/README.md)
- [Statistical protocol](research/kdd2027/STATISTICAL_PROTOCOL.md)
- [Finite-task implementation](research/kdd2027/minimal_mechanism/README.md)
- [Completed November experiments](research/kdd2027/prospective_20261103/README.md)
- [Release scope](RELEASE_SCOPE.md) and [release validation](release_validation/README.md)
- [`DESIGN.md`](DESIGN.md) and [`PRODUCT.md`](PRODUCT.md) describe the static research website's presentation/product requirements; they are not backend architecture specifications.
- [Working paper](paper/main.pdf) and [paper build notes](paper/README.md)

Code is licensed under the [MIT License](LICENSE). External datasets retain their own conditions. UCI Online Retail and Online Retail II derivatives are attributed under [CC BY 4.0](evidence/completed_20261103/README.md). Raw commercial feeds and reconstructed L2 tensors are excluded from this release.

[Research website](https://computational-decision-lab.github.io/peg-bench/) · [GitHub repository](https://github.com/computational-decision-lab/peg-bench)
