# PEG-Bench Public Research Release

> Research site: [computational-decision-lab.github.io/peg-bench](https://computational-decision-lab.github.io/peg-bench/)

## December 2026 update: matched evaluation and completed extensions

PEG-Bench separates observed rankings, paired uncertainty, and frozen model-selection value. The updated research release adds candidate-specific state accounting, matched finance and public-trace simulation code, finite-task evaluation, and the three experiments completed on November 3, 2026.

- [Updated paper (PDF)](paper/main.pdf) and [buildable LaTeX source](paper/README.md).
- [Research code and reproduction commands](research/kdd2027/README.md).
- [Dependent-path calibration, earlier-year retail, and pipeline profiling](research/kdd2027/prospective_20261103/README.md).
- [Frozen extension evidence and provenance](evidence/completed_20261103/README.md).
- [Release validation and remaining limitations](release_validation/README.md).

The dependent-path study retains the observed undercoverage: at persistence 0.98 over 256 days, nominal 95% null intervals cover in 47.6% / 77.0% of repetitions with one- / four-day blocks. The 2010 same-merchant retail assessment finds a 3.90% simulated cost reduction for selected LightGBM versus selected Ridge, but both selection rules choose LightGBM and incremental selection gain is zero. These results do not replace the exploratory 2011 retail comparison (2.57%). The 42-run profile comprises 14 configurations with three repetitions each, using two small eight-feature Ridge predictors; it is not a market-throughput or general parallel-speedup claim.

Synthetic checks can run without market data. The retail reproduction uses a separately downloaded UCI Online Retail II workbook. Historical financial replay remains limited by unavailable matched source data and forecasts; publishing its code does not remove that limitation. The existing research website and historical archive below describe the earlier proxy study.

**Executable scope:** the new research suite passes 74 tests; use `make test-research` after installing its [pinned requirements](research/kdd2027/requirements.txt). The legacy root suite still has two import failures because the historical `peg_bench.data.window_index` and `peg_bench.data.panel_builder` sources were absent from the published archive and could not be recovered. Other archived preprocessing commands also reference that missing package. They are not certified runnable by this release; see [the validation record](release_validation/README.md). Historical modules were not reconstructed from tests or substituted with new implementations.

## Historical proxy release

The historical evaluator applies mapped exposures to forward-return labels and subtracts fee/impact proxies. The [research site](https://computational-decision-lab.github.io/peg-bench/) presents those released summaries, protocol, uncertainty notes, and public release boundary. They remain distinct from the cash-ledger and inventory-cost estimands in the updated paper.

This public research release provides the benchmark protocol, evaluator-facing artifacts, normalized evidence, and table/figure reproduction assets while excluding the underlying commercial market-data payloads and benchmark-ready processed arrays derived from them.

## Intended positioning
PEG-Bench provides an evaluation protocol, reference evaluator, and result-level audit evidence over licensed third-party market data. This release publishes:
- evaluator and code needed to inspect the benchmark contract
- frozen split/protocol/stress manifests
- normalized evidence files used by the paper
- historical evaluation scripts and table-source maps
- paper tables and auditable completion bundles

This release does **not** publish:
- raw vendor L2 market data
- full processed benchmark tensors/arrays reconstructed from licensed raw data
- matched historical validation/test forecasts and complete per-run configurations needed for path replay

## What the current scores measure
The post-cost proxy contribution is `position * h-step forward log-return - fee/impact proxy * absolute position change`. The implementation does not reconcile overlapping forward labels into a portfolio holding schedule. Its impact-volatility proxy also includes the current forward target, rather than using only information available at the decision time.

The historical `sharpe` field scales the mean-to-population-standard-deviation ratio by the square root of a capped sample count. It is reported as a **post-cost proxy score**, not an annualized portfolio Sharpe ratio. Historical code and CSV field names remain unchanged.

The main report card averages segment scores within each date and then across dates. The separate fixed-forecast mapping audit scores concatenated splits without those boundary resets, so its values cannot replace headline ranking scores. Ordering changes are descriptive: individual score intervals do not establish paired differences between models or statistically supported profitability.

## Why this release shape
This shape preserves result-level inspection without redistributing licensed market feeds. Access to the underlying market-data provider is necessary for raw-data reconstruction; historical replay also requires the absent forecast paths and complete run configurations.

## Directory map
- docs/: static GitHub Pages research site
- `artifact_snapshot/release/`: normalized 90D evidence snapshot used by the paper artifact
- `artifact_snapshot/scripts/`: archived table-source-map script
- `metadata/`: artifact/source manifests
- `paper_tables/generated_20260503/`: generated table CSV/TEX/MD files
- `review_bundle/`: supplemental evidence bundle
- `scripts/`, `configs/`, `src/`, `tests/`: code required to inspect and run the benchmark tooling

## Reproducibility boundary
Readers can inspect reported values in the normalized evidence and archived tables. The public archive supports result-level auditing, but lacks the matched forecast paths needed for historical replay, unified portfolio accounting, and common-day paired inference.

`python3 artifact_snapshot/scripts/reproduce_tables.py` prints the archived source map using original-machine paths; it does not regenerate the tables. Other historical evaluation scripts require inputs beyond this public archive. The arXiv source package includes a separate ancillary archive with pinned evidence and standalone table-derivation and accounting checks; its README specifies those commands and their scope.

## Quick links
- [Research site](https://computational-decision-lab.github.io/peg-bench/)
- [Technical report](https://computational-decision-lab.github.io/peg-bench/assets/peg-bench-technical-report.pdf)
- [Paper and evidence map](paper_tables/generated_20260503/)
- [Normalized 90D evidence](artifact_snapshot/release/)
- [Archived table-source map](artifact_snapshot/scripts/reproduce_tables.py)
- [Evidence mirror (access-gated)](https://huggingface.co/datasets/colin-wang-research/peg-bench): the dataset listing is public; file downloads require an approved, authenticated Hugging Face account.

GitHub Pages is enabled for this repository with the GitHub Actions source. A fork must enable Pages from repository settings before its first deployment; subsequent pushes to main use the Pages workflow.
