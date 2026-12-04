# Completed experiment evidence, 2026-11-03

This snapshot preserves the bytes of the completed experiment artifacts. `PUBLIC_MANIFEST.json` lists included files and SHA-256 values, plus six omitted synthetic profiling inputs that can be regenerated from their recorded seeds. Original manifests retain original-machine paths as provenance; these are not required output locations for a new run.

## Authoritative results

- `dependence_formal/`: all 72 summary cells, 36,000 interval records, 1,500 path seeds, synthetic trajectories and finite-horizon truths. These controlled results do not establish coverage for empirical finance or retail series.
- `retail/`: frozen development and selection artifacts, six candidate-specific inventory paths, 61-date paired differences and intervals. `FINAL_MANIFEST.json` is authoritative. The earlier `MANIFEST.json` preceded the last stdout flush; its only recorded drift was `evaluate.log`. The corresponding audit finding is retained.
- `profile_final/`: 42 completed timed runs (14 configurations, three repetitions), frozen model/source records and aligned outputs. The earlier failed profiling attempt is excluded. Million-event timing and sampled process-tree memory concern the declared synthetic workload only.
- `qa/`: historical November audits and environment records. Their timestamps distinguish them from the new [release validation](../../release_validation/README.md); they are not represented as fresh reruns.
- `evidence/`: numerical summary and three vector figure pairs.

Reproduction commands are in [the extension README](../../research/kdd2027/prospective_20261103/README.md). Run experiments in new output directories. Frozen code is retained byte-for-byte because the experiment protocols hash the scripts.

## Data provenance and licensing

The retail experiment derives product-day quantities from Chen, D. (2012), *Online Retail II*, UCI Machine Learning Repository, DOI [10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The transformation aggregates observed sales into daily product histories and simulates inventory; it is not a causal estimate of business savings. This release's derived retail panels retain that attribution and license. No customer identifiers or raw transaction workbook are included.

Download the original workbook separately from the [official archive](https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip). The workbook SHA-256 is `bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980`.

The dependence and profiling data are synthetic. Vendor market feeds and reconstructed commercial L2 tensors are excluded. Fitted model files are historical artifacts; rerunning the documented training stages produces fresh models rather than requiring arbitrary pickle loading.
