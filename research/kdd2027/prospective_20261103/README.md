# Completed PEG-Bench extension, November 2026

The directory name records the historical planning stage; all three studies
below were implemented and completed on 2026-11-03. They extend the earlier
ledger experiments while retaining their separate identities and limitations.

| Study | Completed scope | Finding |
|---|---|---|
| Dependent-path calibration | 1,500 independent longest paths; 4,608,000 transitions; 9,000 bootstrap jobs with 1,999 draws each | At persistence rho=0.98 and 256 days, pointwise null coverage is 47.6% / 77.0% for block lengths 1 / 4. |
| Earlier-year retail | 256 products, 61 dates, three models, fixed versus selected safety, four fixed-action fee valuations | Selected LightGBM minus selected Ridge mean cost is -0.03571993. Both selection rules choose LightGBM, giving zero selection gain. |
| Complete pipeline | 42 subprocess runs: N=100k/1M, E=1/16/256, W=1/2/4 where W<=E | Actual frozen inference and evaluation stages are measured. Worker outputs agree; synthetic small-model timings do not establish real-market throughput. |

Source bytes remain frozen. `dependence_protocol.json` is the synthetic protocol.
`frozen_research_design.tex` preserves the historical pre-execution manuscript
design for provenance; its future-tense wording is not the current experiment
status and it is not an updated full paper.

## Environment and checks

Install `research/kdd2027/requirements.txt` using the environment instructions in
the parent README. The three extensions themselves do not require PyTorch;
the combined research requirements also support the earlier empirical and
representation-model tests. Run from the repository root:

```bash
python -m unittest discover -s research/kdd2027/prospective_20261103 -p 'test_*.py' -v
```

This runs 8 dependence, 7 retail and 5 profiling tests. They check time ordering,
state accounting, bootstrap reproducibility, exact finite-horizon reference
values, actual model computation and subprocess serial/parallel agreement.

## New-run reproduction

Replace `NEW` with a fresh output directory and use explicit output arguments.
The retained profiler source has a historical machine-specific default; the
commands below override it. Run the heavy stages sequentially on a CPU machine
with at least 12 GiB free disk space. Saved models, inputs, protocols and source
hashes are checked between stages; do not edit the source during a run.

```bash
python research/kdd2027/prospective_20261103/dependence.py \
  --pilot --output NEW/dependence_pilot
python research/kdd2027/prospective_20261103/dependence.py \
  --output NEW/dependence_formal
python research/kdd2027/prospective_20261103/validate_dependence.py NEW/dependence_formal

python research/kdd2027/prospective_20261103/retail_replication.py freeze \
  --output NEW/retail \
  --manuscript research/kdd2027/prospective_20261103/frozen_research_design.tex
python research/kdd2027/prospective_20261103/retail_replication.py selftest \
  --output NEW/retail_synthetic_pilot.json
python research/kdd2027/prospective_20261103/retail_replication.py develop \
  --output NEW/retail --input /path/to/online_retail_II.xlsx
python research/kdd2027/prospective_20261103/retail_replication.py evaluate \
  --output NEW/retail --input /path/to/online_retail_II.xlsx

python research/kdd2027/prospective_20261103/profile_pipeline.py prepare --out NEW/profile_final
python research/kdd2027/prospective_20261103/profile_pipeline.py pilot \
  --out NEW/profile_final --n 8192 --entities 16 --workers 1
python research/kdd2027/prospective_20261103/profile_pipeline.py full --out NEW/profile_final
python research/kdd2027/prospective_20261103/build_evidence_report.py --root NEW --output NEW/evidence
```

Retail uses the first-year sheet of Daqing Chen's
[UCI Online Retail II](https://doi.org/10.24432/C5CG6D), licensed CC BY 4.0.
Download the workbook from the
[official archive](https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip).
The historical workbook SHA-256 is
`bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980`.
The raw workbook is not redistributed. The code records input provenance and
locks model/safety selection before evaluating the held-out test period.

The reporting script regenerates vector figures, machine-readable summaries
and LaTeX source from the complete new run. Compiling its report PDF separately
requires XeLaTeX, TeX Gyre Termes and Noto CJK fonts. It does not update the full
paper automatically.

## Interpretation

Retail cost contrasts are A: LightGBM selected minus Ridge selected; B:
utility-selected minus MSE-selected; C: LightGBM selected minus fixed safety 1.
Negative cost differences favor the left candidate. Utility selection gain is
the negative of B. The zero selected-path difference is an identity, not
additional evidence of a ranking reversal or calibrated uncertainty.

Coverage conditions on the declared synthetic process and policies. Same-merchant
earlier-year retail is not cross-business validation or identified real savings.
Retail date-block intervals condition on fixed products and fitted policies;
their real-data coverage is not established. The profiler measures a small
synthetic workload with uncontrolled cache and background load. Historical
financial event-timing gaps remain unresolved. New interval methods require a
new frozen protocol rather than tuning these completed experiments to force
nominal coverage.
