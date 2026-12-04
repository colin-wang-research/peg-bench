# PEG-Bench earlier-year retail replication — completed 2026-11-03

Frozen selected-safety LightGBM has lower simulated cost than frozen selected-safety Ridge in the held-out October–November 2010 window. Both model-selection rules chose LightGBM before testing, so incremental utility-selection gain is exactly zero. Prediction MSE and simulated cost both favor LightGBM in this window; this result does **not** supply a new ranking reversal.

## Scope and immutable execution order

- Protocol froze at 2026-11-03T14:29:13.778948+00:00; selection locked at 2026-11-03T14:31:44.893015+00:00; test aggregation began at 2026-11-03T14:32:34.662178+00:00.
- Source: UCI Online Retail II, DOI 10.24432/C5CG6D, CC BY 4.0, official first-year worksheet. Official source ZIP and XLSX and source-page hashes are retained.
- Training: 2009-12-01–2010-08-31. Mapping: 2010-09-01–09-15. Selection: 2010-09-16–09-30. Test: 2010-10-01–11-30.
- 1,783 training-eligible products; first 256 lexicographic codes frozen. 62,720 training labels, 61 test decision dates / 15,616 product-days, and 60 two-day test label dates / 15,360 labels.
- Development workbook scan discarded rows outside development before using quantities or aggregation. The test panel and test costs were only constructed after model IDs, mappings, input hash and fitted artifacts were locked.
- Neither model was refit after mapping/selection. Source script still matches the pre-data frozen hash. No test-dependent parameter changes were made.

## Primary results

All costs below are normalized simulated cost per product-day at order fee 0.1; lower is better. They are not GBP, revenue, or realized business savings.

| Model | Frozen safety | Test MSE | Mean simulated cost | Holding | Shortage | Ordering |
|---|---:|---:|---:|---:|---:|---:|
| Seasonal | 1 | 729.097719 | 1.47440417 | 0.81959212 | 0.63565862 | 0.01915343 |
| Ridge | 2 | 249.284233 | 0.91706784 | 0.20852143 | 0.67314682 | 0.03539959 |
| LightGBM | 1.5 | 246.752609 | 0.88134791 | 0.14563712 | 0.70547897 | 0.03023181 |

LightGBM selected mapping reduces simulated mean cost by 3.90% relative to Ridge selected mapping in this fixed window. This comparison uses independently chosen safety factors (1.5 versus 2), so it evaluates complete frozen predictor-plus-mapping candidates.

| Contrast | Mean cost difference | Block length | Pointwise 95% interval | Bonferroni family interval |
|---|---:|---:|---|---|
| A: LightGBM selected − Ridge selected | -0.03571993 | 7 days | [-0.04755619, -0.02462848] | [-0.05021346, -0.02251655] |
| B: Utility-selected − MSE-selected | +0.00000000 | 7 days | [+0.00000000, +0.00000000] | [+0.00000000, +0.00000000] |
| C: LightGBM selected − fixed safety 1 | -0.07716969 | 7 days | [-0.09559061, -0.05836603] | [-0.09941562, -0.05412750] |
| A: LightGBM selected − Ridge selected | -0.03571993 | 14 days | [-0.04481465, -0.02701737] | [-0.04703860, -0.02524308] |
| B: Utility-selected − MSE-selected | +0.00000000 | 14 days | [+0.00000000, +0.00000000] | [+0.00000000, +0.00000000] |
| C: LightGBM selected − fixed safety 1 | -0.07716969 | 14 days | [-0.09806797, -0.05584343] | [-0.10214328, -0.05155945] |

- Both predeclared nondegenerate contrasts (A and C) exclude zero under both block lengths and the three-contrast Bonferroni adjustment. These are approximate date-block intervals, not empirically certified real-data coverage.
- B is exactly zero because the MSE and cost selection rules chose the same frozen LightGBM candidate on September 16–30. Its [0,0] interval is an identical-policy degeneracy, not evidence that the inference procedure is calibrated for distinct equal-value policies.
- B is stored on the cost-difference scale. The corresponding utility-selection gain is its negative, also zero.
- The 19,999 circular moving-block resamples use common dates across all 256 products and all three contrasts. Product-day pairs are not independent sampling units. Original daily outcomes are resampled without re-simulating state.
- Fee sensitivities 0, 0.1, 0.5 and 1 revalue six frozen action paths. They do not choose new policies at each fee.

## Validation and measured resources

- Seven unit tests and a four-product synthetic learner/replay/bootstrap pilot passed before real-data fitting.
- A separate scalar replay reproduced all states and costs for first, middle, and last product in each of six saved paths (1,098 checked product-days). It checks one-day delivery, once-only receipt, integer ordering, lost sales and terminal pending orders.
- Frozen model/input/protocol hashes, pretest lock chronology, cost sums, all scenario aggregates, fee invariance of actions, and every stored interval quantile passed the output audit.
- Development stage: 75.53 seconds, including XLSX reading; Ridge fit 0.24 seconds and LightGBM fit 26.38 seconds.
- Test stage: 34.00 seconds, including XLSX reading, inference, six ledgers and bootstrap. Test-process peak RSS: 198.8 MiB. These are single observed runs, not scalability claims.
- Four compute threads maximum; no GPU. Source download is 43.5 MB ZIP / 43.5 MB XLSX and is stored once in the shared source directory.
- Initial MANIFEST.json was generated before the final stdout log flush; its sole post-flush mismatch is evaluate.log. FINAL_MANIFEST.json is the authoritative finalized hash list. All frozen scientific artifacts passed unchanged.

## Limitations and manuscript use

This is an additional earlier-year holdout at the same merchant, under the specified observed-sales inventory simulator. It neither identifies latent customer demand nor real inventory counterfactuals, and supplies no cross-business evidence. There are 61 common dates, one training fit per learner, one product subset, and two prespecified block lengths. The study does not estimate real-data coverage or regret relative to an unknown optimal policy.

The current 2011 retail result remains a distinct exploratory result; do not overwrite its -0.02643 contrast or 2.57% figure with this experiment. This 2010 protocol uses separate mapping and selection windows and candidates with different frozen safety factors. A reasonable manuscript addition reports this as a pre-frozen same-merchant temporal replication of the full evaluation procedure, retaining the zero selection-gain result and the absence of ranking reversal.

## Reproduction and files

Outputs: `/data-hk/active/peg_public_datasets/experiments/peg_bench_continuation_20261103/retail`
Source: `/opt/projects/research/peg/kdd-mlf-2026/research/kdd2027/prospective_20261103/retail_replication.py`
Tests: `/opt/projects/research/peg/kdd-mlf-2026/research/kdd2027/prospective_20261103/test_retail_replication.py`

Use a fresh output directory for reproduction; the program refuses to overwrite a selection lock. Activate the pinned CPU environment, then run `freeze`, the unit tests and `selftest`, `develop`, and finally `evaluate`. Frozen statistical and model parameters are in FROZEN_PROTOCOL.json; source/model/input hashes are in the protocol, SELECTION_LOCK.json, SOURCE_DOWNLOAD_MANIFEST.json, and FINAL_MANIFEST.json.

Official source: https://archive.ics.uci.edu/dataset/502/online+retail+ii
