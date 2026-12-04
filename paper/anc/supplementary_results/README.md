# Supplementary paired comparisons and replay measurements

This self-contained bundle supports the additional PEG-Bench results reported from the 2026-10-16 analysis. It contains derived evaluation records only. It includes no raw market observations, trained model weights, or data-discovery records.

Run from this directory, with Python 3 and NumPy:

```bash
python3 verify_results.py
```

The script resolves inputs beside itself, makes no network requests, and writes `verification_report.json`. It checks file fingerprints, reconstructs every saved bootstrap draw from daily outcomes and independently regenerates its date indices from the recorded seed. It then reconstructs the six displayed confidence intervals, the cost decomposition, cloud contrasts, and measured replay medians. It performs no training or performance reruns.

## Retail

`retail_paired_daily.csv` contains paired mean costs over 256 products on 61 common dates (2011-10-01 through 2011-11-30). `retail_daily_components.csv` provides model-level daily inventory, shortage and order-frequency means. At order coefficient 0.1, cost is `0.05 * mean_inventory + mean_shortage + 0.1 * order_fraction`. Quantities use product training-sales normalization; these are observed-sales simulation costs, not measured monetary savings.

The compared pairs are LightGBM minus Ridge, LightGBM minus Seasonal, and KMeans64 minus LightGBM. Negative differences favor the first model. `retail_paired_intervals.csv` and `retail_summary.json` hold the results. The two `retail_bootstrap_block_*.npz` files contain all 19,999 shared circular date-block index draws and contrast means, for blocks of 7 and 14 dates. Their NumPy generator seeds are 20261023 and 20261030. Pointwise endpoints use quantiles 0.025 and 0.975; nominal three-contrast Bonferroni endpoints use 0.05/6 and 1−0.05/6.

LightGBM reduces cost by 2.57% versus Ridge, with mean difference −0.02643. Its 7- and 14-day pointwise intervals are [−0.04660, −0.00838] and [−0.05028, −0.00545]. The additive components are −0.04983 shortage cost, +0.02678 holding cost and −0.00338 order cost. These are post-hoc exploratory comparisons on frozen paths. Circular resampling assumes sufficient temporal regularity; the three-contrast adjustment does not correct the full model-selection process or establish independent replication.

## Cloud

`cloud_daily_models.csv`, `cloud_daily_contrasts.csv`, `cloud_entity_day_contrasts.csv`, and `cloud_aggregate.csv` retain the two-day model means and all six pairwise comparisons for 256 fitting entities and 148 held-out entities. The latter have earlier observed histories. Costs use the capacity simulation's switching coefficient 0.1. Trace days 6 and 7 are the source's zero-based day indices.

LightGBM minus persistence changes from −0.0229 to +0.0407 in fitting entities and from −0.0181 to +0.1014 in held-out entities. Per-entity quantiles are descriptive distributions, not confidence intervals; two dates do not establish cross-day statistical significance.

## Synthetic replay

`synthetic_replay_scaling.csv` retains three measured repetitions for each size, entity count and chunk setting. `synthetic_replay_validation.json` retains the original six exact chunk-equivalence checks and measurement scope. One worker processes 10,000, 100,000 or 1,000,000 synthetic events across one or sixteen independent entity states. Time chunks have 1,137 events and carry state; only the final endpoint closes the position.

The verifier reconstructs medians and throughput from the recorded repetitions and checks completeness of the original equivalence records. This lightweight bundle does not independently rerun the replay engine. Measurements include synthetic generation, mapping, accounting and final closing; they exclude I/O, model inference and event-file output. Whole-process RSS includes preceding analysis. These results measure serial synthetic replay, not parallel speedup or full real-data evaluation throughput.

`MANIFEST.json` records hashes and sizes of the inputs, verifier and this documentation. The generated verification report is excluded so verification can be rerun without changing the input manifest.
