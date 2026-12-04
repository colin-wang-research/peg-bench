# Independent retail results verification

The independent verifier imports no retail experiment functions and refits no model. It recomputes all 6 saved paths using scalar physical-inventory accounting for 93,696 product-day updates. Integer arrivals, once-only receipt, inventory conservation, orders, sales, shortage, holding/ordering charges, and terminal on-hand/pending values agree.

All 24 fixed-path fee summaries, 1,464 daily cost summaries, A/B/C paired daily contrasts, prediction MSE, saved bootstrap draws and confidence limits agree. Both 19,999-repetition bootstrap arrays were independently reconstructed from frozen seeds and common circular date blocks. Source bytes, frozen protocol/source hashes, selection-lock artifacts, and lock-before-test chronology agree.

Cost differences are A = -0.035719932260384564, B = 0, C = -0.0771696858728455; lower cost favors the left candidate. Both selectors chose LightGBM, so the measured selection utility gain is zero.

**Final validation passed: 1,684 checks.** The authoritative `FINAL_MANIFEST.json` now binds 39 final output files and three source/report files; all final hashes match. The original `MANIFEST.json` still records `evaluate.log` before final stdout append, as expected. That historical drift remains in `historical_findings` and in `retail_independent_results_audit_before_final_manifest.json`; the original record was not overwritten. It has no numerical effect.

Exact checks and failure are in `retail_independent_results_audit.json`; rerun source is `verify_retail_results_independent.py`.
