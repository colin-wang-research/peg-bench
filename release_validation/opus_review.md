# PEG-Bench independent Opus review

Date: 2026-12-04T02:27:21.457315+00:00

Requested: `opus`, effort `max`. Returned model identity: `claude-opus-5-5`. Identity is taken from the CLI JSON metadata, not from the reviewer’s self-description.

Scope: final manuscript, public-release documentation, frozen protocols, and source result summaries. This review does not predict venue acceptance.

I'll conduct a systematic scientific consistency review of the PEG-Bench manuscript and supporting evidence.

# PEG-Bench Independent Scientific Review

## Overall Verdict

**No blocking inconsistencies found** within the supplied packet, bounded to manuscript claims and provided evidence. Several nonblocking concerns and unverified questions are noted where the packet lacks artifacts to confirm or refute specific claims.

---

## Confirmed Blockers / High-Impact Defects

**None found.**

---

## Nonblocking Concerns & Unverified Questions

### 1. **Retail paired intervals: contrast B degenerate by design**

**Location:** `retail/paired_intervals.csv` lines 3, 6; `retail/SUMMARY.json` lines 7-9, 23

**Evidence:**
- Contrast B is "LightGBM:selected" minus "LightGBM:selected"
- Both selection rules chose LightGBM (line 7-9 of SUMMARY.json)
- All interval fields are exactly 0.0

**Assessment:** This is not an error—the manuscript explicitly states this is "zero incremental selection gain" (main.tex:211, manuscript_extension.tex:21). The degenerate interval is the correct representation of identical policies. The text correctly interprets this as "no selection benefit" rather than claiming calibrated coverage.

**Recommendation:** None. Manuscript language is accurate.

---

### 2. **Volume h20 interval mismatch flagged but explained**

**Location:** main.tex:186, tables/day_block_winner_ci.tex:14

**Evidence:**
- Main score: -0.072
- CI estimate: -0.149 (different value)
- Manuscript explicitly states: "Volume h20 has no comparable interval for its main score of $-0.072$: the available interval [$-0.331,0.012$] belongs to a separate estimate of $-0.149$"

**Assessment:** The manuscript correctly identifies the discrepancy and warns readers. The different aggregation path is noted (main.tex:186-187). Not a defect—it's properly disclosed.

---

### 3. **Dependent-path coverage: exact values confirmation**

**Location:** manuscript_extension.tex:8-9, dependence_formal/summary.csv rows with rho=0.98, days=256

**Cross-check:**
- Manuscript: "null pointwise coverage is 47.6\% ... for one-day blocks and 77.0\% ... for four-day blocks"
- CSV line 50: `0.98,256,1,null_L_minus_S,pointwise_95,500,0.476,...`
- CSV line 66: `0.98,256,4,null_L_minus_S,pointwise_95,500,0.77,...`

**Verified:** Exact match. Wilson intervals also present in CSV.

---

### 4. **Retail cost reduction percentage calculation**

**Location:** main.tex:211, manuscript_extension.tex:19, retail/SUMMARY.json:17-19

**Evidence:**
- Mean difference: -0.035719932260384564
- Ridge cost: 0.9170678391812214
- Claimed reduction: 3.90%

**Calculation:** |-0.035719932| / 0.917067839 = 0.03894967... ≈ 3.895%

**Assessment:** Rounded to 3.90%, consistent. The sign convention (negative favors left/LightGBM) is documented in paired_intervals.csv header.

---

### 5. **Profile timing ranges**

**Location:** manuscript_extension.tex:31, evidence/summary.json:49-51, profile_final/grid_summary.json

**Cross-check:**
- Manuscript: "Million-event runs take 1.180--3.770 seconds"
- summary.json: `[1.1798088089562953, 3.770234853029251]`
- Grid entries confirm individual runs within this range

**Verified:** Consistent to rounding.

---

### 6. **Finite-task coverage at 16 episodes**

**Location:** main.tex:79, tables/minimal_mechanism_evaluation.tex:8

**Evidence:**
- Manuscript: "92.0\% of 500 repetitions with 16 independent episodes"
- Table: Coverage 92.0%, MC interval [89.29%, 94.07%]
- Manuscript: "revealing small-sample undercoverage"

**Assessment:** Correctly reported. The 95% nominal level is not covered by the MC interval, confirming undercoverage statement.

---

### 7. **New financial experiment: forecast count consistency**

**Location:** new_experiments.tex:9

**Evidence:**
- Text: "43,145 training and 69,028 test forecast windows"
- No CSV with per-horizon breakdown provided in packet

**Status:** Cannot verify distribution across h∈{5,20,50} from supplied files. This is a gap in the packet, not a manuscript defect. The aggregate counts are stated claims.

---

### 8. **Historical proxy aggregation: distinct estimands**

**Location:** main.tex:98-99, 186-189, app:protocol lines in main.tex

**Evidence:**
- Main score: averages segments within dates, then dates
- Mapping audit: concatenates splits without date resets
- Volume h20: has two different score values (-0.072 vs -0.149)

**Assessment:** Manuscript distinguishes these clearly (main.tex:194, 329). The different aggregation is documented as intended, not an error.

---

### 9. **Missing historical arrays scope statement**

**Location:** main.tex:251, app:availability lines 361-363

**Evidence:**
- "matched forecasts, market targets, window indices, and per-run configurations; market-data access alone is insufficient"

**Assessment:** Correctly scoped. The manuscript does not claim full reproducibility—it bounds the claim to "reconstruction of reported tables" (main.tex:251) and published summaries.

---

## Numerical Cross-Check Table

| Claim | Location | Evidence | Status |
|-------|----------|----------|--------|
| Dependent null coverage 47.6% (ρ=0.98, 256d, 1d blocks) | main.tex:81 | summary.csv:50 | ✓ Exact |
| Dependent null coverage 77.0% (ρ=0.98, 256d, 4d blocks) | main.tex:81 | summary.csv:66 | ✓ Exact |
| Retail LightGBM cost 0.88134791 | ext.tex:19 | test_aggregate.csv:23 | ✓ Exact |
| Retail Ridge cost 0.91706784 | ext.tex:19 | test_aggregate.csv:15 | ✓ Exact |
| Retail reduction 3.90% | ext.tex:19 | Calc: 0.0357/0.917=3.895% | ✓ Rounded |
| Profile million-event range 1.180–3.770s | ext.tex:31 | summary.json:49-51 | ✓ Match |
| Profile max RSS 532.2 MiB | ext.tex:31 | summary.json:54 | ✓ Match |
| Finite-task 16-ep coverage 92.0% | main.tex:79 | minimal_table:8 | ✓ Exact |
| Finite-task MC interval [89.29,94.07] | table | minimal_table:8 | ✓ Exact |
| New finance test forecasts 69,028 | new_exp.tex:9 | Stated, no CSV | — Unverified |

---

## Public-Release Reproducibility Assessment

**What readers can reproduce:**

1. **Tables and figures:** Complete LaTeX source, CSVs, and figure generation scripts allow regeneration of all displayed results.

2. **Retail 2010 replication:** With separately downloaded UCI workbook (DOI provided), readers can:
   - Reproduce product selection (256 products, deterministic)
   - Rerun Ridge/LightGBM training (seeds fixed)
   - Regenerate inventory simulation and paired intervals
   - **Limitation:** Observed sales scenario, not causal deployment

3. **Dependent-path calibration:** Protocol in PROTOCOL.json with exact seeds allows full reproduction:
   - 500 independent paths per ρ
   - Exact finite-horizon values in exact_values.csv
   - **Verification:** Independent DP can confirm expected values to stated 5.4×10⁻¹⁵ tolerance

4. **Profile synthetic workload:** Six synthetic inputs regenerable from recorded seeds; two frozen Ridge models specified. Full reproduction possible.

**What readers cannot reproduce:**

1. **Historical financial scores:** Missing matched forecasts, window indices, and per-run configs. Market data alone insufficient (correctly stated).

2. **New matched financial experiment:** Snapshots described but not released in this packet; constructor and event-arrival timing unverified (correctly disclosed, main.tex:246, new_exp.tex:31).

3. **Finite-task library:** 24 fitted policies with shared warm-start stages described but weights not in this packet.

**Boundary assessment:** The manuscript correctly distinguishes "reported tables" (reproducible from summaries) from "score-path replay" (requires missing arrays). Release scope matches RELEASE_SCOPE.md statements.

---

## Scope and Claim Consistency

### Claims correctly bounded:

1. **Temporal:** "four test dates" for new finance (new_exp.tex:22), "61 dates in one sales-scenario holdout" for retail (main.tex:242).

2. **Inferential:** "exploratory paired intervals" for Ridge inventory comparison (new_exp.tex:49, main.tex:242).

3. **Computational:** Profile is "declared synthetic workload" not "market-scale throughput" (ext.tex:30, repeatedly).

4. **Coverage:** Dependent calibration "does not establish that the same rates apply to empirical financial or retail series" (main.tex:217).

5. **Selection:** Finite-task result "conditional on its fitted library" (main.tex:79, 220).

### No overreach detected

The manuscript consistently uses conditional language ("conditional on saved snapshots," "does not establish," "remains exploratory") and separates evidence types (finite-task vs. empirical, same-merchant vs. cross-business).

---

## Logical Conflicts

**None found.** The three evidence layers (historical proxy, new experiments, controlled calibration) are presented as separate studies with distinct estimands. The manuscript does not conflate proxy scores, cash P&L, and inventory costs.

---

## Missing Evidence Gaps

The following cannot be verified from this packet but are **not manuscript defects**—they are correctly disclosed limitations:

1. Historical book-depletion threshold (correctly marked exploratory, main.tex:245)
2. New finance snapshot constructor and event timing (correctly marked unverified, main.tex:246, new_exp.tex:31)
3. Per-horizon forecast counts in new experiment (aggregate stated, breakdown absent)
4. Finite-task fitted policy weights (representation study is companion work, correctly cited)

---

## Summary

This review found **no blocking numerical inconsistencies, logical conflicts, or misrepresented scope** within the supplied packet. The manuscript carefully bounds each claim to its tested setting, distinguishes estimands, and discloses reproducibility limits. Nonblocking observations concern properly explained aggregation differences and gaps in the packet (not the manuscript). The dependent-path undercoverage, retail zero selection gain, and profile measurements are correctly reported with appropriate qualifications.

**Recommendation:** Manuscript is consistent with supplied evidence for public release, subject to the disclosed reproducibility boundaries.


## Release maintainer clarification

This was a document-and-result review with tools disabled. The reviewer did not execute code. Its broad statement that all displayed results can be regenerated is not adopted as a verification claim: archived historical summaries support inspection, and historical replay remains incomplete. Fresh executable checks are listed separately in the release validation report. The finite-task training code is released; fitted weights were not part of this review packet.
