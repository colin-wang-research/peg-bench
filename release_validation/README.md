# Public research release validation — 2026-12-04

This is a bounded research-code and working-preprint release. The new research
code is executable under the pinned CPU environment. The historical archive
retains known missing modules and data; the entire repository is not claimed to
be a complete end-to-end reconstruction of the financial studies.

## Fresh executable checks

| Check | Result | Record |
| --- | --- | --- |
| Stateful replay and inference | 29 passed | `research_tests.log` |
| Empirical accounting | 8 passed | `research_tests.log` |
| Finite-task evaluation | 11 passed | `research_tests.log` |
| Finite-task mechanism | 6 passed | `research_tests.log` |
| November extensions | 20 passed | `research_tests.log` |
| Experiment environment dependencies | `pip check` passed | `research_tests.log` |
| Existing website checks | 22 passed | `site_tests.log` |
| Legacy root code tests | 16 passed, 2 import errors | `historical_tests_final.log` |
| Frozen extension snapshot | 310 file hashes and sizes verified | `evidence_integrity.json` |
| Copied research sources/protocols/summaries | 65 file hashes verified | `source_integrity.json` |
| LaTeX source archive | Extracted and independently compiled; PDF text matches | `source_package.json` |

The legacy errors are missing `peg_bench.data.window_index` and
`peg_bench.data.panel_builder`. Searches of local sources, 11 archives, and all
43 reachable public commits found no implementation. Four other modules from
that package are imported by archived commands. The exact affected files are
listed in `legacy_import_diagnosis.json`. We preserved these failures and did
not replace missing historical implementations. The Python 3.10 compatibility
failure in the dataset code was fixed with the equivalent `timezone.utc` API;
its existing test now passes.

Install the research requirements and run `make test-research` for the supported
74-test suite. `make test` retains the historical suite and its known failures.
`make check-evidence` checks the frozen snapshot without loading model pickles.

## Paper and scientific review

The updated PDF has 23 pages. Final LaTeX output has no undefined references or
citations and no overfull boxes. Four underfull text-box warnings remain.
All extracted word bounds stay inside the page; fonts are embedded. The full
contact sheet and the new statistical figure pages were visually inspected.
The figures are legible, with one float-only profiling page. This is a working
preprint layout; a target venue still requires its own page-budget, template
and anonymization review. See `pdf_qa.json` and `pdffonts.txt`.

Independent review used the CLI `opus` alias with maximum effort and returned
model identifier **`claude-opus-5-5`**. The reviewer found no confirmed numerical,
logical or scientific-scope blockers in the supplied manuscript/result packet.
It did not run code, inspect all missing financial inputs, or certify venue
acceptance. Its full text and a clarification of the executable evidence
boundary are in `opus_review.md`.

Corrections in this update restrict retail zero selection gain to the frozen
2010 assessment, distinguish 14 profiling configurations from 42 runs, record
completed experiments in past tense, define retail A/C contrasts, and remove
stale current-machine resource claims. Original numerical results were retained.

Historical November audits are stored separately under
`evidence/completed_20261103/qa/`. Their previous independent checks cover
36,000 dependence interval rows, 93,696 retail product-day updates and the final
42 profiling runs. They are historical evidence, not newly executed experiments.

## Remaining scientific limits

- Financial results cover four test dates conditional on saved snapshots;
  raw-event timing and historical replay inputs are not fully verified.
- The 2011 retail comparison is exploratory. The 2010 assessment concerns the
  same merchant, fixed products and fitted policies; it establishes neither
  causal business savings nor cross-merchant validity.
- The controlled dependence study finds undercoverage; it does not validate
  interval coverage for real financial or retail series.
- Profiling uses two small eight-feature Ridge predictors, with uncontrolled
  cache and host load. It does not establish market throughput or general
  parallel speedup.

The publication set is scanned for common credential formats, raw-data and
cache paths before commit. No credentials were used from the conversation or
added to the repository. No new empirical run was performed to alter findings.
