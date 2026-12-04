# Independent retail / profiling review

No P0/P1 scientific or implementation issue found in the reviewed source/protocol/test snapshots. See `retail_profile_independent_code_review.json` for checks and source hashes.

Retail split labels, available histories, one-day integer inventory accounting, freeze-before-test aggregation, three cost contrasts and paired date-block bootstrap match the frozen study. Contrast B is a cost difference; its negative is selection utility gain. Earlier-year same-merchant results remain scenario evidence.

Profiling executes actual frozen linear predictors and includes their computation in timed worker inference and the full Popen-to-exit interval. CPU includes reaped worker descendants; RSS sums the recursively observed process tree every 20ms. Shared-memory double counting, missed short peaks and exit I/O are explicitly limited.

The preparation source hashes match current source. A later change must use a new recorded run; cached metrics are not protected against arbitrary later source/model edits. No changes were made by this reviewer.
