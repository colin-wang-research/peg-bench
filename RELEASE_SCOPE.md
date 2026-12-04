# Release Scope

## December 2026 extension

`research/kdd2027/` adds the stateful reference evaluator, matched-task source, finite-task code, and completed November extension code. `evidence/completed_20261103/` includes frozen numerical artifacts, protocols and audits, with source attribution for UCI retail derivatives. `paper/` contains the updated working preprint and LaTeX sources. This public research release is not a claim of venue acceptance or unrestricted historical end-to-end reproducibility.

The official UCI workbook is obtained separately. Six synthetic profiling inputs are regenerated from recorded seeds. Commercial market feeds, private source tensors, credentials and unrelated project files are not included. Historical absolute paths in frozen provenance are records of the original execution, not portable command requirements.

## Public release shape
This package is the recommended public release shape for PEG-Bench under licensed third-party market-data constraints.

The GitHub Pages research site is a presentation layer over this same public-safe package. It does not add raw market data or change the reproducibility boundary.

Released:
- benchmark protocol-facing code and configs
- normalized evidence used by the paper
- manifest and source metadata
- reproduction scripts for tables and figures
- supplemental artifact tables and audits

Not released:
- raw vendor market data
- full processed benchmark tensors reconstructed from licensed raw data
- any claim that this package alone can rebuild the raw L2 archive

## Release statement
PEG-Bench is a benchmark protocol and executable evaluation artifact over licensed third-party market data. We release the evaluator, splits, schemas, execution contract, normalized evidence, result reproduction scripts, and inspection/sample artifacts. Full raw-data reconstruction requires authorized access to the underlying market-data provider.

## Practical implication
Readers can inspect reported values and audit the benchmark contract from released summaries. The new research commands regenerate the supported synthetic and retail experiments with the documented inputs. The historical archive does not support complete score-path replay or regeneration of every historical table, and it cannot reconstruct the underlying raw market data or full processed training tensors on its own.
