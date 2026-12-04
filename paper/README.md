# PEG-Bench working preprint

This paper integrates the completed November 2026 dependent-path calibration,
2010 same-merchant retail assessment, and full-pipeline profiling with the
earlier experiments. The 2011 exploratory retail window and 2010 frozen
assessment remain separate results. New figures are grouped before the
historical proxy section.

Build using a standard TeX Live installation with `latexmk`:

```bash
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

Or run `pdflatex main.tex`, `bibtex main`, and `pdflatex main.tex` twice.
All referenced figure/table files and the bibliography are included.
`main.pdf` is the current signed working preprint, not a venue-specific
submission package. A conference submission still requires its own template,
page limit and anonymization checks.

`anc/` retains historical supplementary results and their documented audit
scope. The new code and frozen evidence are in `../research/kdd2027/` and
`../evidence/completed_20261103/`. See `../release_validation/README.md` for
the new build, test and review record.
