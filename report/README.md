# Final report

`main.tex` (LaTeX), `refs.bib` (references), `figures/` (vector PDFs, plus PNGs for previews).

## Edit on Overleaf

1. Zip this folder (`main.tex`, `refs.bib`, `figures/`), or download it from GitHub.
2. Overleaf: **New Project → Upload Project**, choose the zip.
3. Compiler: pdfLaTeX (the default). Bibliography: BibTeX (the default).

Placeholders to fill in: the team member names (title page) and the "Tools and AI assistance" appendix.

## Build locally

```bash
cd report
latexmk -pdf main.tex
```

## Regenerate the figures

The figures are drawn from the aggregate results tables (no market data) by:

```bash
python scripts/make_report_figures.py          # reads results/, writes report/figures/
```

It needs the results folders `results/e4`, `e5`, `e6`, `e7a`, `e7b`, `e7c`, `e10`, `e11`, `e12` (from Box
`fin556/results/`).
