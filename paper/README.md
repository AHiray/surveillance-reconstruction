# Overleaf / local compilation

Upload the contents of this folder, or the separate Overleaf ZIP.
Select **main.tex** as the main document and **pdfLaTeX** as the compiler.
Compile twice to resolve cross-references. The ACM `acmart` class is available
on Overleaf and in a standard TeX Live installation. No Python, shell escape,
model, data download, external bibliography service or local font is needed.

Select **supplement.tex** to compile the numerical supplement separately.
The main paper remains within the course's 4–5-page limit; the supplement is
additional supporting material, not part of that page-limited report.

Included PDFs are vector figures. All tables and the bibliography are included
as editable LaTeX. To regenerate figures/tables from the verified summary CSVs,
use `python scripts/reproduce_paper.py` from the code repository, not Overleaf.
