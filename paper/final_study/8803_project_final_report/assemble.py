"""Build the submission, distribution archive, editable source bundle and site assets."""

import argparse
import shutil
import tarfile
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import fitz

D = Path(__file__).resolve().parent


def main(proposal, milestone):
    dest = fitz.open()
    toc = []
    for title, path in [
        ("Final report", D / "main.pdf"),
        ("Phase 1: Proposal", proposal),
        ("Phase 2: Milestone", milestone),
    ]:
        with fitz.open(path) as source:
            toc.append([1, title, len(dest) + 1])
            dest.insert_pdf(source)
    dest.set_toc(toc)
    dest.save(D / "canvas_combined.pdf", garbage=4, deflate=True)
    dest.close()
    doc = D / "software/DOC"
    doc.mkdir(exist_ok=True)
    for filename, source in [
        ("report.pdf", "main.pdf"),
        ("slides.pdf", "presentation.pdf"),
    ]:
        shutil.copyfile(D / source, doc / filename)
    with tarfile.open(D / "software.tar.gz", "w:gz") as tar:
        for p in sorted((D / "software").rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                tar.add(p, arcname=p.relative_to(D / "software"), recursive=False)
    with ZipFile(D / "latex_source.zip", "w", ZIP_DEFLATED) as z:
        for p in [
            D / "main.tex",
            D / "references.bib",
            D / "tycho_rows.tex",
            *sorted((D / "figures").glob("*.pdf")),
        ]:
            z.write(p, p.relative_to(D))
    web = D / "website/dist"
    for destname, source in [
        ("report.pdf", "main.pdf"),
        ("slides.pdf", "presentation.pdf"),
        ("slides.pptx", "presentation.pptx"),
        ("software.tar.gz", "software.tar.gz"),
    ]:
        shutil.copyfile(D / source, web / destname)
    with fitz.open(D / "figures/example.pdf") as pic:
        pic[0].get_pixmap(matrix=fitz.Matrix(2, 2)).save(web / "example.png")

    with ZipFile(D / "website_static.zip", "w", ZIP_DEFLATED) as z:
        for asset in sorted(web.iterdir()):
            if asset.is_file():
                z.write(asset, asset.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--proposal", required=True, type=Path)
    p.add_argument("--milestone", required=True, type=Path)
    a = p.parse_args()
    main(a.proposal, a.milestone)
