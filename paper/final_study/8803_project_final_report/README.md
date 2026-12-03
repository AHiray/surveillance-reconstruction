# 8803 EPI final submission

- **main.pdf** is the five-page final write-up in the milestone's ACM sigconf format.
- **canvas_combined.pdf** contains the write-up, the supplied four-page proposal and the five-page milestone compiled from the supplied source, with PDF bookmarks. Grading marks were not identifiable in these copies. Before submitting, substitute the instructor-returned PDFs if they differ.
- **presentation.pptx** is the editable ten-slide deck. **presentation.pdf** is its companion for display and **speaker_notes.txt** gives per-slide timing, a ten-minute stopping point, and two minutes for questions. The same notes are embedded in the PowerPoint.
- **software.tar.gz** contains README.txt, DOC and SRC. Extract it to run the documented offline demo and reproduce the main result table.
- **website/dist/** contains the standalone course site with its downloads. **website_static.zip** can be unpacked onto another static host. The hosted site is separate from Canvas.
- **latex_source.zip** can be uploaded to Overleaf with main.tex as the main document.

## Build

From this directory run `latexmk -pdf main.tex` with TeX Live and acmart installed. The table and three figures are included. To rebuild the deck install python-pptx and PyMuPDF and run `python build_slides.py`.

To assemble the archives, website downloads and combined PDF after editing the materials, run:

```bash
python assemble.py --proposal /path/to/graded-proposal.pdf --milestone /path/to/graded-milestone.pdf
```

The original inputs remain outside this folder. A Canvas upload must be made through an authorized course account.
