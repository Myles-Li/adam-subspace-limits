# Rebuild the independent preprint

[When can a change of basis protect old outputs under Adam?](paper.pdf) is typeset from [paper.tex](paper.tex) with the preprint option of the [official JMLR style](https://github.com/JmlrOrg/jmlr-style-file/blob/f413f638b407af76074813f8f88a82a7a5a81e9d/jmlr2e.sty). Use of this layout implies no submission, acceptance or endorsement.

## Inputs

Use Python 3.11 or newer and install Tectonic 0.17.0 on PATH. In a clean copy of the release, run

~~~sh
python -m pip install -r requirements.txt
python -B get_style.py
python -B build.py
python -B check_pdf.py
~~~

The style is not bundled. The second command retrieves [jmlr2e.sty](https://raw.githubusercontent.com/JmlrOrg/jmlr-style-file/f413f638b407af76074813f8f88a82a7a5a81e9d/jmlr2e.sty) at revision `f413f638b407af76074813f8f88a82a7a5a81e9d` and verifies SHA-256 `a430a875d561235951800e4e21d2631e18ddf0b369646ec276f43ea5080f27c3`. Alternatively, save those exact bytes beside paper.tex using LF endings. No file is replaced by the fetcher. The style retains its upstream notices. [STYLE-LICENSE](STYLE-LICENSE) covers the local template helpers and starter. Other rights and data sources are listed in the [README](README.md#credit-and-reuse).

## Offline rebuild and checks

Tectonic may download missing TeX resources the first time. After the cache is populated and the official style is in place, these commands keep the distributed PDF intact.

~~~sh
python -B build.py paper.tex --cached --output rebuilt.pdf
python -B check_pdf.py rebuilt.pdf
~~~

The release build used Tectonic 0.17.0+20260731 with SOURCE_DATE_EPOCH set to 1797984000 for a fixed PDF timestamp. The helper uses that value by default. The manifest identifies the distributed files. Other engine or resource versions may produce different bytes. Keep assertions enabled. Inspect any warnings and the rendered pages. The unmodified style can report underfull boxes where proofs end or a table moves to the next page. The PDF checker covers layout, fonts, page numbering and author metadata. It cannot certify mathematics.

To reproduce the numerical checks, install NumPy as described in the [README](README.md#start-with-an-offline-check) and run `python -B verify.py` and `python -B tables.py` in an unmodified copy. The second command reads the four LaTeX tables, compares every data row against the archived v1.1.0 Typst source and reconstructs the entries from measurements. Neither TeX nor Typst is needed for the table check.
