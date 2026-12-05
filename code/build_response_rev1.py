"""Point-by-point response (Revision 1): manuscript/response_rev1.md -> Rev1/Response_to_Reviewers_Rev1.docx (+ .pdf via Word).
Reviewer comments (quoted, italic) are shaded grey; responses in normal text.
Usage: python build_response_rev1.py [--pdf]
"""
import re, sys
from pathlib import Path
import pypandoc
from docx import Document
from docx.shared import Pt, RGBColor, Cm
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "manuscript" / "response_rev1.md"
OUT = ROOT / "Rev1" / "Response_to_Reviewers_Rev1.docx"


def shade(par, fill="EDEDED"):
    ppr = par._p.get_or_add_pPr()
    shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), fill)
    ppr.append(shd)


def main():
    md = SRC.read_text(encoding="utf-8")
    left = sorted(set(re.findall(r"\{\{([A-Z0-9_]+)\}\}", md)))
    if left: print("NOTE: placeholders left:", left)
    lines, out = md.split("\n"), []
    for ln in lines:
        is_item = bool(re.match(r"^\s*(- |\d+\. )", ln))
        if is_item and out and out[-1].strip() and not re.match(r"^\s*(- |\d+\. )", out[-1]):
            out.append("")
        out.append(ln)
    md = "\n".join(out)
    pypandoc.convert_text(md, "docx", format="markdown", outputfile=str(OUT), extra_args=["--standalone"])
    d = Document(str(OUT))
    for s in d.sections:
        s.left_margin = s.right_margin = Cm(2.2); s.top_margin = s.bottom_margin = Cm(2.0)
    for st in ("Normal", "Body Text", "First Paragraph", "Compact"):
        if st in [x.name for x in d.styles]:
            d.styles[st].font.name = "Times New Roman"; d.styles[st].font.size = Pt(11)
    for par in d.paragraphs:
        t = par.text.strip()
        if re.match(r"^(E|R1\.|R3\.)\d+", t):  # comment paragraph
            shade(par)
        if t.startswith("{{") or "{{ZENODO_DOI}}" in t:
            for r in par.runs:
                if "{{" in r.text: r.font.color.rgb = RGBColor(0xC0, 0x00, 0x00)
    d.save(str(OUT)); print("saved", OUT)
    if "--pdf" in sys.argv:
        to_pdf(OUT)


def to_pdf(path):
    import win32com.client
    w = win32com.client.DispatchEx("Word.Application"); w.Visible = False
    try:
        doc = w.Documents.Open(str(path)); doc.SaveAs2(str(path.with_suffix(".pdf")), FileFormat=17); doc.Close(False)
        print("saved", path.with_suffix(".pdf"))
    finally:
        w.Quit()


if __name__ == "__main__":
    main()
