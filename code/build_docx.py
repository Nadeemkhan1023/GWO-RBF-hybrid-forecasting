"""Build the Scientific Reports Word manuscript from manuscript/manuscript_draft.md.

* [@a; @b] citations -> sequential numbers in square brackets (Nature style), "ref. [@a]" -> "ref. 12"
* reference list generated from manuscript/references.json (Crossref metadata, Nature style)
* LaTeX equations -> native Word equations (pandoc); \\tag{n} -> right-hand "(n)"
* reference.docx styling: Times New Roman 12 pt, double spacing, continuous line numbers, page numbers
* figures (if rendered) placed after their legends at the end, as allowed for first submissions
Run:  python build_docx.py
"""
import json, re
from pathlib import Path
import pypandoc
from docx import Document
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_LINE_SPACING
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

ROOT = Path(__file__).resolve().parents[1]
MS, FIG = ROOT / "manuscript", ROOT / "figures"
SRC, OUT, REFDOC = MS / "manuscript_draft.md", MS / "Manuscript_SciRep_draft.docx", MS / "_reference.docx"
FIGS = {1: "Fig1_framework", 2: "Fig2_data", 3: "Fig3_forecast", 4: "Fig4_link", 5: "Fig5_end_to_end", 6: "Fig6_ablation"}


def compress(nums):
    nums = sorted(set(nums)); out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1: j += 1
        out.append(f"{nums[i]}" if j == i else (f"{nums[i]},{nums[j]}" if j == i + 1 else f"{nums[i]}-{nums[j]}")); i = j + 1
    return ",".join(out)


def number_citations(md, refs):
    order = {}
    def num(k):
        if k not in refs: raise KeyError(f"unknown citation key {k}")
        return order.setdefault(k, len(order) + 1)
    # adjacent groups "[@a] [@b]" are merged
    md = re.sub(r"\[(@[^\]]+)\]\s*\[(@[^\]]+)\]", r"[\1; \2]", md)
    # single left-to-right pass so that numbers follow the order of first appearance (Nature style);
    # "ref. [@x]" / "refs. [@x; @y]" become plain numbers, all other groups bracketed numbers
    def sub(m):
        nums = compress([num(k.strip()[1:]) for k in m.group(2).split(";")])
        return f"{m.group(1)} {nums}" if m.group(1) else f"[{nums}]"
    md = re.sub(r"(refs?\.)? ?\[(@[^\]]+)\]", lambda m: (" " if m.group(0).startswith(" ") and not m.group(1) else "") + sub(m), md)
    return md, order


def prepare_markdown():
    md = SRC.read_text(encoding="utf-8")
    md = re.sub(r"<!--.*?-->", "", md, flags=re.S)
    refs = json.loads((MS / "references.json").read_text(encoding="utf-8"))
    md, order = number_citations(md, refs)
    reflist = "\n".join(f"{n}. {refs[k]['ref']}" for k, n in sorted(order.items(), key=lambda x: x[1]))
    md = re.sub(r"## References\n\[[^\n]*\]", "## References\n\n" + reflist.replace("\\", "\\\\"), md)
    # equation tags -> visible numbers at right of the display equation
    md = re.sub(r"\s*\\tag\{(\d+)\}", r"\\qquad\\qquad (\1)", md)
    # title page block after the title
    md = re.sub(r"\[TODO: author list[^\]]*\]",
                "Author One^1^, Author Two^2^ and Author Three^1,\\*^\n\n^1^ [TODO: Department, Institution, City, Country]\n\n"
                "^2^ [TODO: Department, Institution, City, Country]\n\n\\*Corresponding author: [TODO: e-mail]", md)
    # figures in the text: [[FIGURE n]] -> image (the caption paragraph follows in the source)
    def add_fig(m):
        n = int(m.group(1)); p = FIG / f"{FIGS[n]}.png"
        if not p.exists():
            raise FileNotFoundError(p)
        return f"![]({p.as_posix()}){{width=6.3in}}"
    md = re.sub(r"\[\[FIGURE (\d)\]\]", add_fig, md)
    md = md.replace("# Grey wolf", "# Grey wolf", 1)
    return md, len(order)


def make_reference_docx():
    pypandoc.convert_text("x", "docx", format="md", outputfile=str(REFDOC))
    d = Document(str(REFDOC))
    for name in ["Normal", "Body Text", "First Paragraph", "Compact", "Bibliography", "Abstract", "Block Text"]:
        if name in [s.name for s in d.styles]:
            st = d.styles[name]; st.font.name = "Times New Roman"; st.font.size = Pt(12)
            st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman") if st.element.rPr is not None and st.element.rPr.rFonts is not None else None
            pf = st.paragraph_format; pf.line_spacing_rule = WD_LINE_SPACING.DOUBLE; pf.space_after = Pt(0)
    for name, size in [("Title", 16), ("Heading 1", 14), ("Heading 2", 13), ("Heading 3", 12)]:
        if name in [s.name for s in d.styles]:
            st = d.styles[name]; st.font.name = "Arial"; st.font.size = Pt(size); st.font.bold = True
            st.font.color.rgb = RGBColor(0, 0, 0); st.paragraph_format.space_before = Pt(12); st.paragraph_format.space_after = Pt(6)
    sect = d.sections[0]._sectPr
    ln = OxmlElement("w:lnNumType"); ln.set(qn("w:countBy"), "1"); ln.set(qn("w:restart"), "continuous"); ln.set(qn("w:distance"), "360")
    sect.append(ln)
    # page number footer
    footer = d.sections[0].footer.paragraphs[0]; footer.alignment = 1
    r = footer.add_run()
    for tag, txt in [("begin", None), (None, "PAGE"), ("end", None)]:
        if tag:
            e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), tag); r._r.append(e)
        else:
            e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt; r._r.append(e)
    d.save(str(REFDOC))


def format_tables(path):
    """Journal tables: 9 pt, single spacing, full text width, header row bold, no line numbers inside tables."""
    from docx.shared import Pt as _Pt
    from docx.enum.table import WD_TABLE_ALIGNMENT
    d = Document(str(path))
    for t in d.tables:
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = True
        tblPr = t._tbl.tblPr
        w = tblPr.find(qn("w:tblW"))
        if w is None:
            w = OxmlElement("w:tblW"); tblPr.append(w)
        w.set(qn("w:type"), "pct"); w.set(qn("w:w"), "5000")
        for ri, row in enumerate(t.rows):
            for cell in row.cells:
                for p in cell.paragraphs:
                    pf = p.paragraph_format; pf.line_spacing = 1.0; pf.space_after = _Pt(0); pf.space_before = _Pt(0)
                    pPr = p._p.get_or_add_pPr(); sup = OxmlElement("w:suppressLineNumbers"); pPr.append(sup)
                    for r in p.runs:
                        r.font.size = _Pt(9)
                        if ri == 0: r.font.bold = True
    d.save(str(path))


def main():
    md, nref = prepare_markdown()
    (MS / "_build.md").write_text(md, encoding="utf-8")
    make_reference_docx()
    pypandoc.convert_text(md, "docx", format="markdown+tex_math_dollars+superscript", outputfile=str(OUT),
                          extra_args=[f"--reference-doc={REFDOC}", f"--resource-path={ROOT}"])
    format_tables(OUT)
    # word count of main text (Introduction + Results + Discussion)
    body = md.split("## Introduction")[1].split("## Methods")[0]
    # Scientific Reports counts text only: drop tables, figure/table captions and image lines
    body = "\n".join(l for l in body.splitlines() if not l.startswith(("|", "**Figure", "**Table", "![")))
    words = len(re.sub(r"[#*\[\]$\\{}^_]", " ", body).split())
    abstract = md.split("## Abstract")[1].split("**Keywords")[0]
    print(f"saved {OUT.name}: {nref} references, main text ~{words} words, abstract {len(abstract.split())} words")


if __name__ == "__main__":
    main()
