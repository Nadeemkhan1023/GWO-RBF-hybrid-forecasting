"""Build the revised manuscript (Revision 1) from manuscript/manuscript_rev1.md.

Outputs (Rev1/):
  Manuscript_Rev1_clean.docx        clean revised manuscript (no highlighting) - upload as the manuscript file
  Manuscript_Rev1_highlighted.docx  marked-up copy: Reviewer 1 = blue text, Reviewer 3 = green text,
                                    Editor = orange highlight (shading); editor+reviewer = coloured text on orange
Change markers in the source: ⟦R1|...⟧ ⟦R3|...⟧ ⟦ED|...⟧ ⟦EDR1|...⟧ ⟦EDR3|...⟧
Usage: python build_rev1.py
"""
import json, re, sys
from pathlib import Path
import pypandoc
from docx import Document
from docx.shared import Pt, RGBColor
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

import build_docx as B

ROOT = Path(__file__).resolve().parents[1]
MS, FIG, OUTD = ROOT / "manuscript", ROOT / "figures", ROOT / "Rev1"
SRC = MS / "manuscript_rev1.md"
FIGS = B.FIGS
STYLES = {  # name: (font colour, shading fill)
    "R1": ("0070C0", None),
    "R3": ("00A040", None),
    "ED": (None, "FFC680"),
    "EDR1": ("0050A0", "FFC680"),
    "EDR3": ("007A30", "FFC680"),
}
MARK = re.compile(r"⟦(R1|R3|ED|EDR1|EDR3)\|(.*?)⟧", re.S)


def figure_path(n):
    for p in (FIG / "rev1" / f"{FIGS[n]}.png", FIG / f"{FIGS[n]}.png"):
        if p.exists():
            return p
    raise FileNotFoundError(FIGS[n])


def prepare(marked: bool):
    md = SRC.read_text(encoding="utf-8")
    md = re.sub(r"<!--.*?-->", "", md, flags=re.S)
    left = sorted(set(re.findall(r"\{\{([A-Z0-9_]+)\}\}", md)))
    if left:
        print("WARNING: unresolved placeholders:", left)
    if marked:
        md = MARK.sub(lambda m: f'<span custom-style="{m.group(1)}">{m.group(2)}</span>', md)
    else:
        md = MARK.sub(lambda m: m.group(2), md)
    assert "⟦" not in md and "⟧" not in md, "unbalanced change marker"
    refs = json.loads((MS / "references.json").read_text(encoding="utf-8"))
    md, order = B.number_citations(md, refs)
    reflist = "\n".join(f"{n}. {refs[k]['ref']}" for k, n in sorted(order.items(), key=lambda x: x[1]))
    md = re.sub(r"## References\n\[[^\n]*\]", "## References\n\n" + reflist.replace("\\", "\\\\"), md)
    md = re.sub(r"\s*\\tag\{(\d+)\}", r"\\qquad\\qquad (\1)", md)
    md = re.sub(r"\[\[FIGURE (\d)\]\]", lambda m: f"![]({figure_path(int(m.group(1))).as_posix()}){{width=6.3in}}", md)
    if marked:
        legend = ("**Marked-up copy of the revised manuscript.** Changes made in response to Reviewer 1 are shown in "
                  "[blue text]{custom-style=\"R1\"}, changes in response to Reviewer 3 in [green text]{custom-style=\"R3\"}, "
                  "and changes in response to the Editor are [highlighted in orange]{custom-style=\"ED\"}; text that responds to the "
                  "Editor and a reviewer is shown as [coloured text on orange]{custom-style=\"EDR1\"}. A point raised by several "
                  "reviewers is coloured by the first reviewer who raised it; the response letter lists every comment each change "
                  "addresses. (No report was received from a Reviewer 2.) Deleted text is not shown.\n\n")
        md = re.sub(r"(# Grey wolf[^\n]*\n)", lambda m: m.group(1) + "\n" + legend, md, count=1)
    return md, len(order)


def style_runs(path, marked):
    d = Document(str(path))
    for name, (col, fill) in STYLES.items():
        if name not in [s.name for s in d.styles]:
            continue
        st = d.styles[name]
        if marked:
            if col:
                st.font.color.rgb = RGBColor.from_string(col)
            if fill:
                rpr = st.element.get_or_add_rPr()
                shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), fill)
                rpr.append(shd)
    d.save(str(path))


def word_counts(md):
    body = md.split("## Introduction")[1].split("## Methods")[0]
    body = "\n".join(l for l in body.splitlines() if not l.startswith(("|", "**Figure", "**Table", "![")))
    body = re.sub(r"\{custom-style=\"[A-Z0-9]+\"\}", "", body)
    words = len(re.sub(r"[#*\[\]$\\{}^_]", " ", body).split())
    abstract = md.split("## Abstract")[1].split("**Keywords")[0]
    abstract = re.sub(r"\{custom-style=\"[A-Z0-9]+\"\}", "", abstract)
    return words, len(re.sub(r"[\[\]]", " ", abstract).split())


def build(marked):
    md, nref = prepare(marked)
    out = OUTD / ("Manuscript_Rev1_highlighted.docx" if marked else "Manuscript_Rev1_clean.docx")
    (MS / ("_build_rev1_marked.md" if marked else "_build_rev1_clean.md")).write_text(md, encoding="utf-8")
    B.make_reference_docx()
    pypandoc.convert_text(md, "docx", format="markdown+tex_math_dollars+superscript", outputfile=str(out),
                          extra_args=[f"--reference-doc={B.REFDOC}", f"--resource-path={ROOT}"])
    B.format_tables(out)
    style_runs(out, marked)
    w, a = word_counts(md)
    print(f"saved {out.name}: {nref} references, main text ~{w} words, abstract {a} words")


if __name__ == "__main__":
    OUTD.mkdir(exist_ok=True)
    for marked in (False, True):
        build(marked)
