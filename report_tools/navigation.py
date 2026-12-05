"""
navigation.py - front-matter navigation for the reports built with docx_writer.DocxBuilder.

    add_table_captions(b, captions)  "Table N: ..." caption (SEQ Table field) above every table that lacks one
    add_navigation(b)                Table of Contents, Table of Figures and Table of Tables, inserted after
                                     the cover page and before the Heading 1 title

Both are idempotent: an existing navigation block is replaced, captioned tables are skipped. The fields are
written empty and marked dirty; docx_writer.docx_to_pdf lets Word fill them in (entries and page numbers),
saves the .docx and exports the PDF.
"""
from __future__ import annotations

from lxml import etree

from docx_writer import W, _sub, _w

NAV_TAG = "report-navigation"
TOC_LEVELS = "2-3"            # Heading 1 is the document title, so the contents start at Heading 2


def _style(p):
    st = p.find(f"{W}pPr/{W}pStyle")
    return st.get(W + "val") if st is not None else ""


def is_table_caption(el):
    return (el is not None and el.tag == W + "p" and _style(el) == "Caption"
            and any("SEQ Table" in (t.text or "") for t in el.iter(W + "instrText")))


def add_table_captions(b, captions):
    """Insert a caption above each body-level table that has none, in document order.
    `captions` must give exactly one text per uncaptioned table."""
    tables = b.body.findall(W + "tbl")
    missing = [t for t in tables if not is_table_caption(t.getprevious())]
    if len(missing) != len(captions):
        raise ValueError(f"{len(missing)} uncaptioned tables but {len(captions)} captions given")
    for t, text in zip(missing, captions):
        t.addprevious(b.caption(tables.index(t) + 1, text, label="Table"))


def _ensure_toc_heading_style(b):
    """A 'TOC Heading' style that looks like Heading 2 but is body-level, so it is not listed in the contents."""
    styles = etree.fromstring(b.parts["word/styles.xml"])
    if styles.find(f"{W}style[@{W}styleId='TOCHeading']") is not None:
        return
    st = _sub(styles, "style", type="paragraph", styleId="TOCHeading")
    _sub(st, "name", val="TOC Heading")
    _sub(st, "basedOn", val="Heading2")
    _sub(st, "next", val="Normal")
    _sub(st, "uiPriority", val=39)
    _sub(st, "unhideWhenUsed")
    _sub(st, "qFormat")
    ppr = _sub(st, "pPr")
    _sub(ppr, "outlineLvl", val=9)
    b.parts["word/styles.xml"] = etree.tostring(styles, xml_declaration=True, encoding="UTF-8", standalone=True)


def _title(text):
    p = _w("p")
    ppr = _sub(p, "pPr")
    _sub(ppr, "pStyle", val="TOCHeading")
    _sub(ppr, "keepNext")
    r = _sub(p, "r")
    _sub(r, "t").text = text
    return p


def _field(instr, placeholder):
    p = _w("p")
    r = _sub(p, "r")
    _sub(r, "fldChar", fldCharType="begin", dirty="true")
    r = _sub(p, "r")
    it = _sub(r, "instrText")
    it.text = f" {instr} "
    it.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    r = _sub(p, "r")
    _sub(r, "fldChar", fldCharType="separate")
    r = _sub(p, "r")
    _sub(r, "t").text = placeholder
    r = _sub(p, "r")
    _sub(r, "fldChar", fldCharType="end")
    return p


def _page_break():
    p = _w("p")
    _sub(_sub(p, "r"), "br", type="page")
    return p


def add_navigation(b):
    body = b.body
    for old in body.findall(W + "sdt"):
        tag = old.find(f"{W}sdtPr/{W}tag")
        if tag is not None and tag.get(W + "val") == NAV_TAG:
            body.remove(old)
    _ensure_toc_heading_style(b)
    # Directly after the cover page (which ends in a page break), before the Heading 1 title.
    anchor = next(el for el in body if el.tag == W + "p" and _style(el) == "Heading1")

    sdt = _w("sdt")
    pr = _sub(sdt, "sdtPr")
    _sub(pr, "alias", val="Contents, figures and tables")
    _sub(pr, "tag", val=NAV_TAG)
    content = _sub(sdt, "sdtContent")
    upd = "Update fields (F9) to build this list."
    for el in [
        _title("Table of Contents"),
        _field(f'TOC \\o "{TOC_LEVELS}" \\h \\z \\u', upd),
        _title("Table of Figures"),
        _field('TOC \\h \\z \\c "Figure"', upd),
        _title("Table of Tables"),
        _field('TOC \\h \\z \\c "Table"', upd),
        _page_break(),
    ]:
        content.append(el)
    anchor.addprevious(sdt)


__all__ = ["add_table_captions", "add_navigation", "is_table_caption"]
