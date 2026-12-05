"""
docx_writer.py - minimal WordprocessingML writer that re-uses the first report's .docx package
(styles, numbering, theme, cover) so new content matches its formatting exactly.

Inline markup accepted by `para`/`bullets`/table cells:
    **bold**     `code` (CodeChar style)     _italic_
"""
from __future__ import annotations

import copy
import re
import zipfile
from pathlib import Path

from lxml import etree

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
W = "{%s}" % W_NS
NSMAP_DRAW = {
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "pic": "http://schemas.openxmlformats.org/drawingml/2006/picture",
    "r": R_NS,
}
TEXT_WIDTH_TWIPS = 10800          # 8.5in page - 2 x 0.5in margins
EMU_PER_INCH = 914400


def _w(tag, **attrs):
    el = etree.Element(W + tag)
    for k, v in attrs.items():
        el.set(W + k, str(v))
    return el


def _sub(parent, tag, **attrs):
    el = _w(tag, **attrs)
    parent.append(el)
    return el


TOKEN = re.compile(r"(\*\*.+?\*\*|`.+?`|~~.+?~~)")     # ~~text~~ = italic


def runs(text: str, base_rpr=None):
    out = []
    for part in TOKEN.split(text):
        if not part:
            continue
        r = _w("r")
        rpr = copy.deepcopy(base_rpr) if base_rpr is not None else None
        if part.startswith("**") and part.endswith("**"):
            rpr = rpr if rpr is not None else _w("rPr")
            _sub(rpr, "b")
            _sub(rpr, "bCs")
            part = part[2:-2]
        elif part.startswith("`") and part.endswith("`"):
            rpr = rpr if rpr is not None else _w("rPr")
            rpr.insert(0, _w("rStyle", val="CodeChar"))
            part = part[1:-1]
        elif part.startswith("~~") and part.endswith("~~") and len(part) > 4:
            rpr = rpr if rpr is not None else _w("rPr")
            _sub(rpr, "i")
            _sub(rpr, "iCs")
            part = part[2:-2]
        if rpr is not None:
            r.append(rpr)
        t = _sub(r, "t")
        t.text = part
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        out.append(r)
    return out


class DocxBuilder:
    def __init__(self, template: Path):
        with zipfile.ZipFile(template) as z:
            self.parts = {n: z.read(n) for n in z.namelist()}
        self.doc = etree.fromstring(self.parts["word/document.xml"])
        self.body = self.doc.find(W + "body")
        self.rels = etree.fromstring(self.parts["word/_rels/document.xml.rels"])
        self.numbering = etree.fromstring(self.parts["word/numbering.xml"])
        self._docpr = 900000
        ids = [int(re.sub(r"\D", "", r.get("Id"))) for r in self.rels]
        self._rid = max(ids) + 1
        media = [n for n in self.parts if n.startswith("word/media/")]
        self._media = max([int(re.sub(r"\D", "", Path(m).stem) or 0) for m in media] + [0]) + 1

    # ------------------------------------------------------------------ elements
    def para(self, text="", style=None, jc="both", size=None, keep_next=False, space_after=None):
        p = _w("p")
        ppr = _sub(p, "pPr")
        if style:
            _sub(ppr, "pStyle", val=style)
        if keep_next:
            _sub(ppr, "keepNext")
        if space_after is not None:
            _sub(ppr, "spacing", after=space_after)
        if jc:
            _sub(ppr, "jc", val=jc)
        base = None
        if size:
            base = _w("rPr")
            _sub(base, "sz", val=size)
            _sub(base, "szCs", val=size)
        for r in runs(text, base):
            p.append(r)
        return p

    def heading(self, text, level):
        return self.para(text, style=f"Heading{level}", keep_next=True)

    def code(self, lines):
        if isinstance(lines, str):
            lines = lines.split("\n")
        p = _w("p")
        ppr = _sub(p, "pPr")
        _sub(ppr, "pStyle", val="Code")
        _sub(ppr, "jc", val="left")
        for i, line in enumerate(lines):
            r = _sub(p, "r")
            if i:
                _sub(r, "br")
            t = _sub(r, "t")
            t.text = line
            t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        return p

    def new_list(self, numbered: bool) -> int:
        """Create a fresh numbering instance (numbered lists restart at 1)."""
        nums = self.numbering.findall(W + "num")
        nid = max(int(n.get(W + "numId")) for n in nums) + 1
        num = _w("num", numId=nid)
        _sub(num, "abstractNumId", val=0 if numbered else 1)
        if numbered:
            lo = _sub(num, "lvlOverride", ilvl=0)
            _sub(lo, "startOverride", val=1)
        self.numbering.append(num)
        return nid

    def bullets(self, items, numbered=False):
        nid = self.new_list(numbered)
        out = []
        for it in items:
            p = _w("p")
            ppr = _sub(p, "pPr")
            _sub(ppr, "pStyle", val="ListParagraph")
            npr = _sub(ppr, "numPr")
            _sub(npr, "ilvl", val=0)
            _sub(npr, "numId", val=nid)
            _sub(ppr, "jc", val="both")
            for r in runs(it):
                p.append(r)
            out.append(p)
        return out

    def table(self, header, rows, widths=None, size=18, align=None, header_fill="F2F2F2"):
        ncol = len(header)
        if widths is None:
            widths = [TEXT_WIDTH_TWIPS // ncol] * ncol
        tot = sum(widths)
        if tot > TEXT_WIDTH_TWIPS:
            widths = [int(w * TEXT_WIDTH_TWIPS / tot) for w in widths]
        align = align or ["left"] * ncol
        tbl = _w("tbl")
        tp = _sub(tbl, "tblPr")
        _sub(tp, "tblStyle", val="TableGrid")
        _sub(tp, "tblW", w=0, type="auto")
        _sub(tp, "jc", val="center")
        _sub(tp, "tblLayout", type="fixed")
        cm = _sub(tp, "tblCellMar")
        _sub(cm, "left", w=70, type="dxa")
        _sub(cm, "right", w=70, type="dxa")
        _sub(tp, "tblLook", val="0420", firstRow=1, lastRow=0, firstColumn=0, lastColumn=0, noHBand=0, noVBand=1)
        grid = _sub(tbl, "tblGrid")
        for wd in widths:
            _sub(grid, "gridCol", w=wd)

        def row(cells, head=False):
            tr = _sub(tbl, "tr")
            trp = _sub(tr, "trPr")
            if head:
                _sub(trp, "tblHeader")
            _sub(trp, "cantSplit")
            _sub(trp, "jc", val="center")
            for c, wd, al in zip(cells, widths, align):
                tc = _sub(tr, "tc")
                tcp = _sub(tc, "tcPr")
                _sub(tcp, "tcW", w=wd, type="dxa")
                if head:
                    _sub(tcp, "shd", val="clear", color="auto", fill=header_fill)
                for k, line in enumerate(str(c).split("\n")):
                    p = _sub(tc, "p")
                    ppr = _sub(p, "pPr")
                    _sub(ppr, "spacing", before=0, after=0)
                    _sub(ppr, "jc", val="left" if head else al)
                    base = _w("rPr")
                    if head:
                        _sub(base, "b")
                        _sub(base, "bCs")
                    _sub(base, "sz", val=size)
                    _sub(base, "szCs", val=size)
                    for r in runs(line, base):
                        p.append(r)
            return tr

        row(header, head=True)
        for r in rows:
            row(r)
        return tbl

    def image(self, path: Path, width_in=7.3):
        from PIL import Image
        with Image.open(path) as im:
            wpx, hpx = im.size
        cx = int(width_in * EMU_PER_INCH)
        cy = int(cx * hpx / wpx)
        max_h = int(8.6 * EMU_PER_INCH)
        if cy > max_h:
            cy = max_h
            cx = int(cy * wpx / hpx)
        name = f"word/media/image{self._media}{Path(path).suffix.lower()}"
        self._media += 1
        self.parts[name] = Path(path).read_bytes()
        rid = f"rId{self._rid}"
        self._rid += 1
        rel = etree.SubElement(self.rels, "{%s}Relationship" % REL_NS)
        rel.set("Id", rid)
        rel.set("Type", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image")
        rel.set("Target", name.replace("word/", ""))
        self._docpr += 1
        xml = f"""<w:p xmlns:w="{W_NS}" xmlns:wp="{NSMAP_DRAW['wp']}" xmlns:a="{NSMAP_DRAW['a']}"
 xmlns:pic="{NSMAP_DRAW['pic']}" xmlns:r="{R_NS}"><w:pPr><w:keepNext/><w:jc w:val="center"/></w:pPr><w:r><w:rPr><w:noProof/></w:rPr><w:drawing>
<wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/><wp:effectExtent l="0" t="0" r="0" b="0"/>
<wp:docPr id="{self._docpr}" name="Picture {self._docpr}"/><wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr>
<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic>
<pic:nvPicPr><pic:cNvPr id="0" name="{Path(path).name}"/><pic:cNvPicPr/></pic:nvPicPr>
<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>
<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>
</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>"""
        return etree.fromstring(xml)

    def caption(self, number: int, text: str, label: str = "Figure"):
        """Caption with a SEQ field; label "Figure" sits below its image, "Table" above its table (keepNext)."""
        p = _w("p")
        ppr = _sub(p, "pPr")
        _sub(ppr, "pStyle", val="Caption")
        if label == "Table":
            _sub(ppr, "keepNext")
            _sub(ppr, "spacing", before=0, after=60)
        _sub(ppr, "jc", val="center")

        def r(t=None, fld=None, instr=None):
            rr = _sub(p, "r")
            if fld:
                _sub(rr, "fldChar", fldCharType=fld)
            if instr:
                it = _sub(rr, "instrText")
                it.text = instr
                it.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
            if t is not None:
                tt = _sub(rr, "t")
                tt.text = t
                tt.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        r(f"{label} ")
        r(fld="begin")
        r(instr=f" SEQ {label} \\* ARABIC ")
        r(fld="separate")
        r(str(number))
        r(fld="end")
        r(": ")
        for rr in runs(text):
            p.append(rr)
        return p

    def page_break(self):
        p = _w("p")
        r = _sub(p, "r")
        _sub(r, "br", type="page")
        return p

    # ------------------------------------------------------------------ assembly
    def insert_before(self, anchor, elements):
        for el in elements:
            anchor.addprevious(el)

    def append(self, elements):
        sect = self.body.find(W + "sectPr")
        for el in elements:
            sect.addprevious(el)

    def prune_unused_images(self):
        used = set(re.findall(r'r:embed="(rId\d+)"', etree.tostring(self.doc).decode()))
        for rel in list(self.rels):
            if rel.get("Type").endswith("/image") and rel.get("Id") not in used:
                target = "word/" + rel.get("Target")
                self.rels.remove(rel)
                self.parts.pop(target, None)

    def save(self, path: Path):
        self.parts["word/document.xml"] = etree.tostring(self.doc, xml_declaration=True, encoding="UTF-8",
                                                         standalone=True)
        self.parts["word/_rels/document.xml.rels"] = etree.tostring(self.rels, xml_declaration=True,
                                                                    encoding="UTF-8", standalone=True)
        self.parts["word/numbering.xml"] = etree.tostring(self.numbering, xml_declaration=True,
                                                          encoding="UTF-8", standalone=True)
        ct = self.parts["[Content_Types].xml"].decode()
        if 'Extension="png"' not in ct:
            ct = ct.replace("<Default ", '<Default Extension="png" ContentType="image/png"/><Default ', 1)
            self.parts["[Content_Types].xml"] = ct.encode()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for n, b in self.parts.items():
                z.writestr(n, b)


def docx_to_pdf(docx: Path, pdf: Path):
    """Let Microsoft Word (COM) update every field - caption numbers, then the contents and the lists of
    figures/tables with their page numbers - save the .docx, and export the PDF with heading bookmarks."""
    import subprocess
    ps = (f"$w = New-Object -ComObject Word.Application; $w.Visible = $false; "
          f"try {{ $d = $w.Documents.Open('{Path(docx).resolve()}', $false, $false); "
          f"$d.Fields.Update() | Out-Null; "
          f"foreach ($t in $d.TablesOfContents) {{ $t.Update() }}; "
          f"foreach ($t in $d.TablesOfFigures) {{ $t.Update() }}; "
          f"$d.Repaginate(); "
          f"foreach ($t in $d.TablesOfContents) {{ $t.UpdatePageNumbers() }}; "
          f"foreach ($t in $d.TablesOfFigures) {{ $t.UpdatePageNumbers() }}; "
          f"$d.Save(); "
          f"$d.ExportAsFixedFormat('{Path(pdf).resolve()}', 17, $false, 0, 0, 1, 1, 0, $true, $true, 1); "
          f"$d.Close([ref] 0) }} finally {{ $w.Quit() }}")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
