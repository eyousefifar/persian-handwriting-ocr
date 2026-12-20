"""Searchable PDF: the original pages with an invisible text layer in reading order.

What you copy or search is our reading, drawn exactly over the printed line: one run per line in visual
(left-to-right) order, the form that copies back correctly in pdfium (Chrome), PDFKit (Preview, Safari) and pdf.js
(Firefox). The text uses a glyphless font (every character has an empty glyph and a ToUnicode entry to itself) in
render mode 3 (invisible), stretched to the line box. Built with pikepdf (MPL-2.0) and fontTools (MIT).
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from pathlib import Path

import pikepdf
from pikepdf import Array, Dictionary, Name, Stream
from PIL import Image

from ..page import Page

FONT_KEY = "FGL"


def write_searchable_pdf(pages: Sequence[Page], image_dir: str | Path, path: str | Path) -> int:
    """Add a text layer to the PDF pages that need one (scans, or vector pages without text). A scan keeps its own
    image (colours and resolution as in the original) with any old text layer taken out, so someone's old OCR does
    not stay searchable; a page whose text cannot be taken out is rebuilt from its rendered image
    ``<image_dir>/<page name>.jpg``. Returns the number of pages written; nothing is written when no page needs a
    layer."""
    out = pikepdf.Pdf.new()
    keep_open: list[pikepdf.Pdf] = []
    originals: dict[str, pikepdf.Pdf] = {}
    font = None
    written = 0
    for page in pages:
        src = page.source
        if src is None or src.has_text:
            continue
        if src.pdf not in originals:
            originals[src.pdf] = pikepdf.Pdf.open(src.pdf)
        if src.scan and not _copy_without_text(out, originals[src.pdf].pages[src.index]):
            buffer = io.BytesIO()
            Image.open(Path(image_dir) / f"{page.name}.jpg").save(buffer, "PDF", resolution=72 * src.scale)
            one = pikepdf.Pdf.open(io.BytesIO(buffer.getvalue()))
            keep_open.append(one)
            out.pages.append(one.pages[0])
        elif not src.scan:
            out.pages.append(originals[src.pdf].pages[src.index])
        pdf_page = out.pages[-1]
        mb = [float(v) for v in pdf_page.mediabox]
        font = _add_text_layer(out, pdf_page, _runs(page, mb, src.scale), mb[3], font)
        written += 1
    if written:
        out.save(path)
    return written


def _copy_without_text(out: pikepdf.Pdf, page: pikepdf.Page) -> bool:
    """Append a copy of a scanned page with every text object (BT ... ET) removed from its content and from the forms
    it draws; the original file is never changed. False (nothing appended) when the page is rotated or cropped (the
    text layer is placed in the rendered page's frame) or its content cannot be parsed."""
    rotate, crop = _inherited(page.obj, Name.Rotate), _inherited(page.obj, Name.CropBox)
    media = [float(v) for v in page.mediabox]
    if (rotate is not None and int(rotate) % 360) or (crop is not None and [float(v) for v in crop] != media):
        return False
    out.pages.append(page)
    copy = out.pages[-1]
    try:
        copy.obj.Contents = out.make_stream(_strip_text(copy))
        _strip_forms(copy.obj.get(Name.Resources), set(), 0)
    except (pikepdf.PdfError, ValueError, TypeError):
        del out.pages[-1]
        return False
    return True


def _inherited(obj, key):
    """A page attribute, set on the page or on a page-tree node above it."""
    for _ in range(32):
        if obj is None:
            return None
        if key in obj:
            return obj[key]
        obj = obj.get(Name.Parent)
    return None


def _strip_text(content) -> bytes:
    kept, inside = [], False
    for instruction in pikepdf.parse_content_stream(content):
        op = str(instruction.operator)
        if op == "BT":
            inside = True
        elif op == "ET":
            inside = False
        elif not inside:
            kept.append(instruction)
    return pikepdf.unparse_content_stream(kept)


def _strip_forms(resources, seen: set, depth: int) -> None:
    if resources is None or depth > 3 or Name.XObject not in resources:
        return
    for _, xobject in resources.XObject.items():
        if xobject.get(Name.Subtype) != Name.Form or xobject.objgen in seen:
            continue
        seen.add(xobject.objgen)
        xobject.write(_strip_text(xobject))
        _strip_forms(xobject.get(Name.Resources), seen, depth + 1)


def _runs(page: Page, mediabox: list[float], scale: float) -> list[tuple[list[float], str]]:
    """(box in PDF points from the top, visual text) for every line, reading order first."""
    order = list(page.order) + [i for i in range(len(page.lines)) if i not in set(page.order)]
    heights = sorted(x.box[3] - x.box[1] for x in page.lines) or [10]
    band = 0.5 * heights[len(heights) // 2]
    runs = []
    for line in (page.lines[i] for i in order):
        if not line.visual:
            continue
        # a band of one height round the line's middle: neighbouring line boxes overlap, and pdfium re-orders runs
        # whose sizes differ, so every run gets the page's typical size
        x0, y0, x1, y1 = line.box
        middle = (y0 + y1) / 2
        box = [
            mediabox[0] + x0 / scale,
            (middle - band / 2) / scale,
            mediabox[0] + x1 / scale,
            (middle + band / 2) / scale,
        ]
        text = line.visual
        if text.endswith("-"):  # an ASCII hyphen at the right end makes pdfium join the line to the one before
            text = text[:-1] + "‐"
        runs.append((box, text))
    return runs


def _add_text_layer(pdf: pikepdf.Pdf, page: pikepdf.Page, runs, top: float, font=None):
    font = font or _glyphless_font(pdf)
    if Name.Resources not in page.obj:
        page.obj.Resources = Dictionary()
    resources = page.obj.Resources
    if Name.Font not in resources:
        resources.Font = Dictionary()
    resources.Font[Name("/" + FONT_KEY)] = font
    content = "".join(_run(box, text, top) for box, text in runs).encode()
    page.contents_add(Stream(pdf, content), prepend=False)
    return font


def _run(box: list[float], text: str, top: float) -> str:
    """One invisible run filling the box (PDF points, y from the top) with ``text``."""
    x0, y0, x1, y1 = box
    size = max(1.0, (y1 - y0) * 0.85)
    stretch = 100.0 * max(1.0, x1 - x0) / (len(text) * 0.5 * size)
    baseline = top - y1 + 0.15 * (y1 - y0)
    hex_text = text.encode("utf-16-be").hex().upper()
    return f"BT 3 Tr /{FONT_KEY} {size:.2f} Tf {stretch:.2f} Tz 1 0 0 1 {x0:.2f} {baseline:.2f} Tm <{hex_text}> Tj ET\n"


def _glyphless_font(pdf: pikepdf.Pdf):
    descriptor = pdf.make_indirect(
        Dictionary(
            Type=Name.FontDescriptor,
            FontName=Name.GlyphLess,
            Flags=5,
            FontBBox=Array([0, -200, 500, 800]),
            ItalicAngle=0,
            Ascent=800,
            Descent=-200,
            CapHeight=800,
            StemV=80,
            FontFile2=Stream(pdf, _glyphless_ttf()),
        )
    )
    cid_font = pdf.make_indirect(
        Dictionary(
            Type=Name.Font,
            Subtype=Name.CIDFontType2,
            BaseFont=Name.GlyphLess,
            CIDSystemInfo=Dictionary(
                Registry=pikepdf.String("Adobe"), Ordering=pikepdf.String("Identity"), Supplement=0
            ),
            FontDescriptor=descriptor,
            DW=500,
            CIDToGIDMap=Stream(pdf, b"\x00\x01" * 65536),
        )
    )
    return pdf.make_indirect(
        Dictionary(
            Type=Name.Font,
            Subtype=Name.Type0,
            BaseFont=Name.GlyphLess,
            Encoding=Name("/Identity-H"),
            DescendantFonts=Array([cid_font]),
            ToUnicode=Stream(pdf, _to_unicode()),
        )
    )


def _glyphless_ttf() -> bytes:
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.ttGlyphPen import TTGlyphPen

    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder([".notdef", "g"])
    fb.setupCharacterMap({})
    empty = TTGlyphPen(None).glyph()
    fb.setupGlyf({".notdef": empty, "g": empty})
    fb.setupHorizontalMetrics({".notdef": (500, 0), "g": (500, 0)})
    fb.setupHorizontalHeader(ascent=800, descent=-200)
    fb.setupNameTable({"familyName": "GlyphLess", "styleName": "Regular"})
    fb.setupOS2()
    fb.setupPost()
    fb.setupMaxp()
    buffer = io.BytesIO()
    fb.save(buffer)
    return buffer.getvalue()


def _to_unicode() -> bytes:
    """Identity ToUnicode CMap: every 2-byte code maps to the same code point (bfrange blocks of at most 100)."""
    blocks = [range(0, 100), range(100, 200), range(200, 256)]
    ranges = "".join(
        f"{len(b)} beginbfrange\n" + "\n".join(f"<{h:02X}00> <{h:02X}FF> <{h:02X}00>" for h in b) + "\nendbfrange\n"
        for b in blocks
    )
    return (
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
        "/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n"
        "1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n"
        + ranges
        + "endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n"
    ).encode()
