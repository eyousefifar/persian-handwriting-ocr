"""Word, Markdown and the searchable PDF (colour scans), without the models."""

import io
import zipfile
from xml.etree import ElementTree

import pikepdf
import pypdfium2 as pdfium
from PIL import Image, ImageDraw

from ketab_ocr.book.convert import build_outputs
from ketab_ocr.book.output.export import blocks, markdown
from ketab_ocr.book.output.render import BookRenderer
from ketab_ocr.book.output.searchable_pdf import write_searchable_pdf
from ketab_ocr.book.page import Asset, Line, Page, Source
from ketab_ocr.book.roles import Role
from ketab_ocr.book.source import colour_or_gray

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def line(text, y, role=Role.BODY, start=True, x0=100, x1=900):
    return Line(box=(x0, y, x1, y + 30), text=text, visual=text, role=role, start=start)


def book_page(name="a", source=None):
    lines = [
        line("فصل اول", 50, Role.HEADING),
        line("متن کتاب با Python 3 و یک [پیوند]", 120),
        line("مصراع یک", 200, Role.POETRY, x0=550),
        line("مصراع دو", 200, Role.POETRY, x1=450),
        line("۱. یادداشت", 1300, Role.FOOTNOTE),
    ]
    pic = Asset("picture", (100, 600, 900, 900), f"{name}_00_picture.png", 0.9, caption_lines=[])
    table = Asset("table", (100, 950, 900, 1100), f"{name}_01_table.png", 0.9, cells=[["نام", "سن"], ["علی", "۳۰"]])
    return Page(name, 1000, 1400, lines, list(range(len(lines))), [(2, 3)], [pic, table], source)


def test_markdown_blocks():
    chunks = BookRenderer().render([book_page()])
    kinds = [b.kind for b in blocks(chunks)]
    assert kinds == ["heading", "paragraph", "couplet", "note", "figure", "table"]
    md = markdown(blocks(chunks), {"h0": 1}, "کتاب")
    assert md.startswith("# کتاب\n\n## فصل اول\n\nمتن کتاب با Python 3 و یک \\[پیوند\\]")
    assert "مصراع یک  \nمصراع دو" in md and "![](assets/a_00_picture.png)" in md
    assert "| نام | سن |\n| --- | --- |\n| علی | ۳۰ |" in md and "> ۱. یادداشت" in md


def test_word_and_markdown_files(tmp_path):
    (tmp_path / "assets").mkdir()
    Image.new("RGB", (400, 150), (200, 30, 30)).save(tmp_path / "assets" / "a_00_picture.png")
    result = build_outputs([book_page()], tmp_path, "کتاب")
    assert result.markdown.read_text(encoding="utf-8").startswith("# کتاب")
    with zipfile.ZipFile(result.docx) as z:
        names = set(z.namelist())
        assert {"[Content_Types].xml", "word/document.xml", "word/styles.xml", "word/media/image1.png"} <= names
        doc = ElementTree.fromstring(z.read("word/document.xml"))
        ElementTree.fromstring(z.read("word/styles.xml"))
    body = doc.find(f"{W}body")
    texts = ["".join(t.text or "" for t in p.iter(f"{W}t")) for p in body.iter(f"{W}p")]
    assert texts[0] == "کتاب" and "فصل اول" in texts and "متن کتاب با Python 3 و یک [پیوند]" in texts
    assert body.find(f"{W}sectPr/{W}bidi") is not None
    # Latin stretches are left-to-right runs, Persian ones right-to-left
    runs = {"".join(t.text for t in r.iter(f"{W}t")): r.find(f"{W}rPr/{W}rtl") is not None for r in body.iter(f"{W}r")}
    assert runs["Python 3"] is False and runs["متن کتاب با "] is True
    tables = body.findall(f"{W}tbl")
    assert len(tables) == 2 and all(t.find(f"{W}tblPr/{W}bidiVisual") is not None for t in tables)


def colour_scan(path, junk="OLD OCR JUNK"):
    """A one-image colour page (a scan) with someone's old invisible text layer on it."""
    img = Image.new("RGB", (850, 1100), (250, 240, 210))
    draw = ImageDraw.Draw(img)
    draw.rectangle((100, 100, 750, 400), fill=(20, 90, 200))
    draw.rectangle((100, 500, 750, 530), fill=(10, 10, 10))
    buffer = io.BytesIO()
    img.save(buffer, "PDF", resolution=100)
    pdf = pikepdf.Pdf.open(io.BytesIO(buffer.getvalue()))
    page = pdf.pages[0]
    page.obj.Resources.Font = pikepdf.Dictionary(
        F1=pikepdf.Dictionary(Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1, BaseFont=pikepdf.Name.Helvetica)
    )
    page.contents_add(pikepdf.Stream(pdf, f"BT 3 Tr /F1 12 Tf 72 300 Td ({junk}) Tj ET".encode()), prepend=False)
    pdf.save(path)


def colours(page):
    xobjects = page.obj.Resources.XObject
    return [pikepdf.PdfImage(x).as_pil_image().mode for _, x in xobjects.items() if x.Subtype == pikepdf.Name.Image]


def test_colour_scan_keeps_its_image_and_drops_the_old_text(tmp_path):
    src = tmp_path / "scan.pdf"
    colour_scan(src)
    page = Page(
        "s",
        850,
        1100,
        [Line((100, 500, 750, 530), "سلام", "مالس")],
        [0],
        [],
        [],
        Source(str(src), 0, 100 / 72, False, True),
    )
    out = tmp_path / "searchable.pdf"
    assert write_searchable_pdf([page], tmp_path, out) == 1
    with pikepdf.Pdf.open(out) as pdf:
        assert colours(pdf.pages[0]) == ["RGB"]
    text = pdfium.PdfDocument(out)[0].get_textpage().get_text_range()
    assert "OLD OCR JUNK" not in text and "سلام" in text  # stored as printed, copied back in reading order
    assert "OLD OCR JUNK" in pdfium.PdfDocument(src)[0].get_textpage().get_text_range()  # the original is unchanged


def test_rotated_scan_is_rebuilt_in_colour(tmp_path):
    src = tmp_path / "scan.pdf"
    colour_scan(src)
    with pikepdf.Pdf.open(src, allow_overwriting_input=True) as pdf:
        pdf.Root.Pages.Rotate = 90  # inherited from the page tree
        pdf.save(src)
    rendered = pdfium.PdfDocument(src)[0].render(scale=100 / 72).to_pil()
    colour_or_gray(rendered).save(tmp_path / "s.jpg")
    page = Page("s", *rendered.size, [line("سلام", 300)], [0], [], [], Source(str(src), 0, 100 / 72, False, True))
    out = tmp_path / "searchable.pdf"
    assert write_searchable_pdf([page], tmp_path, out) == 1
    with pikepdf.Pdf.open(out) as pdf:
        assert colours(pdf.pages[0]) == ["RGB"]
        (image,) = (x for _, x in pdf.pages[0].obj.Resources.XObject.items())
        assert image.Width > image.Height  # the page as rendered (turned), not the original's upright image


def test_colour_or_gray():
    colour = Image.new("RGB", (200, 200), (250, 250, 250))
    ImageDraw.Draw(colour).rectangle((20, 20, 120, 120), fill=(200, 20, 20))
    assert colour_or_gray(colour).mode == "RGB"
    grayish = Image.new("RGB", (200, 200), (250, 248, 251))
    ImageDraw.Draw(grayish).rectangle((20, 20, 120, 120), fill=(30, 32, 29))
    assert colour_or_gray(grayish).mode == "L"
