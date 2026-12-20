import zipfile

from ketab_ocr.book.models.tables import table_cells
from ketab_ocr.book.output.epub import write_epub
from ketab_ocr.book.output.render import BookRenderer, Heading
from ketab_ocr.book.output.toc import nav_html, table_of_contents
from ketab_ocr.book.page import Asset, Line, Page
from ketab_ocr.book.roles import Role


def test_table_cells_rows_and_columns_right_to_left():
    boxes = [(600, 10, 700, 30), (100, 10, 200, 30), (600, 50, 700, 70), (100, 50, 200, 70)]
    texts = ["نام", "سن", "علی", "۳۰"]
    assert table_cells(boxes, texts) == [["نام", "سن"], ["علی", "۳۰"]]


def line(text, y, role=Role.BODY, start=False):
    return Line(box=(100, y, 900, y + 20), text=text, visual=text, role=role, start=start)


def page(name, lines, pairs=(), assets=()):
    return Page(name, 1000, 1400, list(lines), list(range(len(lines))), list(pairs), list(assets))


def test_paragraph_runs_over_the_page_break():
    p1 = page("a", [line("اول", 100, start=True), line("ادامه", 130)])
    p2 = page("b", [line("پایان.", 100), line("بعدی", 130, start=True)])
    chunks = BookRenderer().render([p1, p2])
    assert chunks[0] == "" and chunks[1].startswith("<p>اول ادامه پایان.</p>")


def test_footnote_goes_after_the_paragraph_it_interrupts():
    p1 = page("a", [line("متن", 100, start=True), line("۱. یادداشت", 1300, Role.FOOTNOTE, start=True)])
    p2 = page("b", [line("ادامهٔ متن.", 100)])
    chunks = BookRenderer().render([p1, p2])
    assert chunks[1] == '<p>متن ادامهٔ متن.</p>\n<aside class="fn">۱. یادداشت</aside>'


def test_couplet_and_heading_and_skipped_roles():
    lines = [
        line("سرآغاز", 50, Role.HEADING),
        line("مصراع یک", 100, Role.POETRY),
        line("مصراع دو", 100, Role.POETRY),
        line("۱۲", 1350, Role.PAGE_NUMBER),
    ]
    r = BookRenderer()
    html = r.render([page("a", lines, pairs=[(1, 2)])])[0]
    assert (
        '<h3 id="h0">سرآغاز</h3>' in html
        and '<div class="beyt"><span>مصراع یک</span><span>مصراع دو</span></div>' in html
    )
    assert "۱۲" not in html
    assert r.headings == [Heading("سرآغاز", 0, "h0")]


def test_picture_goes_before_the_first_line_below_it():
    lines = [line("بالا", 100, start=True), line("پایین", 700, start=True)]
    pic = Asset("picture", (100, 300, 900, 600), "a_00_picture.png", 0.9)
    html = BookRenderer().render([page("a", lines, assets=[pic])])[0]
    assert html.index("بالا") < html.index("<figure>") < html.index("پایین")


def test_toc_nests_sections_under_chapters():
    heads = [Heading("فصل اول", 0, "h0"), Heading("آغاز", 0, "h1"), Heading("فصل دوم", 1, "h2")]
    toc = table_of_contents(heads, 2)
    assert [(e.text, e.level) for e in toc] == [("فصل اول", 1), ("آغاز", 2), ("فصل دوم", 1)]
    assert nav_html(toc).count("<ol>") == 2


def test_toc_falls_back_to_pages():
    assert [e.text for e in table_of_contents([], 3)] == ["1", "2", "3"]


def test_epub_layout(tmp_path):
    path = tmp_path / "b.epub"
    write_epub(path, "کتاب", ["<p>سلام</p>"], table_of_contents([], 1), {"x.png": b"\x89PNG"})
    with zipfile.ZipFile(path) as z:
        first = z.infolist()[0]
        assert first.filename == "mimetype" and first.compress_type == zipfile.ZIP_STORED
        names = set(z.namelist())
        assert {
            "META-INF/container.xml",
            "OEBPS/content.opf",
            "OEBPS/nav.xhtml",
            "OEBPS/p0000.xhtml",
            "OEBPS/assets/x.png",
        } <= names
        assert 'page-progression-direction="rtl"' in z.read("OEBPS/content.opf").decode()


def test_code_lines_form_one_block():
    lines = [line("کد زیر:", 100, start=True), line("x = 1", 130, Role.CODE), line("print(x)", 160, Role.CODE)]
    html = BookRenderer().render([page("a", lines)])[0]
    assert html == "<p>کد زیر:</p>\n<pre>x = 1\nprint(x)</pre>"


def test_text_inside_a_picture_does_not_move_it():
    lines = [line("بالا", 100, start=True), line("درون شکل", 320, Role.FIGURE_TEXT), line("پایین", 700, start=True)]
    lines[1].box = (100, 320, 900, 340)
    pic = Asset("picture", (100, 300, 900, 600), "a_00_picture.png", 0.9)
    html = BookRenderer().render([page("a", lines, assets=[pic])])[0]
    assert html.index("بالا") < html.index("<figure>") < html.index("پایین")
    assert "درون شکل" not in html


def test_two_notes_on_one_line_are_split():
    lines = [
        line("متن", 100, start=True),
        line("Seinbin .۱: آهنگساز روس Limoge .۲: شهری در فرانسه", 1300, Role.FOOTNOTE),
    ]
    html = BookRenderer().render([page("a", lines)])[0]
    assert html.count('<aside class="fn">') == 2 and '<aside class="fn">Limoge .۲: شهری در فرانسه</aside>' in html


def test_a_latin_term_note_opens_a_new_note():
    lines = [
        line("متن", 100, start=True),
        line("Seinbin .۱: آهنگساز روس", 1300, Role.FOOTNOTE),
        line("Limoge .۲: شهری در فرانسه", 1330, Role.FOOTNOTE),
    ]
    html = BookRenderer().render([page("a", lines)])[0]
    assert html.count('<aside class="fn">') == 2
