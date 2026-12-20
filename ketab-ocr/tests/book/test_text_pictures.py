from ketab_ocr.book.layout.analyze import _page_numbers
from ketab_ocr.book.layout.assets import link_captions, tables_seen_as_pictures, text_pictures
from ketab_ocr.book.models.layout_detector import Region
from ketab_ocr.book.output.render import BookRenderer
from ketab_ocr.book.page import Asset, Line, Page
from ketab_ocr.book.roles import Role


def chart_lines():
    """An org chart: two columns of boxes, the right one holding a two-line box."""
    rows = []
    for k in range(5):
        y = 200 + 100 * k
        rows.append(((600, y, 900, y + 30), f"کمیته شماره {k}"))  # right column
        rows.append(((100, y, 400, y + 30), f"کارگروه ویژه {k}"))  # left column
    rows.append(((600, 232, 900, 262), "ادامه عنوان کمیته"))  # second line of the right column's first box
    return rows


def test_a_chart_of_word_labels_is_a_text_picture_but_a_diagram_of_tokens_is_not():
    chart = Region("picture", (50, 150, 950, 800), 0.9)
    rows = chart_lines()
    assert text_pictures([chart], [b for b, _ in rows], [t for _, t in rows]) == {id(chart)}
    circuit = [((100 + 60 * k, 300, 140 + 60 * k, 320), f"R{k}") for k in range(12)]
    assert text_pictures([chart], [b for b, _ in circuit], [t for _, t in circuit]) == set()


def test_text_picture_lines_follow_the_figure_right_column_first_one_paragraph_per_box():
    rows = chart_lines()
    lines = [Line(box=b, text=t, visual=t, role=Role.FIGURE_TEXT) for b, t in rows]
    lines.append(Line(box=(450, 700, 470, 720), text="ا", visual="ا", role=Role.FIGURE_TEXT))  # a mark of the drawing
    chart = Asset("picture", (50, 150, 950, 800), "chart.png", 0.9, text=True)
    page = Page("p", 1000, 1400, lines, list(range(len(lines))), [], [chart])
    html = BookRenderer().render([page])[0]
    paragraphs = [p.split("</p>")[0] for p in html.split("<p>")[1:]]
    assert html.startswith('<figure><img src="assets/chart.png"')
    assert paragraphs[0] == "کمیته شماره 0 ادامه عنوان کمیته"
    assert paragraphs[1:5] == [f"کمیته شماره {k}" for k in range(1, 5)]
    assert paragraphs[5:] == [f"کارگروه ویژه {k}" for k in range(5)]


def test_an_ordinary_picture_still_hides_its_labels():
    lines = [Line(box=(100, 200, 400, 230), text="برچسب نمودار", visual="", role=Role.FIGURE_TEXT)]
    page = Page("p", 1000, 1400, lines, [0], [], [Asset("picture", (50, 150, 950, 800), "f.png", 0.9)])
    assert "برچسب" not in BookRenderer().render([page])[0]


def test_page_of_pages_is_a_page_number_and_a_bare_number_is_no_caption():
    texts = ["صفحه ۵۰ از ۱۱۱", "Page 3 of 9", "در صفحه ۵۰ از ۱۱۱ آمده است", "۱۳۹۷/۵"]
    roles = _page_numbers([Role.CAPTION, Role.BODY, Role.BODY, Role.BODY], texts)
    assert roles == [Role.PAGE_NUMBER, Role.PAGE_NUMBER, Role.BODY, Role.BODY]
    picture = [Asset("picture", (100, 100, 900, 600), "f", 0.9)]
    lines = [Line(box=(450, 610, 550, 640), text="۷", visual="۷", role=Role.CAPTION)]
    link_captions(picture, lines, 1400)
    assert picture[0].caption_lines == []


def test_a_table_of_names_found_as_a_picture_too_stays_a_table_but_a_chart_stays_a_picture():
    picture, table = Region("picture", (50, 150, 950, 800), 0.8), Region("table", (52, 150, 950, 800), 0.6)
    rows = chart_lines()
    assert tables_seen_as_pictures([picture, table], [b for b, _ in rows], [t for _, t in rows]) == {id(picture)}
    ticks = [((100 + 60 * k, 300, 140 + 60 * k, 320), f"{2020 + k}") for k in range(12)]
    assert tables_seen_as_pictures([picture, table], [b for b, _ in ticks], [t for _, t in ticks]) == set()
