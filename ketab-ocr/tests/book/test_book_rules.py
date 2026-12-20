from ketab_ocr.book.layout.book_rules import fix_book, mark_credits, mark_running_headers, mark_section_numbers
from ketab_ocr.book.page import Line, Page
from ketab_ocr.book.roles import Role

W, H = 1000, 1400


def line(text, y, role=Role.BODY, x0=100, x1=900):
    return Line(box=(x0, y, x1, y + 30), text=text, visual=text, role=role)


def page(name, lines):
    return Page(name, W, H, list(lines), list(range(len(lines))), [], [])


def body(y0, n=5):
    return [line("متن کتاب در این صفحه", y0 + 40 * k) for k in range(n)]


def test_credit_lines_are_not_headings_and_a_repeated_stamp_is_dropped():
    stamp = [line("ناشر نسخه الکترونیک", 600, Role.HEADING, 300, 700), line("سفا", 640, Role.HEADING, 400, 600)]
    pages = [
        page("a", [line("Scanned By Solmaz", 100, Role.HEADING, 300, 700), *body(300)]),
        page("b", [*body(100), *stamp]),
        page("c", [*body(100), line("ناشر نسخه الکترونیک", 900, Role.HEADING, 300, 700)]),
    ]
    mark_credits(pages)
    assert pages[0].lines[0].role == Role.BODY  # kept as text, just not a heading
    assert [x.role for x in pages[1].lines[-2:]] == [Role.OTHER, Role.OTHER]  # the stamp and what is stuck to it
    assert pages[2].lines[-1].role == Role.OTHER


def test_running_header_misread_differently_on_each_page():
    texts = ["۴/ جورج اورول", "۶ خورح ادرون", "۸/ حورج اورول", "۱۰/ خورج اوزول"]
    pages = [page(str(k), [line(t, 40, Role.HEADING, 600, 900), *body(200)]) for k, t in enumerate(texts)]
    mark_running_headers(pages)
    assert all(p.lines[0].role == Role.HEADER for p in pages)


def test_numbered_heading_inside_the_page_is_not_a_running_header():
    pages = [
        page(
            str(k),
            [
                line(f"رباعی شمارهٔ {2 * k + 1}", 40, Role.HEADING, 600, 900),
                *body(100, 3),
                line(f"رباعی شمارهٔ {2 * k + 2}", 400, Role.HEADING, 600, 900),
                *body(450, 3),
            ],
        )
        for k in range(4)
    ]
    mark_running_headers(pages)
    assert all(p.lines[0].role == Role.HEADING for p in pages)


def test_lone_rising_numbers_become_section_headings():
    pages = [page(str(k), [*body(100, 3), line(str(k + 1), 500, Role.BODY, 480, 520), *body(600, 3)]) for k in range(3)]
    mark_section_numbers(pages)
    assert all(p.lines[3].role == Role.HEADING and p.lines[3].start for p in pages)


def test_repeated_numbers_are_not_sections():
    pages = [page(str(k), [*body(100, 3), line("۵", 500, Role.BODY, 480, 520), *body(600, 3)]) for k in range(3)]
    mark_section_numbers(pages)
    assert all(p.lines[3].role == Role.BODY for p in pages)


def test_contents_numbers_never_become_page_numbers():
    p = page("toc", [line("فصل اول", 40, Role.BODY, 500, 900), line("۱۲", 40, Role.BODY, 100, 150), *body(200)])
    p.entries = [(0, 1)]
    fix_book([p])
    assert p.lines[1].role == Role.BODY


def test_chapter_title_repeated_as_running_header_stays_a_heading():
    opening = page("0", [line("مقدمه", 40, Role.HEADING, 600, 900), *body(200)])
    rest = [page(str(k), [line(f"مقدمه /{k}", 40, Role.HEADER, 100, 300), *body(200)]) for k in range(1, 4)]
    mark_running_headers([opening, *rest])
    assert opening.lines[0].role == Role.HEADING
