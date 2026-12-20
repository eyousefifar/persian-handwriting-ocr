"""Small images of a few lines cut out of a page (snippets): lines that touch, lines at the image edge, and the layout
model calling the whole snippet a picture."""

import numpy as np

from ketab_ocr.book.layout.assets import covered_by_text
from ketab_ocr.book.lines.detect import line_crop
from ketab_ocr.book.models.layout_detector import Region
from ketab_ocr.book.models.text_lines import TextLineDetector
from ketab_ocr.ocr import finder_rows, line_crops


def lines_image(rows, width=300, height=None):
    """White image with black strokes where the text rows are: (top, bottom, left, right)."""
    img = np.full((height or max(r[1] for r in rows), width), 255, np.uint8)
    for top, bottom, left, right in rows:
        for x in range(left, right - 1, 4):  # strokes 2 px wide, mostly paper (as text is)
            img[top:bottom, x : x + 2] = 0
    return img


def test_touching_lines_are_split_where_the_finder_sees_two():
    img = lines_image([(0, 20, 20, 300), (20, 40, 120, 300)])  # no blank row between the lines
    assert len(line_crops(img)) == 1  # blank rows alone see one line
    finder = lambda g: [(20, 0, 300, 23), (120, 17, 300, 40)]  # noqa: E731  the finder's boxes overlap a little
    crops = line_crops(img, finder=finder)
    assert len(crops) == 2
    assert len(line_crops(img, split=False, finder=finder)) == 1
    bits = lambda g: [(30, 0, 60, 14), (200, 9, 230, 25)]  # noqa: E731  two small bits of one line at two heights
    assert len(line_crops(lines_image([(0, 25, 20, 300)]), finder=bits)) == 1


def test_specks_and_marks_do_not_make_rows():
    ink = lines_image([(5, 40, 10, 290)], height=45) == 0
    boxes = [(10, 5, 290, 40), (150, 20, 156, 26), (200, 2, 210, 9)]  # a line, a speck in it, a mark above it
    assert finder_rows(boxes, ink) == [(5, 40)]


def test_a_cut_off_neighbour_at_the_edge_is_not_a_row():
    ink = lines_image([(0, 6, 10, 290), (12, 40, 10, 290)], height=40) == 0
    assert finder_rows([(10, 0, 290, 6), (10, 12, 290, 40)], ink) == [(12, 40)]


def test_a_line_at_the_edge_gets_a_paper_margin():
    img = np.full((20, 100), 255, np.uint8)
    img[:, ::4] = 0  # strokes from edge to edge
    crop = line_crop(img, (0, 0, 100, 20))
    assert crop.shape == (24, 112)  # 0.1 line heights above and below, 0.3 left and right
    assert crop[:2].min() == 255 and crop[:, :6].min() == 255 and crop[2:-2, 6:-6].min() == 0


def test_a_snippet_called_a_picture_is_text_but_a_page_logo_is_not():
    snippet = lines_image([(2, 20, 40, 298), (24, 42, 150, 298)], height=44)
    boxes = [(38, 1, 299, 21), (148, 23, 299, 43)]
    texts = ["این یک خط است", "خط دوم"]
    whole, part = Region("picture", (0, 0, 300, 44), 0.9), Region("picture", (148, 22, 300, 44), 0.6)
    assert covered_by_text([whole, part], boxes, texts, snippet) == {id(whole), id(part)}
    assert not covered_by_text([whole], boxes, ["۱۲", "--"], snippet)  # no words: keep the picture

    page = np.full((1400, 1000), 255, np.uint8)
    page[100:180, 450:530] = 0  # a logo the line finder takes for a line
    logo = Region("picture", (440, 90, 540, 190), 0.9)
    page_boxes = [(450, 100, 530, 180)] + [(100, 300 + 40 * k, 900, 330 + 40 * k) for k in range(20)]
    page_texts = ["لوگو را"] + ["متن صفحه"] * 20
    assert not covered_by_text([logo], page_boxes, page_texts, page)


def test_small_images_are_enlarged_with_a_margin_for_the_finder():
    seen = []

    class Fake(TextLineDetector):
        def __init__(self):
            pass

        def _detect(self, gray):
            seen.append(gray.shape)
            return [(0.0, 0.0, gray.shape[1], gray.shape[0])]  # the whole input, margin included

    boxes = Fake().detect(np.full((30, 200), 255, np.uint8))
    assert seen[0][0] == 160  # (30 + 2 * 8) * 160 / 46
    assert boxes == [(0.0, 0.0, 200.0, 30.0)]  # back in the image's own pixels, the margin cut off
    seen.clear()
    Fake().detect(np.full((400, 300), 255, np.uint8))
    assert seen == [(400, 300)]  # a page is left as it is


def test_couplet_found_by_model_reads_right_half_first():
    from ketab_ocr.book.layout.analyze import _pairs_in_order

    # the rules ordered the halves as two lines, the left half (5) first; the model paired them as (6, 5)
    assert _pairs_in_order([1, 2, 5, 6, 7], [(6, 5)]) == [1, 2, 6, 5, 7]
    assert _pairs_in_order([1, 6, 2, 5, 7], [(6, 5)]) == [1, 6, 5, 2, 7]  # the left half joins its right half
    assert _pairs_in_order([3, 4], [(3, 4)]) == [3, 4]  # already right


def test_side_by_side_boxes_cut_at_the_gap():
    from ketab_ocr.book.lines.boxes import part_overlaps

    page = np.full((60, 400), 255, np.uint8)
    page[20:40, 20:170] = 0  # left half's ink ends at 170
    page[20:40, 200:380] = 0  # right half's ink starts at 200
    left, right = (10.0, 15.0, 215.0, 45.0), (195.0, 15.0, 390.0, 45.0)  # the left box reaches into the right half
    new_left, new_right = part_overlaps([left, right], page)
    assert new_left[2] == 195 and new_right[0] == 195  # left gives up what lies inside right
    page[20:40, 170:200] = 0  # ink touching: left as found
    assert part_overlaps([left, right], page) == [left, right]


def _couplet_page(extra=()):
    rows = []
    for k in range(6):  # six couplets: right half 600-1000, left half 100-500, gutter 500-600
        y = 100 + 60 * k
        rows += [(600.0, y, 1000.0, y + 40.0), (100.0, y, 500.0, y + 40.0)]
    return rows + list(extra)


def test_gutter_found_on_couplets_only():
    from ketab_ocr.book.lines.boxes import _gutter

    g = _gutter(_couplet_page())
    assert g is not None and g[0] >= 500 and g[1] <= 600 and len(g[2]) == 6
    prose = [(100.0, 100 + 60 * k, 1000.0, 140.0 + 60 * k) for k in range(12)]
    assert _gutter(prose) is None


def test_widely_spaced_half_line_joined_and_gutter_speck_dropped():
    from ketab_ocr.book.lines.boxes import verse_rows

    pieces = [(860.0, 460, 1000.0, 500), (700.0, 460, 820.0, 500), (600.0, 460, 660.0, 500), (100.0, 460, 500.0, 500)]
    speck = (540.0, 105, 560.0, 130)
    page = _couplet_page([*pieces, speck])
    rhyme = ["سخن گفت شاه", "بیامد به راه"] * 6 + ["پاره", "پاره", "پاره", "سپاه", "۰"]
    out = verse_rows(page, rhyme)
    assert (600.0, 460, 1000.0, 500) in out  # the three pieces of the right half are one box
    assert (100.0, 460, 500.0, 500) in out  # the left half is not joined across the gutter
    assert speck not in out
    assert verse_rows(_couplet_page(), rhyme[:12]) == _couplet_page()  # nothing to join: as found
    prose = [
        "و این سخن را گفت",
        "که در آن روزگار",
        "مردم شهر به",
        "دیدار او رفتند و",
        "آنچه دیده بودند",
        "را",
        "برای دیگران",
        "بازگو کردند تا",
        "همه از آن",
        "آگاه شوند و",
        "کسی بی‌خبر",
        "نماند",
    ]
    prose += ["پاره", "پاره", "پاره", "سپاه", "۰"]
    assert verse_rows(page, prose) == page  # no rhyme (a table, prose columns): as found
