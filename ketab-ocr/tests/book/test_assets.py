from PIL import Image

from ketab_ocr.book.layout.assets import find_assets, link_captions
from ketab_ocr.book.models.layout_detector import Region
from ketab_ocr.book.page import Asset, Line
from ketab_ocr.book.roles import Role


def caption(text, box):
    return Line(box=box, text=text, visual=text, role=Role.CAPTION)


def test_a_region_found_as_table_and_picture_is_kept_once():
    regions = [Region("table", (10, 10, 200, 100), 0.8), Region("picture", (12, 10, 200, 98), 0.6)]
    assets, crops = find_assets("p", Image.new("L", (300, 300), 255), regions, [], [])
    assert [a.label for a in assets] == ["table"] and len(crops) == 1


def test_product_grid_names_above_photos_go_to_the_photo_below():
    # two rows of photos; each name sits right above its photo, so it is also just under the photo of the row above
    photos = [Asset("picture", (100, 100, 400, 300), "a", 0.9), Asset("picture", (100, 360, 400, 560), "b", 0.9)]
    lines = [caption("نام یک", (150, 60, 350, 90)), caption("نام دو", (150, 315, 350, 345))]
    link_captions(photos, lines, 1400)
    assert photos[0].caption_lines == [0] and photos[1].caption_lines == [1]


def test_table_caption_above_and_figure_caption_below_on_one_page():
    assets = [Asset("table", (100, 100, 900, 300), "t", 0.9), Asset("picture", (100, 500, 900, 800), "f", 0.9)]
    lines = [caption("جدول ۱", (400, 60, 600, 90)), caption("شکل ۱", (400, 810, 600, 840))]
    link_captions(assets, lines, 1400)
    assert assets[0].caption_lines == [0] and assets[1].caption_lines == [1]


def test_program_lines_next_to_a_code_block_join_it():
    from ketab_ocr.book.layout.analyze import _extend_code

    boxes = [(100, 100, 600, 130), (100, 135, 500, 165), (100, 170, 700, 200), (100, 300, 900, 330)]
    texts = ["x = int(input())", "print(x)", "متن فارسی", 'print("far")']
    roles = [Role.CODE, Role.BODY, Role.BODY, Role.BODY]
    _extend_code(roles, boxes, texts)
    assert roles == [Role.CODE, Role.CODE, Role.BODY, Role.BODY]  # Persian prose and far-away lines stay


def test_stacked_statements_are_code_even_without_a_code_box():
    from ketab_ocr.book.layout.analyze import _extend_code

    boxes = [(100, 100, 600, 130), (100, 135, 500, 165), (100, 170, 700, 200)]
    texts = ["m = (x << 5) - x", 'print("y = ", y)', "Enter x: 17"]
    roles = [Role.BODY] * 3
    _extend_code(roles, boxes, texts)
    assert roles == [Role.CODE] * 3  # two statements start the block; the program's output under it joins


def test_an_english_reference_list_is_not_code():
    from ketab_ocr.book.layout.analyze import _extend_code

    boxes = [(100, 100, 900, 130), (100, 135, 900, 165)]
    texts = ["Smith, J. (2000): Persian Type. Tehran.", "Brown, A. (1999): Old Scripts. London."]
    roles = [Role.BODY] * 2
    _extend_code(roles, boxes, texts)
    assert roles == [Role.BODY, Role.BODY]
