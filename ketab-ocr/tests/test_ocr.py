from pathlib import Path

import numpy as np
import pytest

from ketab_ocr import KetabOCR
from ketab_ocr.ocr import LINE_HEIGHT, line_crops, normalize_contrast, preprocess, trim_margins

DATA = Path(__file__).parent / "data"
ASSETS = Path(__file__).parent.parent / "assets"


def test_trim_cuts_only_oversized_margins():
    page = np.full((300, 600), 255, np.uint8)
    page[100:120, 200:400] = 0  # 20 px high "text"
    trimmed = trim_margins(page)
    assert trimmed.shape == (20 + 2 * 12, 200 + 2 * 30)
    assert trim_margins(trimmed).shape == trimmed.shape  # normal margins are kept


def test_blank_image_is_left_alone():
    blank = np.full((40, 100), 255, np.uint8)
    assert trim_margins(blank) is blank


def test_preprocess_shape_and_range():
    x = preprocess(DATA / "line.png")
    assert x.shape[0] == LINE_HEIGHT and x.dtype == np.float32
    assert x.min() >= 0.0 and x.max() <= 1.0


def page_with_lines(n, height=20, gap=30, dark=False):
    page = np.full((60 + n * (height + gap), 600), 255, np.uint8)
    for i in range(n):
        y = 40 + i * (height + gap)
        page[y : y + height, 150:450] = 0
        page[y - 6 : y - 3, 300:310] = 0  # a dot above the line belongs to it
    return 255 - page if dark else page


def test_light_text_on_dark_is_inverted():
    g = normalize_contrast(page_with_lines(1, dark=True))
    assert g[0, 0] > 200 and g[45, 300] < 50


def test_faint_text_is_stretched():
    faint = np.where(page_with_lines(1) == 0, 170, 215).astype(np.uint8)
    g = normalize_contrast(faint)
    assert int(g.max()) - int(g.min()) > 200


def test_line_crops_frame_like_training():
    crops = line_crops(page_with_lines(1))
    assert len(crops) == 1
    h, w = crops[0].shape
    assert 26 <= h <= 36 and 300 < w < 340  # line + dot (23 px) plus about a fifth of it above and below


def test_several_lines_are_split_and_dots_kept():
    assert len(line_crops(page_with_lines(3))) == 3
    assert len(line_crops(page_with_lines(3), split=False)) == 1


def test_one_pixel_strokes_keep_their_full_height():
    """Light web fonts draw strokes one pixel wide; the crop must hold the whole letters, not just the baseline."""
    img = np.full((48, 640), 255, np.uint8)
    img[30, 150:600] = 60  # baseline
    for x in range(160, 590, 9):  # thin uprights of different heights, like letters on a baseline
        img[30 - (6 + x % 7) : 30, x] = 90
    (crop,) = line_crops(img)
    assert crop.shape[0] >= 14


def test_cut_off_neighbour_line_is_dropped():
    page = page_with_lines(1)
    page[0:6, 100:500] = 0  # the bottom of the line above, cut by the crop
    assert len(line_crops(page)) == 1


@pytest.fixture(scope="module")
def ocr():
    try:
        return KetabOCR.from_hub()
    except Exception as e:  # no network or no access to the model repo
        pytest.skip(f"model not available: {e}")


def test_read(ocr):
    assert ocr.read(DATA / "line.png") == "کتاب خواندن بهترین راه برای یادگیری است."


def test_read_many_keeps_order(ocr):
    texts = ocr.read_many([DATA / "line_numbers.png", DATA / "line.png"])
    assert texts == ["این کتاب در سال ۱۴۰۲ با قیمت ۲۵۰٬۰۰۰ تومان چاپ شد.", "کتاب خواندن بهترین راه برای یادگیری است."]


@pytest.mark.parametrize(
    "name, text",
    [
        ("example_1.png", "کتاب خواندن بهترین راه برای یادگیری است."),
        ("example_2.png", "این کتاب در سال ۱۴۰۲ با قیمت ۲۵۰٬۰۰۰ تومان چاپ شد."),
        ("example_3.png", "نسخهٔ جدید Python 3.13 را نصب کنید (رایگان است)."),
    ],
)
def test_readme_examples(ocr, name, text):
    assert ocr.read(ASSETS / name) == text


def test_two_lines_in_one_image(ocr):
    from PIL import Image

    a, b = Image.open(DATA / "line.png").convert("L"), Image.open(DATA / "line_numbers.png").convert("L")
    both = Image.new("L", (max(a.width, b.width), a.height + b.height + 10), 255)
    both.paste(a, (both.width - a.width, 0))
    both.paste(b, (both.width - b.width, a.height + 10))
    first, second = "کتاب خواندن بهترین راه برای یادگیری است.", "این کتاب در سال ۱۴۰۲ با قیمت ۲۵۰٬۰۰۰ تومان چاپ شد."
    assert ocr.read(both) == f"{first}\n{second}"
    assert "\n" not in ocr.read(both, split=False)


def test_white_text_on_black(ocr):
    from PIL import Image, ImageOps

    inverted = ImageOps.invert(Image.open(DATA / "line.png").convert("L"))
    assert ocr.read(inverted) == "کتاب خواندن بهترین راه برای یادگیری است."
