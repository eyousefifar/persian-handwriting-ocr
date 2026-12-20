import pytest

from ketab_ocr.bidi import logical_from_visual, visual_label


@pytest.mark.parametrize(
    "text",
    [
        "کتاب خواندن بهترین راه برای یادگیری است.",
        "این کتاب در سال ۱۴۰۲ چاپ شد.",
        "قیمت: 250,000 تومان",
        "نسخهٔ Python 3.12 (جدید) آمد.",
        "می‌خواهم «کتاب» را بخوانم",
    ],
)
def test_round_trip(text):
    assert logical_from_visual(visual_label(text)) == text


def test_left_to_right_text_is_unchanged():
    assert logical_from_visual("Hello 123") == "Hello 123"
