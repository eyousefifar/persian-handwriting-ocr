from ketab_ocr.book.layout import rules
from ketab_ocr.book.roles import Role

W, H = 1000, 1400


def column(x0, x1, y0, n, step=40, height=24):
    return [(x0, y0 + k * step, x1, y0 + k * step + height) for k in range(n)]


def test_single_column_reads_top_to_bottom():
    boxes = column(100, 900, 100, 8)
    out = rules.layout(boxes, ["متن"] * 8, W, H, hints={})
    assert out.order == list(range(8))
    assert all(r == Role.BODY for r in out.roles.values())


def test_two_columns_read_right_column_first():
    right = column(550, 900, 100, 6)
    left = column(100, 450, 100, 6)
    prose = ["این کتاب", "در سال", "چاپ شد و", "به دست", "خوانندگان", "رسید که"]
    more = ["پس از آن", "نویسنده", "کار دیگری", "را آغاز", "کرد اما", "نیمه ماند"]
    out = rules.layout(right + left, prose + more, W, H, hints={})
    assert out.pairs == []  # rows of two that don't rhyme are columns, not couplets
    assert out.order[:6] == list(range(6))
    assert out.order[6:] == list(range(6, 12))


def test_spread_is_split_at_the_gutter_right_page_first():
    width, height = 2000, 1400
    right = column(1100, 1900, 100, 10)
    left = column(100, 900, 100, 10)
    boxes = left + right
    split = rules.split_spread(boxes, width, height)
    assert split is not None
    right_ids, left_ids = split
    assert set(right_ids) == set(range(10, 20)) and set(left_ids) == set(range(10))
    out = rules.layout(boxes, ["متن"] * 20, width, height, hints={})
    assert out.spread and out.order[:10] == list(range(10, 20))


def test_watermark_across_the_gutter_does_not_hide_it():
    width, height = 2000, 1400
    boxes = column(100, 900, 200, 10) + column(1100, 1900, 200, 10) + [(700, 20, 1300, 50)]  # site name at the top
    assert rules.split_spread(boxes, width, height) is not None


def test_portrait_page_is_never_a_spread():
    assert rules.split_spread(column(100, 400, 100, 10) + column(600, 900, 100, 10), W, H) is None


def test_rhyming_rows_are_verse():
    # masnavi: each couplet's halves end alike
    texts = ["دلم", "غمم", "بهار", "یار", "کار", "بار", "شب", "تب"]
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]
    assert rules.is_verse(pairs, texts) is True


def test_prose_rows_are_not_verse():
    texts = ["این کتاب", "در سال", "چاپ شد و", "به دست", "خوانندگان", "رسید که"]
    assert rules.is_verse([(0, 1), (2, 3), (4, 5)], texts) is False


def test_too_little_text_is_undecided():
    assert rules.is_verse([(0, 1)], ["دل", "گل"]) is None


def test_couplet_rows_become_poetry_pairs_right_half_first():
    boxes, texts = [], []
    endings = ["ار", "ار", "ست", "ست", "ان", "ان", "ید", "ید"]
    for k in range(4):
        y = 100 + 50 * k
        boxes += [(550, y, 900, y + 24), (100, y, 450, y + 24)]
        texts += ["سخن" + endings[2 * k], "بیت" + endings[2 * k + 1]]
    out = rules.layout(boxes, texts, W, H, hints={})
    assert out.pairs == [(0, 1), (2, 3), (4, 5), (6, 7)]
    assert out.order == list(range(8))
    assert all(out.roles[i] == Role.POETRY for i in range(8))


def test_detector_hints_win_and_page_numbers_go_last():
    boxes = [(400, 60, 600, 90), *column(100, 900, 150, 5), (480, 1300, 520, 1325)]
    texts = ["عنوان", "متن", "متن", "متن", "متن", "متن", "۱۲"]
    out = rules.layout(boxes, texts, W, H, hints={0: Role.HEADING})
    assert out.roles[0] == Role.HEADING and 0 in out.starts
    assert out.roles[6] == Role.PAGE_NUMBER and out.order[-1] == 6


def test_contents_rows_keep_title_and_page_number_together():
    titles = [(500, 100 + 50 * k, 900, 124 + 50 * k) for k in range(4)]
    numbers = [(100, 100 + 50 * k, 160, 124 + 50 * k) for k in range(4)]
    texts = ["پیشگفتار", "فصل نخست", "فصل دوم", "فصل سوم"] + ["۱۱....", "۱۳", "۴۰..", "۵۲"]
    out = rules.layout(titles + numbers, texts, W, H, hints={})
    assert out.entries == [(k, k + 4) for k in range(4)]
    assert out.pairs == [] and all(out.roles[i] == Role.BODY for i in range(8))
    assert out.order == [0, 4, 1, 5, 2, 6, 3, 7]
    assert out.starts == {0, 1, 2, 3}


def test_code_lines_keep_their_role_and_stand_alone():
    boxes = column(100, 900, 100, 4)
    out = rules.layout(
        boxes, ["def f(x):", "    return x", "y = f(1)", "print(y)"], W, H, hints=dict.fromkeys(range(4), Role.CODE)
    )
    assert all(out.roles[i] == Role.CODE for i in range(4))
    assert out.order == [0, 1, 2, 3] and out.starts == {0, 1, 2, 3}


def test_lines_beside_a_picture_are_not_short():
    full = column(100, 900, 100, 3)
    beside = column(500, 900, 220, 5)  # a picture fills x 100..460 next to these lines
    rest = column(100, 900, 420, 3)
    picture = (100, 215, 460, 410)
    texts = ["متن"] * 11
    plain = rules.layout(full + beside + rest, texts, W, H, hints={})
    aware = rules.layout(full + beside + rest, texts, W, H, hints={}, figures=[picture])
    assert {3, 4, 5, 6, 7} & plain.starts  # without the picture the narrow lines look like paragraph ends
    assert not {4, 5, 6, 7, 8} & aware.starts


def test_footnotes_in_two_columns_are_read_column_by_column():
    body = column(100, 900, 100, 6)
    right = column(550, 900, 1100, 2, step=30, height=18)
    left = column(100, 450, 1100, 2, step=30, height=18)
    hints = {i: Role.FOOTNOTE for i in range(6, 10)}
    out = rules.layout(body + right + left, ["متن"] * 10, W, H, hints=hints)
    assert out.order[6:] == [6, 7, 8, 9]


def test_numbered_notes_follow_their_numbers():
    body = column(100, 900, 100, 6)
    notes = [(650, 1100, 900, 1118), (400, 1100, 640, 1118), (100, 1100, 390, 1118)]  # set left to right
    texts = ["متن"] * 6 + ["3. Dark Harbor", "2. Cedar Hill", "1. Kate Blackwell"]
    out = rules.layout(body + notes, texts, W, H, hints={i: Role.FOOTNOTE for i in range(6, 9)})
    assert out.order[6:] == [8, 7, 6]
