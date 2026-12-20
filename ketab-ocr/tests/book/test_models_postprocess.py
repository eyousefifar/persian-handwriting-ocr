import numpy as np

from ketab_ocr.book.models.english import looks_english
from ketab_ocr.book.models.layout_detector import regions_from_outputs
from ketab_ocr.book.models.text_lines import boxes_from_map, preprocess
from ketab_ocr.book.page import Page
from ketab_ocr.book.source import parse_page_range


def test_line_map_to_boxes_scales_back_to_the_page():
    prob = np.zeros((96, 160), np.float32)
    prob[20:30, 20:140] = 0.9  # one line on the model's map
    quads = boxes_from_map(prob, width=320, height=192)
    assert len(quads) == 1
    xs, ys = quads[0][:, 0], quads[0][:, 1]
    assert xs.min() < 40 and xs.max() > 280 and ys.min() < 40 and ys.max() > 60  # grown back ("unclip") and x2 scale


def test_preprocess_sizes_are_multiples_of_32():
    x = preprocess(np.full((2200, 1500), 255, np.uint8), 960)
    assert x.shape[:2] == (1, 3) and x.shape[2] % 32 == 0 and x.shape[3] % 32 == 0 and max(x.shape[2:]) <= 960


def test_layout_outputs_to_regions():
    logits = np.full((3, 2), -10.0, np.float32)
    logits[1, 1] = 5.0  # query 1 is class 1
    boxes = np.array([[0.5, 0.5, 0.1, 0.1], [0.5, 0.25, 0.5, 0.1], [0.1, 0.1, 0.1, 0.1]], np.float32)
    regions = regions_from_outputs(logits, boxes, ["text", "picture"], 1000, 2000, 0.3)
    assert len(regions) == 1 and regions[0].label == "picture"
    assert np.allclose(regions[0].box, (250, 400, 750, 600))


def test_english_line_test():
    assert looks_english("Fully insulated bolted connector")
    assert not looks_english("کتاب Python")
    assert not looks_english("12 34")


def test_page_range():
    assert parse_page_range("1-3,7, 9-10") == [1, 2, 3, 7, 9, 10]


def test_page_json_round_trip():
    d = {
        "name": "p",
        "width": 10,
        "height": 20,
        "order": [0],
        "pairs": [[0, 1]],
        "entries": [[2, 3]],
        "assets": [],
        "source": None,
        "lines": [
            {"box": [1, 2, 3, 4], "text": "t", "visual": "t", "role": "heading", "start": True, "reader": "ketab"}
        ],
    }
    assert Page.from_dict(d).to_dict() == {
        **d,
        "pairs": [(0, 1)],
        "entries": [(2, 3)],
        "lines": [{**d["lines"][0], "box": (1, 2, 3, 4)}],
    }
    old = {k: v for k, v in d.items() if k != "entries"}  # pages written before contents rows existed
    assert Page.from_dict(old).entries == []


def test_a_separator_rule_only_governs_its_own_page():
    import numpy as np

    from ketab_ocr.book.layout.footnotes import apply_separator_rule
    from ketab_ocr.book.roles import Role

    gray = np.full((1400, 2000), 255, np.uint8)
    gray[1000:1002, 1600:1900] = 0  # a short rule on the right page
    right = [(1100, 200 + 40 * k, 1900, 224 + 40 * k) for k in range(15)] + [(1100, 1020, 1900, 1040)]
    left = [(100, 1020, 900, 1040)]
    roles = dict.fromkeys(range(16), Role.BODY)
    assert apply_separator_rule(roles, right, gray)[15] == Role.FOOTNOTE
    assert apply_separator_rule({0: Role.BODY}, left, gray)[0] == Role.BODY
