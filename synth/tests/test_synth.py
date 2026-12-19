"""Tests of the synthetic Persian handwriting generator.

    .venv/bin/python -m unittest synth.tests.test_synth -v

They cover what would silently corrupt a training set: fonts that cannot draw a letter in some joining
form, labels that change meaning under normalization, ZWNJ rendered as a join or as a space, digits in the
wrong order, words not sitting on one baseline, deviations that flip or clip ink, and runs that are not
reproducible across worker counts.
"""

from __future__ import annotations

import json
import tempfile
import unicodedata
import unittest
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from synth import augment, generate
from synth.augment import MIN_STROKE, Rules
from synth.fonts import CURATED_FAMILIES, DEFAULT_ROOTS, REQUIRED_DIGITS, REQUIRED_LETTERS, REQUIRED_PUNCT
from synth.fonts import FontBank, _norm, index_fonts
from synth.render import CANON, LINE, LINE_PAD, SCALE, WORD, WORD_WIDTHS, Renderer, downsample
from synth.style import INKS, PAPER_WEIGHTS, Style, StyleBank
from synth.text import Corpus, Lexicon, add_diacritics, compose_line, is_word, load_alphabet, normalize
from synth.verify import verify

ROOT = Path(__file__).resolve().parents[2]
JADIJADI = ROOT / "words" / "jadijadi_words.txt"
DASTKHAT = ROOT / "data" / "dastkhat" / "data" / "metadata.csv"
ALPHABET = ROOT / "models" / "coreml" / "v9_alphabet.json"
MARKS = "َُِّْ"


def style(**changes) -> Style:
    """A plain, neat, black-on-white style with the given fields replaced."""
    base = dict(seed=0, writer=0, font="vazirmatn-regular", size=1.0, slant=0.0, weight=0.0, spacing=0.25, baseline=0.0,
                ink="black", paper="white", neatness=1.0, pressure=0.0, rotation=0.0, elastic=0.0, blur=0.0, noise=0.0,
                jpeg=0, shadow=0.0, bleed=0.0, soft=1.0, flow=0.0, dust=0)
    return Style(**{**base, **changes})


def ink_rows(alpha: np.ndarray, level: float = 0.5) -> tuple[int, int]:
    rows = np.flatnonzero((alpha > level).any(axis=1))
    return int(rows[0]), int(rows[-1])


def column_profile(alpha: np.ndarray) -> np.ndarray:
    return (alpha > 0.5).mean(axis=0)


class FontTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = index_fonts(DEFAULT_ROOTS)
        cls.bank = FontBank.load()

    def test_every_requested_family_is_curated(self):
        bases = {f.base_family for f in self.bank.faces}
        for family in CURATED_FAMILIES:
            with self.subTest(family=family):
                self.assertTrue(any(_norm(family) in _norm(base) or _norm(base) in _norm(family) for base in bases),
                                f"{family} missing; on disk: {sorted(bases)}")

    def test_curated_faces_are_usable_and_distinct(self):
        self.assertGreaterEqual(len(self.bank.faces), 40)
        self.assertEqual(len({f.key for f in self.bank.faces}), len(self.bank.faces))
        self.assertLessEqual(max(Counter(f.base_family for f in self.bank.faces).values()), 6)
        self.assertTrue({"naskh", "hand", "nastaliq", "ruqaa", "display"} <= {f.category for f in self.bank.faces})
        for face in self.bank.faces:
            self.assertTrue(face.coverage["ok"], face.key)
            self.assertFalse(face.farsi_digits, face.key)
            self.assertFalse(face.axes, face.key)
            self.assertIn(face.license, {"OFL-1.1", "Public-domain", "Apache-2.0", "MIT"}, face.key)

    def test_farsi_digit_builds_are_detected_and_left_out(self):
        farsi = [f for f in self.index if f.farsi_digits]
        self.assertGreater(len(farsi), 60)
        self.assertFalse({f.key for f in farsi} & {f.key for f in self.bank.faces})
        self.assertIn("vazirmatn-regular", self.bank.by_key)
        self.assertNotIn("vazirmatn-fd-regular", self.bank.by_key)

    def test_renders_matches_real_ink_in_every_joining_form(self):
        renderer, checked = Renderer(self.bank), 0
        for face in self.bank.faces:
            font = renderer.font(face, CANON)
            self.assertTrue(face.renders("کتاب‌ها ۱۴۰۴ «!»"), face.key)
            self.assertFalse(face.renders("\U0001F600"), face.key)
            for char in REQUIRED_LETTERS + REQUIRED_DIGITS + REQUIRED_PUNCT:
                for token in (char, char + "ا", "ب" + char, "ب" + char + "ب"):
                    if not face.renders(token):           # a bracket or letter the face lacks is in its coverage
                        continue
                    left, top, right, bottom = font.getbbox(token, direction="rtl", language="fa", anchor="ls")
                    self.assertGreater(right, left, f"{face.key} draws no width for {token!r}")
                    self.assertGreater(bottom, top, f"{face.key} draws no height for {token!r}")
                    checked += 1
        self.assertGreater(checked, 5000)

    def test_families_filter(self):
        bank = FontBank.load(only=["Dastkhat"])
        self.assertTrue(bank.faces)
        self.assertEqual({f.base_family for f in bank.faces}, {"Dastkhat"})
        with self.assertRaises(SystemExit):
            FontBank.load(only=["No Such Family"])


class TextTests(unittest.TestCase):
    def test_normalize(self):
        for raw, expected in (
            ("كتاب يادداشت‌ها  ١٢٣", "کتاب یادداشت‌ها ۱۲۳"),        # Arabic yeh / kaf, Arabic-Indic digits
            ("ﻻ اله", "لا اله"),                                   # presentation forms
            ("\u200cهای کم", "های کم"),                            # an MPHD line that was cut at a ZWNJ
            ("‌کتاب‌ ", "کتاب"),                                    # ZWNJ at a word edge
            ("البته\u200c\u200cها", "البته‌ها"),                     # doubled ZWNJ
            ("a\u200c\u200cb\u200d c", "a‌b c"),                    # ZWJ goes, zero-width space is a space
            ("آب\u00a0و\ufeffهوا", "آب وهوا"),                      # NBSP is a space, BOM goes
            ("کتاب َ", "کتاب"),                                    # a mark that lost its base
            ("  چند   فاصله\tو\tتاب ", "چند فاصله و تاب"),
            ("۱۲ и ٣", "۱۲ и ۳"),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(normalize(raw), expected)
        for text in ("کتاب‌ها ۱۴۰۴", "آب و هوا", "«گفت: سلام!»", "مثلاً", "دَر"):
            self.assertEqual(normalize(text), text)                                     # idempotent, NFC
            self.assertEqual(normalize(text), unicodedata.normalize("NFC", normalize(text)))

    def test_is_word(self):
        for word, expected in (("کتاب‌ها", True), ("اب", True), ("کتاب ها", False), ("و", False), ("book", False),
                               ("کتاب،", False), ("۱۲۳", False), ("ً", False), ("آ" * 25, False)):
            self.assertEqual(is_word(word), expected, word)

    def test_add_diacritics_keeps_the_label_exact(self):
        rng = np.random.default_rng(0)
        for text in ("کتاب‌های خوب", "دانشگاه تهران در سال ۱۴۰۴", "123", "!»", ""):
            marked = add_diacritics(text, rng, marks=2)
            added = [c for c in marked if c not in text]
            self.assertTrue(all(c in MARKS for c in added), marked)
            self.assertLessEqual(len(added), 2)
            self.assertEqual("".join(c for c in marked if c not in MARKS), text)
            self.assertFalse(any(a in MARKS and b in MARKS for a, b in zip(marked, marked[1:])))

    def test_lexicon_and_corpus_load(self):
        lexicon = Lexicon.load([JADIJADI])
        self.assertGreater(len(lexicon.words), 15000)
        self.assertEqual(len(lexicon.words), len(set(lexicon.words)))
        self.assertTrue(all(is_word(w) for w in lexicon.words))
        self.assertIsNone(Lexicon.load([JADIJADI], charset=frozenset("ژ")))         # no word fits that alphabet
        with self.assertRaises(SystemExit):
            Lexicon.load([ROOT / "no-such-list.txt"])
        corpus = Corpus.load([DASTKHAT])
        self.assertGreater(len(corpus.lines), 600)
        self.assertAlmostEqual(float(corpus.probs.sum()), 1.0, places=6)
        self.assertIn("می‌کنند.", corpus.vocab)
        self.assertTrue(all(3 <= len(line.split()) for line in corpus.lines))

    def test_compose_line_word_counts(self):
        lexicon, corpus = Lexicon.load([JADIJADI]), Corpus.load([DASTKHAT])
        rng = np.random.default_rng(1)
        sources = set()
        for source in ("corpus", "vocab", "lexicon", "mix"):
            for _ in range(40):
                text, used = compose_line(rng, source, lexicon, corpus, 3, 10)
                sources.add(used)
                self.assertTrue(3 <= len(text.split()) <= 10, text)
                self.assertIn(unicodedata.category(text[0]), ("Lo", "Nd"), text)     # never starts on "،" or ")"
        self.assertEqual(sources, {"corpus", "vocab", "lexicon"})

    def test_alphabet_loading(self):
        alphabet = load_alphabet(ALPHABET)
        self.assertEqual(len(alphabet), 181)
        self.assertTrue({"ا", "‌", "۱", "1", "a", "«"} <= alphabet)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "chars.txt"
            path.write_text("اب‌\n", encoding="utf-8")
            self.assertEqual(load_alphabet(path), {"ا", "ب", "‌"})


class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = FontBank.load()
        cls.renderer = Renderer(cls.bank)
        cls.face = cls.bank.by_key["vazirmatn-regular"]

    def test_word_canvas_and_fixed_baseline(self):
        for word in ("کتاب", "و", "دانشگاه"):
            ink = self.renderer.word(word, self.face)
            self.assertEqual(ink.alpha.shape, (WORD.height * SCALE, WORD_WIDTHS[0] * SCALE), word)
            self.assertEqual(downsample(ink.alpha, ink.canvas).shape, (64, 256), word)
        top, bottom = ink_rows(self.renderer.word("ا", self.face).alpha)
        self.assertEqual(bottom, WORD.baseline * SCALE - 1)                        # an alef sits on the baseline

    def test_long_word_canvas(self):
        self.assertEqual(self.renderer.word("مسئولیت‌پذیری‌هایشان‌تر", self.face).alpha.shape[1], WORD_WIDTHS[1] * SCALE)
        self.assertEqual(self.renderer.word("کتاب", self.face).alpha.shape[1], WORD_WIDTHS[0] * SCALE)
        ink = self.renderer.word("نابرابری‌خواهی‌ترین‌هایشان‌ترند", self.face)        # longer than 512: shrunk to fit
        self.assertEqual(ink.alpha.shape[1], WORD_WIDTHS[1] * SCALE)
        cols = np.flatnonzero((ink.alpha > 0.5).any(axis=0))
        self.assertGreaterEqual(cols[0], 8 * SCALE)
        self.assertLessEqual(cols[-1], ink.alpha.shape[1] - 8 * SCALE)

    def test_zwnj_is_neither_a_join_nor_a_space(self):
        joined, broken, spaced = (self.renderer.token(self.face, t).alpha for t in ("کتابها", "کتاب‌ها", "کتاب ها"))
        self.assertNotEqual(joined.shape, broken.shape)
        self.assertGreater(spaced.shape[1] - broken.shape[1], 0.05 * CANON)         # a space is far wider than a ZWNJ
        self.assertGreater(np.abs(joined - cv2.resize(broken, joined.shape[::-1])).mean(), 0.02)

    def test_digits_run_left_to_right_inside_rtl(self):
        for first, second in (("۱", "۲"), ("1", "2"), ("۱۲", "۹۰")):
            both = column_profile(self.renderer.token(self.face, first + second).alpha)
            same_order = np.concatenate([column_profile(self.renderer.token(self.face, first).alpha),
                                         column_profile(self.renderer.token(self.face, second).alpha)])
            reversed_order = np.concatenate([column_profile(self.renderer.token(self.face, second).alpha),
                                             column_profile(self.renderer.token(self.face, first).alpha)])
            same_order, reversed_order = same_order[:len(both)], reversed_order[:len(both)]
            self.assertLess(np.abs(both - same_order).sum(), 0.5 * np.abs(both - reversed_order).sum())

    def test_diacritics_and_dots_leave_ink(self):
        plain, marked = (self.renderer.token(self.face, t).alpha for t in ("کتاب", "کُتاب"))
        self.assertGreater(marked.shape[0], plain.shape[0])                         # the damma stacks above
        components = cv2.connectedComponents((self.renderer.token(self.face, "ب").alpha > 0.5).astype(np.uint8))[0]
        self.assertGreater(components, 2)                                            # a body and its dot

    def test_line_is_right_to_left_on_one_baseline(self):
        ink = self.renderer.line(["ا", "د", "ب", "ت"], self.face)                           # no descender in Vazirmatn
        centres = [(x0 + x1) / 2 for x0, _, x1, _ in ink.boxes]
        self.assertEqual(centres, sorted(centres, reverse=True))                    # first logical word is rightmost
        for x0, _, x1, _ in ink.boxes:                                               # all four sit on the baseline
            self.assertAlmostEqual(ink_rows(ink.alpha[:, x0:x1])[1], round(ink.baseline) - 1, delta=1)
        self.assertEqual(ink.alpha.shape[0], LINE.height * SCALE)
        self.assertEqual(downsample(ink.alpha, ink.canvas).shape[0], 48)
        self.assertGreaterEqual(ink.width, 120)
        self.assertEqual(downsample(ink.alpha, ink.canvas).shape[1] % 8, 0)
        self.assertTrue(all(b[2] <= ink.alpha.shape[1] - LINE_PAD[1] * SCALE for b in ink.boxes))
        self.assertTrue(all(b[0] >= 12 * SCALE - SCALE for b in ink.boxes))

    def test_every_line_fits_the_canvas_whatever_the_face(self):
        for face in self.bank.faces:
            ink = self.renderer.line(["کتاب‌ها", "را", "می‌خوانم"], face)
            top, bottom = ink_rows(ink.alpha)
            self.assertGreater(top, (LINE.baseline - LINE.above - 2) * SCALE, face.key)
            self.assertLess(bottom, (LINE.baseline + LINE.below + 2) * SCALE, face.key)
            self.assertEqual(downsample(ink.alpha, ink.canvas).shape[0], 48, face.key)

    def test_no_font_no_sample(self):
        with self.assertRaises(ValueError):
            StyleBank(self.bank, seed=0).sample(1, "\U0001F600", "line")



class AugmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = FontBank.load()
        cls.renderer = Renderer(cls.bank)
        cls.styles = StyleBank(cls.bank, seed=1)

    def make(self, st: Style):
        ink = self.renderer.line("کتاب‌های خوب را می‌خوانم".split(), self.styles.face(st.font), st.size, st.spacing)
        return ink, np.random.default_rng(0), st

    def test_warp_keeps_the_text_inside_and_the_right_way_round(self):
        for st in (style(rotation=-2.5, slant=0.3, elastic=0.9, baseline=1.2),
                   style(rotation=2.5, slant=-0.3, elastic=0.9, baseline=1.2, weight=0.8),
                   style(rotation=4.0, slant=0.33, pressure=1.0, neatness=0.25)):
            ink, rng, st = self.make(st)
            rules = augment.paper_structure(ink.alpha.shape, ink.baseline, ink.em, rng, "lined")
            ink, rules, transform = augment.warp(ink, rules, rng, st)
            top, bottom = ink_rows(ink.alpha, 0.05)
            self.assertGreater(top, 0)
            self.assertLess(bottom, ink.alpha.shape[0] - 1)
            centres = [(x0 + x1) / 2 for x0, _, x1, _ in transform.points(ink.boxes, final=False)]
            self.assertEqual(centres, sorted(centres, reverse=True))                # never flipped
            self.assertEqual(rules.mask.shape, ink.alpha.shape)                     # the paper was warped along
            self.assertLessEqual(ink.zoom, 1.0)
            self.assertEqual(downsample(ink.alpha, ink.canvas).shape[1] % 8, 0)

    def test_jitter_moves_dots_but_never_drops_them(self):
        for neatness in (0.2, 0.6, 1.0):
            ink, rng, st = self.make(style(neatness=neatness))
            ink, _, transform = augment.warp(ink, None, rng, st)
            boxes = [tuple(int(round(v)) for v in b) for b in transform.points(ink.boxes, final=False)]
            before = float((ink.alpha > 0.5).sum())
            augment.jitter_marks(ink, boxes, rng, st)
            self.assertAlmostEqual(float((ink.alpha > 0.5).sum()) / before, 1.0, delta=0.02)
            top, bottom = ink_rows(ink.alpha, 0.05)
            self.assertGreater(top, 0)
            self.assertLess(bottom, ink.alpha.shape[0] - 1)

    def test_restroke_respects_weight_and_the_minimum(self):
        heavier, rng, st = self.make(style(weight=0.6))
        thinner, _, st2 = self.make(style(weight=-0.35, pressure=1.0, neatness=0.3))
        plain = float((heavier.alpha > 0.5).sum())
        augment.restroke(heavier, rng, st)
        augment.restroke(thinner, np.random.default_rng(0), st2)
        self.assertGreater((heavier.alpha > 0.5).sum(), plain)
        self.assertLess((thinner.alpha > 0.5).sum(), plain)
        for ink in (heavier, thinner):
            mask = (ink.alpha > 0.5).astype(np.uint8)
            width = 4 * cv2.distanceTransform(mask, cv2.DIST_L2, 5).sum() / mask.sum() / SCALE
            self.assertGreaterEqual(width, MIN_STROKE * ink.canvas.height - 0.05)

    def test_photometric_makes_a_dark_on_light_scan(self):
        ink, rng, st = self.make(style(paper="recycled", pressure=0.7, bleed=0.5, shadow=0.18, jpeg=70, blur=0.8))
        rules = augment.paper_structure(ink.alpha.shape, ink.baseline, ink.em, rng, "grid")
        ink, rules, _ = augment.warp(ink, rules, rng, st)
        alpha, paper = downsample(ink.alpha, ink.canvas), Rules(downsample(rules.mask, ink.canvas), rules.rgb)
        image, coverage = augment.photometric(alpha, paper, rng, st)
        self.assertEqual(image.dtype, np.uint8)
        self.assertEqual(image.shape, alpha.shape)
        self.assertEqual(coverage.shape, alpha.shape)
        self.assertGreater(np.median(image), 180)                                    # paper stays light
        self.assertLess(int(np.percentile(image[coverage > 0.5], 20)), 100)          # ink stays dark
        self.assertGreaterEqual(int(image.min()), 0)
        self.assertLessEqual(int(image.max()), 255)

    def test_paper_structure(self):
        shape, baseline = (LINE.height * SCALE, 1200), LINE.baseline * SCALE
        rng = np.random.default_rng(0)
        self.assertIsNone(augment.paper_structure(shape, baseline, 100.0, rng, "white"))
        rules = augment.paper_structure(shape, baseline, 100.0, rng, "lined")
        self.assertTrue(np.all(rules.mask[:, 200] == rules.mask[:, 700]))            # horizontal rules only
        self.assertTrue(any(baseline <= row <= baseline + 20 for row in np.flatnonzero(rules.mask.any(axis=1))))
        grid = augment.paper_structure(shape, baseline, 100.0, rng, "grid")
        self.assertGreater(len(np.flatnonzero(grid.mask.any(axis=0))), 5)

    def test_blank_scans(self):
        self.assertIsNone(augment.load_scans(None))
        self.assertIsNone(augment.load_scans("/no/such/dir"))
        with tempfile.TemporaryDirectory() as folder:
            blank = np.clip(245 + np.random.default_rng(0).normal(0, 3, (90, 130)), 0, 255).astype(np.uint8)
            cv2.imwrite(str(Path(folder) / "blank.png"), blank)
            (Path(folder) / "notes.txt").write_text("not an image")
            scans = augment.load_scans(folder)
            self.assertEqual(len(scans), 1)
            ink, _, st = self.make(style())
            alpha = downsample(ink.alpha, ink.canvas)
            image, _ = augment.photometric(alpha, None, np.random.default_rng(3), st, scans)
            self.assertEqual(image.shape, alpha.shape)

    def test_writer_style_is_stable_and_consistent(self):
        bank = StyleBank(self.bank, seed=42)
        first = bank.sample(1234, "کتاب‌ها", "line")
        self.assertEqual(first, bank.sample(1234, "کتاب‌ها", "line"))                # deterministic per seed
        self.assertEqual(first, StyleBank(self.bank, seed=42).sample(1234, "کتاب‌ها", "line"))
        self.assertNotEqual(first.seed, bank.sample(1235, "کتاب‌ها", "line").seed)
        self.assertGreater(len({bank.writer(w)[0].key for w in range(bank.writers)}), 5)
        for w in (0, 7, 255):
            face, base = bank.writer(w)
            self.assertEqual(bank.writer(w), (face, base))
            self.assertIn(face, bank.by_category[face.category])
            self.assertTrue(0 <= base["neatness"] <= 1 and 0 <= base["pressure"] <= 1)
        for seed in range(60):                                                       # a face that cannot draw the text is replaced
            st = bank.sample(seed, "کتاب‌ها ۱۴۰۴ ٪", "line")
            self.assertTrue(self.bank.by_key[st.font].renders("کتاب‌ها ۱۴۰۴ ٪"))
            self.assertIn(st.paper, PAPER_WEIGHTS)
            self.assertIn(st.ink, INKS)
            self.assertGreaterEqual(st.size * LINE.above, LINE.above * 0.9)


class GenerateTests(unittest.TestCase):
    """End to end on a small text set: the CLI, the verifier, reproducibility across worker counts."""

    alphabet = load_alphabet(ALPHABET)

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls._tmp.name)
        cls.scans = cls.folder / "scans"
        cls.scans.mkdir()
        cv2.imwrite(str(cls.scans / "blank.png"), np.clip(246 + np.random.default_rng(0).normal(0, 4, (70, 90)), 0, 255).astype(np.uint8))
        cls.small = ["--lexicon", str(JADIJADI), "--corpus", str(DASTKHAT), "--alphabet", str(ALPHABET)]

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def run_(self, name, workers, seed=5, extra=()):
        out = self.folder / name
        generate.main(["--out", str(out), "--num-words", "18", "--num-lines", "10", "--workers", str(workers),
                       "--seed", str(seed), *self.small, *extra])
        return out

    @staticmethod
    def digest(out: Path) -> dict:
        return {p.relative_to(out).as_posix(): p.read_bytes() for folder in ("words", "lines") for p in sorted((out / folder).glob("*.png"))}

    def test_output_is_complete_and_verifies(self):
        out = self.run_("a", workers=3, extra=["--no-contact-sheet", "--paper-dir", str(self.scans)])
        type(self).first = out
        report = verify(out, self.alphabet)
        self.assertEqual(report["problems"], [])
        self.assertTrue(report["ok"])
        self.assertEqual((report["words"]["count"], report["lines"]["count"]), (18, 10))
        self.assertEqual(report["words"]["height"], 64)
        self.assertTrue(set(report["words"]["widths"]) <= {256, 512})
        self.assertEqual(report["lines"]["height"], 48)
        self.assertTrue(set(report["lines"]["words_per_line"]) <= set(range(3, 11)))
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["samples"], 28)
        self.assertEqual(summary["alphabet"]["outside"], "")
        self.assertEqual(summary["alphabet"]["size"], 181)
        self.assertEqual(summary["contact_sheets"], [])
        self.assertFalse((out / "contact_sheet_words.png").exists())
        rows = (out / "labels.tsv").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(rows), 28)
        self.assertEqual(rows[0], "words/w_000000.png\t" + rows[0].split("\t", 1)[1])
        self.assertEqual(len({row.split("\t")[0] for row in rows}), 28)
        self.assertEqual(report["words"]["distinct_words"], 18)
        self.assertTrue((out / "coverage.tsv").exists())

    def test_same_seed_same_bytes_whatever_the_worker_count(self):
        a = self.digest(self.run_("b", workers=1))
        b = self.digest(self.run_("c", workers=4))
        self.assertEqual(a, b)
        self.assertEqual(len(a), 28)
        self.assertNotEqual(a, self.digest(self.run_("d", workers=2, seed=6)))

    def test_contact_sheets_and_diacritics(self):
        out = self.run_("e", workers=2, extra=["--diacritics", "0.6"])
        for name in ("contact_sheet_words.png", "contact_sheet_lines.png"):
            with Image.open(out / name) as sheet:
                self.assertGreater(sheet.width, 400)
        records = [json.loads(line) for line in (out / "lines.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertTrue(any(any(c in MARKS for c in r["text"]) for r in records))
        self.assertTrue(verify(out, self.alphabet)["ok"])

    def test_a_recorded_seed_reproduces_the_image(self):
        out = type(self).first
        record = json.loads((out / "lines.jsonl").read_text(encoding="utf-8").splitlines()[0])
        generate._init_worker(FontBank.load(), generate.Config(5, self.alphabet, "mix", 3, 10, 0.0), None, out)
        image, meta = generate.draw("line", record["text"], record["seed"])
        with Image.open(out / record["file"]) as saved:
            self.assertTrue(np.array_equal(np.asarray(saved), image))
        self.assertEqual(meta["text"], record["text"])
        self.assertEqual(len(meta["boxes"]), len(record["words"]))

    def test_output_folder_is_never_clobbered(self):
        out = self.run_("guard", workers=1)
        with self.assertRaises(SystemExit):
            generate.main(["--out", str(out), "--num-words", "1", "--seed", "9", *self.small])
        (out / "precious.txt").write_text("keep me")
        with self.assertRaises(SystemExit):
            generate.main(["--out", str(out), "--num-words", "1", "--seed", "9", "--clean", *self.small])
        self.assertEqual((out / "precious.txt").read_text(), "keep me")
        (out / "precious.txt").unlink()
        generate.main(["--out", str(out), "--num-words", "4", "--seed", "9", "--clean", *self.small])
        self.assertEqual(len(list((out / "words").glob("*.png"))), 4)

    def test_inspect_rejects_blank_clipped_and_dense_ink(self):
        blank = np.zeros((48, 200), np.float32)
        self.assertFalse(generate.inspect(blank)[0])
        inside = np.pad(np.ones((46, 50), np.float32), ((1, 1), (60, 60)))
        self.assertTrue(generate.inspect(inside)[0])
        self.assertFalse(generate.inspect(np.pad(np.ones((47, 50), np.float32), ((0, 1), (60, 60))))[0])   # touches row 0
        self.assertFalse(generate.inspect(np.pad(np.ones((46, 50), np.float32), ((1, 1), (0, 60))))[0])    # touches col 0
        self.assertFalse(generate.inspect(np.ones((48, 200), np.float32))[0])                                # not text
        self.assertEqual(generate.sample_seed(1, "word", 3), generate.sample_seed(1, "word", 3))
        self.assertNotEqual(generate.sample_seed(1, "word", 3), generate.sample_seed(1, "line", 3))
        self.assertNotEqual(generate.sample_seed(1, "word", 3), generate.sample_seed(1, "word", 3, 1))

    def test_verify_catches_a_broken_set(self):
        out = self.run_("broken", workers=1)
        (out / "words" / "w_000000.png").unlink()
        (out / "lines" / "l_000000.png").write_bytes((out / "lines" / "l_000001.png").read_bytes())
        rows = (out / "labels.tsv").read_text(encoding="utf-8").splitlines()
        name, text = rows[2].split("\t", 1)
        (out / "labels.tsv").write_text("\n".join([*rows[:2], f"{name}\t{text}‌", *rows[3:]]) + "\n", encoding="utf-8")
        report = verify(out)
        self.assertFalse(report["ok"])
        joined = " ".join(report["problems"])
        self.assertIn("missing", joined)
        self.assertIn("does not match", joined)
        self.assertIn("identical", joined)


if __name__ == "__main__":
    unittest.main()
