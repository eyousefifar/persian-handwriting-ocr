"""Font index for the synthetic generator.

Three steps:

1. :func:`index_fonts` walks the font folders and reads every ``.ttf`` / ``.otf`` with fontTools
   (names, weight, variable axes, license, cmap, empty outlines).
2. :func:`renderable` shapes every Persian character with HarfBuzz in all four joining forms and keeps the
   ones that actually produce ink. A cmap entry alone proves nothing: component-based fonts (Estedad,
   Noto Nastaliq Urdu, Gulzar) have *empty* glyphs behind many letters and draw them only through GSUB,
   and a font that misses a form would drop the character from the image while the label keeps it.
3. :func:`curate` turns the index into a short list of distinct, usable styles: full Persian coverage,
   no "Farsi digits" builds (they draw ``۱۲۳`` for the label ``123``), no "without Latin" builds, one face
   per weight, at most ``max_per_family`` faces per family so the many Vazirmatn / Mikhak files do not
   crowd out the other families.

    >>> bank = FontBank.load()                   # fonts/ and synth/fonts_extra/
    >>> bank.faces[0].key
    'vazirmatn-regular'
    >>> bool(bank.faces_for("کتاب‌ها ۱۴۰۴"))      # every face that can draw this text
    True
"""

from __future__ import annotations

import logging
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import uharfbuzz as hb
from fontTools.pens.boundsPen import BoundsPen
from fontTools.ttLib import TTFont

logging.getLogger("fontTools").setLevel(logging.ERROR)

ROOT = Path(__file__).resolve().parent.parent          # the workspace: holds fonts/, words/, data/
DEFAULT_ROOTS = (ROOT / "fonts", Path(__file__).resolve().parent / "fonts_extra")

ZWNJ = "\u200c"
# A font must draw all of these to be usable for Persian text.
REQUIRED_LETTERS = "اآبپتثجچحخدذرزژسشصضطظعغفقکگلمنوهیءئؤ"
REQUIRED_DIGITS = "۰۱۲۳۴۵۶۷۸۹0123456789"
REQUIRED_PUNCT = "،؛.:!؟«»()"
# Reported, not required.
OPTIONAL_LETTERS = "\u0623\u0625\u0629\u0649\u06C0\u0671\u06C1"                     # أ إ ة ى ۀ ٱ ھ
MARKS = "".join(map(chr, [*range(0x064B, 0x0656), 0x0658, 0x0670, *range(0x06D6, 0x06DD), *range(0x06DF, 0x06E9)]))
OPTIONAL_PUNCT = "\"'“”‘’…–—_؟[]{}*&@#+=٪%-/"
LATIN = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
PROBE_RANGES = ((0x0020, 0x024F), (0x0600, 0x08FF), (0x2000, 0x206F), (0xFB50, 0xFEFF))

# The order the user asked for; families missing from disk are reported, not invented.
CURATED_FAMILIES = (
    "Vazirmatn", "Mikhak", "Tanha", "Sahel", "Estedad", "Samim", "Shabnam", "Parastoo", "Gandom", "Lalezar",
    "IranNastaliq", "Noto Nastaliq Urdu", "Aref Ruqaa", "Gulzar", "Dastkhat",
)
# Tokens stripped to get the base family: "Vazirmatn RD" -> "Vazirmatn", "DastkhatRound" -> "Dastkhat".
VARIANT_TOKENS = ("RD", "UI", "DS1", "DS2", "FD", "NL", "WOL", "Round", "Dots", "Bar", "Diamond", "Mono", "Web")
INVISIBLE = frozenset(" \t\u200b\u200c\u200d\u2060\ufeff")          # never need a glyph


@dataclass(frozen=True)
class FontInfo:
    """One font file."""

    path: Path
    family: str                                   # name table family ("Vazirmatn RD")
    style: str                                    # name table subfamily ("SemiBold")
    weight: int                                   # OS/2 usWeightClass
    base_family: str                              # family without variant tokens ("Vazirmatn")
    variant: str                                  # the removed tokens ("RD"), "" for the main build
    category: str                                 # naskh | hand | nastaliq | ruqaa | display
    license: str
    chars: frozenset[str]                         # characters that leave ink in every joining form
    coverage: dict[str, object]
    axes: tuple[str, ...] = ()                    # variable axes
    farsi_digits: bool = False                    # ASCII digits are drawn as Persian digits

    @property
    def key(self) -> str:
        """Stable id for metadata: lowercase file name without extension."""
        return re.sub(r"[^a-z0-9]+", "-", self.path.stem.lower()).strip("-")

    def renders(self, text: str) -> bool:
        """Can this font draw every visible character of `text`?"""
        return not set(text) - INVISIBLE - self.chars


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKC", name).lower())


def _same_family(a: str, b: str) -> bool:
    a, b = _norm(a), _norm(b)
    return bool(a and b) and (a in b or b in a)


# --------------------------------------------------------------------------------------------
# 1-2. index + shaped coverage
# --------------------------------------------------------------------------------------------

def _outlined_glyphs(font: TTFont) -> frozenset[str]:
    """Glyph names with contours, read straight from the tables (zero-length glyf entry / empty charstring)."""
    if "loca" in font and "glyf" in font:
        loca, order = font["loca"], font.getGlyphOrder()
        return frozenset(name for i, name in enumerate(order) if loca[i + 1] - loca[i] > 0)
    for tag in ("CFF ", "CFF2"):
        if tag in font:
            charstrings = font[tag].cff.topDictIndex[0].CharStrings

            def outlined(name: str) -> bool:
                charstring = charstrings[name]
                return bool(charstring.bytecode if charstring.bytecode is not None else charstring.program)

            return frozenset(name for name in charstrings.keys() if outlined(name))
    return frozenset()


def _probe_tokens(code: int) -> list[str]:
    """Contexts in which `code` has to leave ink."""
    char = chr(code)
    if unicodedata.category(char) == "Mn":
        return [char, "ب" + char]                                  # alone, and on a letter
    if "ARABIC LETTER" in unicodedata.name(char, ""):
        return [char, char + "ا", "ب" + char, "ب" + char + "ب"]      # isolated, initial, final, medial
    return [char]


def renderable(path: Path, outlined: frozenset[str], glyph_order: list[str], cmap: dict[int, str]) -> frozenset[str]:
    """Code points of the cmap that leave ink in every joining form when shaped with HarfBuzz (RTL, fa)."""
    tokens = [(code, token) for code in sorted(cmap) if any(lo <= code <= hi for lo, hi in PROBE_RANGES)
              for token in _probe_tokens(code)]
    text = " ".join(token for _, token in tokens)
    buffer = hb.Buffer()
    buffer.add_str(text)
    buffer.guess_segment_properties()
    buffer.direction, buffer.script, buffer.language = "rtl", "Arab", "fa"
    buffer.cluster_level = hb.BufferClusterLevel.MONOTONE_CHARACTERS
    hb.shape(hb.Font(hb.Face(hb.Blob.from_file_path(str(path)))), buffer)
    # Ink per character. A glyph owns the characters from its cluster up to the next one, so a ligature
    # (lam-alef) counts as ink for every character it covers.
    ink: dict[int, bool] = defaultdict(bool)
    for info in buffer.glyph_infos:
        ink[info.cluster] |= glyph_order[info.codepoint] in outlined
    ink_at = [False] * (len(text) + 1)
    starts = sorted(ink) + [len(text)]
    for start, stop in zip(starts, starts[1:]):
        ink_at[start:stop] = [ink[start]] * (stop - start)
    ok, offset = set(), 0
    for code, token in tokens:
        if all(ink_at[offset:offset + len(token)]):                # the token starts at `offset`
            ok.add(chr(code))
        offset += len(token) + 1
    return frozenset(ok)


def _farsi_digits(font: TTFont, cmap: dict[int, str]) -> bool:
    """Do the ASCII digits share the Persian digits' outlines? (a "Farsi digits" build)"""
    glyphset = font.getGlyphSet()

    def bounds(name: str) -> tuple | None:
        pen = BoundsPen(glyphset)
        glyphset[name].draw(pen)
        return pen.bounds

    pairs = [(cmap[0x30 + d], cmap[0x6F0 + d]) for d in range(10) if 0x30 + d in cmap and 0x6F0 + d in cmap]
    return len(pairs) == 10 and all(bounds(a) is not None and bounds(a) == bounds(b) for a, b in pairs)


def coverage(chars: frozenset[str]) -> dict[str, object]:
    """Share of each character group the font can draw, the missing characters, and an overall verdict."""
    out: dict[str, object] = {}
    for name, group in (("letters", REQUIRED_LETTERS), ("digits", REQUIRED_DIGITS), ("punct", REQUIRED_PUNCT),
                        ("optional_letters", OPTIONAL_LETTERS), ("marks", MARKS), ("optional_punct", OPTIONAL_PUNCT),
                        ("latin", LATIN)):
        missing = "".join(c for c in dict.fromkeys(group) if c not in chars)
        out[name] = round(1.0 - len(missing) / len(set(group)), 3)
        out[name + "_missing"] = missing
    out["ok"] = not (out["letters_missing"] or out["digits_missing"] or out["punct_missing"])
    return out


def _license_tag(text: str) -> str:
    upper = text.upper()
    for needle, tag in (("OPEN FONT LICENSE", "OFL-1.1"), ("PUBLIC DOMAIN", "Public-domain"),
                        ("APACHE LICENSE", "Apache-2.0"), ("MIT LICENSE", "MIT")):
        if needle in upper:
            return tag
    return ""


def _license(font: TTFont, path: Path) -> str:
    """A short license tag read from the nearest license file, else from the font's own name records."""
    folder = path.parent
    for _ in range(6):
        for candidate in ("OFL.txt", "OFL-LICENSE.txt", "LICENSE", "LICENSE.txt", "LICENSE.md"):
            if (folder / candidate).exists():
                return _license_tag((folder / candidate).read_text(errors="ignore")[:4000]) or candidate
        if folder.parent == folder:
            break
        folder = folder.parent
    return _license_tag(" ".join((font["name"].getDebugName(i) or "") for i in (0, 13, 14))) or "unknown"


def _split_family(family: str) -> tuple[str, str]:
    """('Vazirmatn RD', 'Vazirmatn', 'RD'); ('DastkhatRound', 'Dastkhat', 'Round')."""
    variant, base = [], family
    for token in VARIANT_TOKENS:
        pattern = rf"(?<![A-Za-z]){token}(?![a-z])"
        if _norm(token) != _norm(family) and re.search(pattern, base):
            variant.append(token)
            base = re.sub(pattern, " ", base)
    return " ".join(base.split()).strip(" -_") or family, "".join(variant)


def _category(base_family: str) -> str:
    name = _norm(base_family)
    if "nastaliq" in name or "gulzar" in name:
        return "nastaliq"
    if "ruqaa" in name or "ruq3" in name:
        return "ruqaa"
    if "dastkhat" in name or "handwrit" in name:
        return "hand"
    if any(k in name for k in ("lalezar", "display", "maghrebi", "kufi", "thuluth", "tahriri")):
        return "display"
    return "naskh"


def read_font(path: Path) -> FontInfo | None:
    """Index one file; None (with a warning in the log) if it is not a readable font."""
    try:
        font = TTFont(path, lazy=True, fontNumber=0)
        names, cmap = font["name"], font.getBestCmap() or {}
        family = (names.getDebugName(16) or names.getDebugName(1) or path.stem).strip()
        style = (names.getDebugName(17) or names.getDebugName(2) or "").strip()
        weight = font["OS/2"].usWeightClass if "OS/2" in font else 400
        axes = tuple(axis.axisTag for axis in font["fvar"].axes) if "fvar" in font else ()
        outlined, order = _outlined_glyphs(font), font.getGlyphOrder()
        license_, farsi_digits = _license(font, path), _farsi_digits(font, cmap)
        font.close()
        chars = renderable(path, outlined, order, cmap)
    except Exception as error:  # a broken file must not stop the whole index
        logging.getLogger("synth.fonts").warning("skipping %s: %s", path, error)
        return None
    base, variant = _split_family(family)
    return FontInfo(
        path=path, family=family, style=style, weight=weight, base_family=base, variant=variant,
        category=_category(base), license=license_, chars=chars, coverage=coverage(chars), axes=axes,
        farsi_digits=farsi_digits,
    )


def index_fonts(roots=DEFAULT_ROOTS) -> list[FontInfo]:
    """Every readable font under `roots`, in path order."""
    fonts = []
    for root in roots:
        files = sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in {".ttf", ".otf"} and "raw" not in p.parts)
        fonts += [info for info in map(read_font, files) if info]
    return fonts


# --------------------------------------------------------------------------------------------
# 3. curate
# --------------------------------------------------------------------------------------------

def _drop_reason(info: FontInfo) -> str:
    cov = info.coverage
    if not cov["ok"]:
        missing = "".join(str(cov[k]) for k in ("letters_missing", "digits_missing", "punct_missing"))
        return f"missing {missing!r}"
    if info.farsi_digits or {"FD", "NL", "WOL"} & set(re.findall(r"[A-Z]+\d*", info.variant)):
        return "Farsi-digits / without-Latin build"
    if "UI" in info.variant:
        return "UI line-height build (same glyphs)"
    return ""


def _pick(faces: list[FontInfo], max_per_family: int) -> list[FontInfo]:
    """Spread one family's usable faces over weights: main build first, then each variant's Regular / Bold."""
    variants = ["", *sorted({f.variant for f in faces} - {""})]
    if not any(f.variant == "" for f in faces):
        variants.sort(key=lambda v: -sum(f.variant == v for f in faces))     # no main build: biggest build first
    main, others = variants[0], variants[1:]

    def nearest(variant: str, weight: int) -> FontInfo | None:
        pool = [f for f in faces if f.variant == variant]
        return min(pool, key=lambda f: (abs(f.weight - weight), f.weight, f.path.name)) if pool else None

    order = []
    for weights in ((400, 700, 300, 500), (900, 600), (100, 800, 200)):
        order += [nearest(main, w) for w in weights]
        if weights[0] in (400, 900):
            order += [nearest(v, w) for v in others for w in ((400,) if weights[0] == 400 else (700,))]
    picked: list[FontInfo] = []
    for info in order:
        if info and info not in picked:
            picked.append(info)
    return picked[:max_per_family]


def curate(index: list[FontInfo], max_per_family: int = 6, families=CURATED_FAMILIES) -> tuple[list[FontInfo], dict]:
    """Distinct usable faces in the order of `families` (unknown families last), plus a report per family.

    Variable fonts are skipped when a family ships static weights; a variable-only family keeps its default.
    """
    by_base: dict[str, list[FontInfo]] = defaultdict(list)
    for info in index:
        by_base[info.base_family].append(info)
    position = {name: i for i, name in enumerate(families)}

    def rank(base: str) -> tuple[int, str]:
        hits = [i for name, i in position.items() if _same_family(name, base)]
        return (min(hits) if hits else len(position), base)

    faces, report = [], {}
    for base in sorted(by_base, key=rank):
        statics, dropped = [], defaultdict(list)
        for info in sorted(by_base[base], key=lambda f: f.path):
            if info.axes:
                dropped["variable font (static weights used instead)"].append(info.key)
            elif reason := _drop_reason(info):
                dropped[reason].append(info.key)
            else:
                statics.append(info)
        if not statics and not any(_drop_reason(f) for f in by_base[base] if f.axes):
            statics = [f for f in by_base[base] if f.axes][:1]                # variable-only family
        kept = _pick(statics, max_per_family)
        if not kept and not dropped:
            dropped["no static build"] = [f.key for f in by_base[base]]
        report[base] = {"kept": [f.key for f in kept], "dropped": dict(dropped)}
        faces += kept
    for name in families:                                                      # say so when a family is not on disk
        if not any(_same_family(name, base) for base in by_base):
            report[name] = {"kept": [], "dropped": {"not found on disk": []}}
    return faces, report


def coverage_summary(faces: list[FontInfo]) -> dict[str, object]:
    """Per-group coverage of the curated set, and the characters none of the faces can draw."""
    union = frozenset().union(*(face.chars for face in faces))
    groups = {"letters": REQUIRED_LETTERS + OPTIONAL_LETTERS, "digits": REQUIRED_DIGITS,
              "punct": REQUIRED_PUNCT + OPTIONAL_PUNCT, "marks": MARKS, "latin": LATIN}
    return {
        "faces": len(faces),
        "families": len({f.base_family for f in faces}),
        "by_category": {c: sum(f.category == c for f in faces) for c in sorted({f.category for f in faces})},
        "undrawable": {name: "".join(c for c in dict.fromkeys(group) if c not in union)
                       for name, group in groups.items()},
    }


class FontBank:
    """The curated faces, with lookup by category and by the text they can render."""

    def __init__(self, faces: list[FontInfo], report: dict | None = None):
        self.faces = list(faces)
        self.report = report or {}
        self.by_key = {face.key: face for face in self.faces}
        if not self.faces:
            raise RuntimeError("no usable Persian font found; run `python -m synth.fetch_fonts` or check --fonts")

    @classmethod
    def load(cls, roots=DEFAULT_ROOTS, only: list[str] | None = None, max_per_family: int = 6) -> "FontBank":
        """Index + curate. `only` keeps just the named families (e.g. ["Vazirmatn", "Dastkhat"])."""
        index = index_fonts(roots)
        known = sorted({info.base_family for info in index})
        if only:
            unknown = [name for name in only if not any(_same_family(name, base) for base in known)]
            if unknown:
                raise SystemExit(f"--families: {unknown[0]!r} not found. Families on disk: {', '.join(known)}")
            index = [info for info in index if any(_same_family(name, info.base_family) for name in only)]
        return cls(*curate(index, max_per_family=max_per_family))

    def in_category(self, category: str) -> list[FontInfo]:
        return [face for face in self.faces if face.category == category]

    def faces_for(self, text: str) -> list[FontInfo]:
        """Faces able to draw `text`; empty when no curated face covers one of its characters."""
        return [face for face in self.faces if face.renders(text)]

    def drawable(self, text: str) -> bool:
        """Can at least one face draw `text`?"""
        return any(face.renders(text) for face in self.faces)
