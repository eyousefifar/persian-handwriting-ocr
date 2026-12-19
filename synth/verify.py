"""Check a generated set and report what it holds.

    .venv/bin/python -m synth.verify synth/out/smoke
    .venv/bin/python -m synth.verify synth/out/smoke --alphabet models/coreml/v9_alphabet.json

Everything is cross-checked three ways: image files <-> labels.tsv <-> JSONL metadata. The exit status is 1
when anything is wrong, so it can gate a training run:

- every image has its row in labels.tsv and its record in <kind>.jsonl, and there are no stray images;
- labels are non-empty, NFC, single-spaced, identical in TSV and JSONL, and (with --alphabet) inside it;
- images are 8-bit grayscale, words 64 x (256 | 512), lines 48 x W, none blank, none with ink on the border,
  no two identical;
- character coverage per kind and against the alphabet.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

KINDS = {"word": ("words", 64, {256, 512}), "line": ("lines", 48, None)}
REQUIRED = ("id", "kind", "file", "text", "words", "source", "seed", "writer", "style", "font", "height", "width", "boxes")


def read_tsv(path: Path) -> list[tuple[str, str]]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        name, tab, text = line.partition("\t")
        if not tab or "\t" in text:
            raise ValueError(f"{path.name}:{number}: expected '<image><TAB><text>'")
        rows.append((name, text))
    return rows


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _kind_of(name: str) -> str:
    return "word" if name.startswith("words/") else "line"


def verify(root: str | Path, alphabet: set[str] | frozenset[str] | None = None) -> dict:
    """Every check on one generated folder; the report's "ok" is False when "problems" is not empty."""
    root, problems, report = Path(root), [], {"root": str(root), "words": {}, "lines": {}}
    if not (root / "labels.tsv").exists():
        return {"ok": False, "problems": [f"{root / 'labels.tsv'} is missing"], "root": str(root)}
    rows = read_tsv(root / "labels.tsv")
    by_kind: dict[str, list[tuple[str, str]]] = {"word": [], "line": []}
    for name, text in rows:
        kind = _kind_of(name)
        by_kind[kind].append((name, text))
        if text != unicodedata.normalize("NFC", text) or not text or text != text.strip() or "  " in text:
            problems.append(f"{name}: label is not a clean NFC single-spaced line: {text!r}")
        if alphabet and (outside := set(text) - set(alphabet)):
            problems.append(f"{name}: label uses characters outside the alphabet: {''.join(sorted(outside))!r}")
    characters: dict[str, Counter] = {}
    for kind, (folder, height, widths) in KINDS.items():
        samples, files = by_kind[kind], sorted(p.name for p in (root / folder).glob("*.png"))
        names = [name.rsplit("/", 1)[1] for name, _ in samples]
        if files != names:
            problems.append(f"{folder}: {len(files)} images but {len(names)} labels (missing "
                            f"{sorted(set(names) - set(files))[:3]}, stray {sorted(set(files) - set(names))[:3]})")
        if (root / f"{folder}.tsv").exists() and read_tsv(root / f"{folder}.tsv") != samples:
            problems.append(f"{folder}.tsv does not match labels.tsv")
        if (root / f"{folder}.jsonl").exists():
            records = read_jsonl(root / f"{folder}.jsonl")
            if [(r.get("file"), r.get("text")) for r in records] != samples:
                problems.append(f"{folder}.jsonl does not match labels.tsv")
            if missing := sorted({key for r in records for key in REQUIRED if key not in r}):
                problems.append(f"{folder}.jsonl lacks fields {missing}")
            if any(len(r.get("boxes", [])) != len(r.get("words", [])) for r in records):
                problems.append(f"{folder}.jsonl: word boxes do not match the words")
        else:
            problems.append(f"{folder}.jsonl is missing")
        sizes, widths_seen, digests, bytes_total = [], Counter(), Counter(), 0
        characters[kind] = Counter("".join("".join(text.split()) for _, text in samples))   # spaces are not characters
        for name, _ in samples:
            path = root / name
            if not path.exists():
                continue
            bytes_total += path.stat().st_size
            digests[hashlib.md5(path.read_bytes()).hexdigest()] += 1
            with Image.open(path) as image:
                if image.mode != "L":
                    problems.append(f"{name}: mode {image.mode}, expected L")
                gray = np.asarray(image.convert("L"))
            if gray.shape[0] != height or (widths and gray.shape[1] not in widths) or (not widths and gray.shape[1] % 8):
                problems.append(f"{name}: {gray.shape[1]}x{gray.shape[0]}, expected {' or '.join(map(str, sorted(widths))) if widths else 'multiple of 8'}x{height}")
            elif gray.std() < 4 or gray.min() >= 128 or np.median(gray) < 180:
                problems.append(f"{name}: blank or without contrast (min {gray.min()}, median {np.median(gray):.0f})")
            elif (gray[0] < 90).any() or (gray[-1] < 90).any() or (gray[:, 0] < 90).any() or (gray[:, -1] < 90).any():
                problems.append(f"{name}: ink touches the border")
            sizes.append(gray.shape[1])
            widths_seen[gray.shape[1]] += 1
        if duplicates := [d for d, n in digests.items() if n > 1]:
            problems.append(f"{folder}: {len(duplicates)} identical images")
        report[folder] = {"count": len(samples), "height": height, "width_min": min(sizes, default=0),
                          "width_max": max(sizes, default=0), "width_median": float(np.median(sizes)) if sizes else 0,
                          "widths": dict(sorted(widths_seen.items())), "bytes": bytes_total,
                          "distinct_words": len({t for _, t in samples}) if kind == "word" else None,
                          "words_per_line": dict(sorted(Counter(len(t.split()) for _, t in samples).items())) if kind == "line" else None,
                          "characters": len(characters[kind])}
    used = set().union(*characters.values()) if characters else set()
    report["characters"] = {"distinct": len(used), "per_kind": {k: len(c) for k, c in characters.items()}}
    report["alphabet"] = None
    if alphabet:
        seen = used & set(alphabet)
        report["alphabet"] = {"size": len(alphabet), "seen": len(seen),
                              "unseen": "".join(sorted(set(alphabet) - used)),
                              "outside": "".join(sorted(used - set(alphabet)))}
    report.update(ok=not problems, problems=problems)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, nargs="?", default=None, help="the generated folder")
    parser.add_argument("--alphabet", type=Path, help="the character set the labels must stay inside")
    args = parser.parse_args(argv)
    if args.root is None:
        parser.error("give the generated folder")
    from .text import load_alphabet

    report = verify(args.root, load_alphabet(args.alphabet) if args.alphabet else None)
    print(f"{report['root']}: {'OK' if report['ok'] else 'FAILED'}")
    for folder in ("words", "lines"):
        if report[folder].get("count"):
            info = report[folder]
            print(f"  {folder:5s} {info['count']:6d} images, {info['height']} x {info['width_min']}..{info['width_max']} px "
                  f"(median {info['width_median']:.0f}), {info['bytes'] / 1e6:.2f} MB, {info['characters']} distinct characters"
                  + (f", {info['distinct_words']} distinct words" if info.get("distinct_words") is not None else "")
                  + (f", words per line {info['words_per_line']}" if info.get("words_per_line") else ""))
    print(f"  characters: {report['characters']['distinct']} distinct "
          f"({', '.join(f'{k} {n}' for k, n in report['characters']['per_kind'].items())})")
    if report["alphabet"]:
        info = report["alphabet"]
        print(f"  alphabet: {info['seen']} of {info['size']} characters seen; unseen: {info['unseen']!r}; outside: {info['outside']!r}")
    for problem in report["problems"][:40]:
        print("  PROBLEM", problem)
    if len(report["problems"]) > 40:
        print(f"  ... and {len(report['problems']) - 40} more")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
