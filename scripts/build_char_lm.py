"""Build a character n-gram KenLM/ARPA model on visual-order Persian text for CTC beam search.

The reader emits characters in visual (left-to-right) order, so the language model is trained on
`visual_label(logical_text, base=1)` rather than on logical reading order.  Only train splits are used.

    .venv/bin/python scripts/build_char_lm.py --out models/handwriting/char4.arpa --order 4
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ketab_ocr.bidi import visual_label  # noqa: E402


def texts_from_tsv(path: Path, limit: int | None = None):
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        _, _, text = line.partition("\t")
        if text.strip():
            yield text.strip()
        if limit and limit <= 0:
            break


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "models/handwriting/char4.arpa"))
    parser.add_argument("--order", type=int, default=4)
    parser.add_argument("--max-chars", type=int, default=2_500_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alphabet", default=str(ROOT / "models/coreml/v9_alphabet.json"))
    args = parser.parse_args()

    alphabet = set(json.loads(Path(args.alphabet).read_text(encoding="utf-8"))) | {" "}
    sources = [
        ROOT / "data/prepared/mphd/train.tsv",
        ROOT / "data/prepared/mr3z4_lines/train.tsv",
        ROOT / "data/prepared/dastkhat_crop/train.tsv",
        ROOT / "data/poh_rendered/train.tsv",
        ROOT / "data/synth_v3/labels.tsv",
    ]
    rng = random.Random(args.seed)
    lines: list[str] = []
    total = 0
    for path in sources:
        if not path.is_file():
            continue
        rows = list(texts_from_tsv(path))
        rng.shuffle(rows)
        for text in rows:
            visual = visual_label(text, base=1)
            visual = "".join(ch if ch in alphabet else " " for ch in visual)
            visual = " ".join(visual.split()).replace(" ", "▁")  # ARPA tokens cannot be a literal space
            if len(visual) < 2:
                continue
            lines.append("▁" + visual + "▁")  # sentence boundary
            total += len(visual) + 2
            if total >= args.max_chars:
                break
        if total >= args.max_chars:
            break
    print(f"corpus: {len(lines)} lines, {total} characters")

    counts = [Counter() for _ in range(args.order + 1)]
    for n in range(1, args.order + 1):
        c = counts[n]
        for line in lines:
            for i in range(len(line) - n + 1):
                c[line[i : i + n]] += 1
    for special in ("<s>", "</s>", "<unk>"):
        counts[1][special] += 1
    for n in range(1, args.order + 1):
        print(f"{n}-grams: {len(counts[n])}")

    total_chars = sum(counts[1].values())
    discount = 0.4
    backoff = math.log10(discount)

    def logp(n: int, gram: str) -> float:
        history, word = gram[:-1], gram[-1]
        if n == 1:
            c = counts[1].get(gram, 0) + 0.1
            return math.log10(c / (total_chars + 0.1 * len(alphabet)))
        hc = counts[n - 1].get(history, 0)
        c = counts[n].get(gram, 0)
        if hc == 0 or c == 0:
            return logp(n - 1, gram[1:]) + backoff
        # interpolated absolute discounting: seen n-gram + discounted mass to lower order
        return math.log10((max(c - discount, 0.0) / hc) + (discount / hc) * (10 ** logp(n - 1, gram[1:])))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        handle.write("\\data\\\n")
        for n in range(1, args.order + 1):
            handle.write(f"ngram {n}={len(counts[n])}\n")
        for n in range(1, args.order + 1):
            handle.write(f"\n\\{n}-grams:\n")
            for gram, _ in counts[n].most_common():
                # Backoff weight is only meaningful for n < order; a constant is fine for interpolated LM.
                tokens = gram if n == 1 else " ".join(gram)  # ARPA separates tokens by spaces
                if n < args.order:
                    handle.write(f"{logp(n, gram):.7f}\t{tokens}\t{backoff:.7f}\n")
                else:
                    handle.write(f"{logp(n, gram):.7f}\t{tokens}\n")
        handle.write("\n\\end\\\n")
    print("wrote", out, f"({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
