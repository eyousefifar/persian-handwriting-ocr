"""Build a larger word-level visual-order ARPA LM from local labels + Persian Wikipedia.

The existing `scripts/build_word_lm.py` trains a trigram only on the project labels (~444k words).  This script
adds Persian Wikipedia sentences (cleaned to the reader alphabet and visual order) and keeps domain n-grams from
the labels even when they are rare.  Pruning keeps the ARPA file loadable by KenLM / pyctcdecode / fastdecode.

    .venv/bin/python scripts/build_word_lm_large.py --out models/handwriting/word3_large.arpa \
        --wiki-chars 20000000 --local-weight 3 --vocab-size 100000 --min-count 2
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ketab_ocr.bidi import visual_label  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "models/handwriting/word3_large.arpa"))
    ap.add_argument("--wiki-dir", default=str(ROOT / "data/wikipedia_fa/20231101.fa"))
    ap.add_argument("--wiki-chars", type=int, default=20_000_000)
    ap.add_argument("--local-weight", type=int, default=3)
    ap.add_argument("--vocab-size", type=int, default=100_000)
    ap.add_argument("--min-count", type=int, default=2)
    ap.add_argument("--order", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    alphabet = set(json.loads((ROOT / "models/coreml/v9_alphabet.json").read_text(encoding="utf-8"))) | {" "}

    def clean(text: str) -> str:
        v = visual_label(text, base=1)
        v = "".join(ch if ch in alphabet else " " for ch in v)
        return " ".join(v.split())

    rng = random.Random(args.seed)
    local_lines: list[tuple[str, ...]] = []
    local_chars = 0
    sources = [ROOT / "data/prepared/mphd/train.tsv", ROOT / "data/prepared/mr3z4_lines/train.tsv",
               ROOT / "data/prepared/dastkhat_crop/train.tsv", ROOT / "data/poh_rendered/train.tsv",
               ROOT / "data/synth_v3/labels.tsv"]
    for path in sources:
        if not path.is_file():
            continue
        rows = [l.split("\t", 1)[1].strip() for l in path.read_text(encoding="utf-8").splitlines() if "\t" in l]
        if path.name == "labels.tsv":
            rng.shuffle(rows)
            rows = rows[:40000]
        for text in rows:
            v = clean(text)
            words = tuple(v.split())
            if words:
                local_lines.append(words); local_chars += len(v)
    pt = ROOT / "data/poh_text_all/labels.jsonl"
    if pt.is_file():
        for line in pt.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("split") not in ("train", "val"):
                continue
            v = clean(r["label"])
            words = tuple(v.split())
            if words:
                local_lines.append(words); local_chars += len(v)
    print(f"local lines {len(local_lines)} chars {local_chars}", flush=True)

    wiki: list[tuple[str, ...]] = []
    wchars = 0
    for shard in sorted(Path(args.wiki_dir).glob("train-*.parquet")):
        pf = pq.ParquetFile(shard)
        for batch in pf.iter_batches(batch_size=2000, columns=["text"]):
            for text in batch.column(0).to_pylist():
                for para in (text or "").split("\n"):
                    para = para.strip()
                    if len(para) < 20:
                        continue
                    for chunk in para.replace("۔", ".").split(". "):
                        v = clean(chunk)
                        words = tuple(v.split())
                        if words:
                            wiki.append(words); wchars += len(v) + 1
            if wchars >= args.wiki_chars * 1.3:
                break
        print(f"wiki {shard.name}: lines {len(wiki)} chars {wchars}", flush=True)
        if wchars >= args.wiki_chars * 1.3:
            break
    rng.shuffle(wiki)
    wiki_take, wc = [], 0
    for words in wiki:
        if wc >= args.wiki_chars:
            break
        wiki_take.append(words); wc += sum(map(len, words)) + len(words)
    print(f"wiki kept lines {len(wiki_take)}", flush=True)

    # vocabulary: every word of the labels (so the domain is never mapped to <unk>) + the most frequent wiki words
    local_uni, wiki_uni = collections.Counter(), collections.Counter()
    for words in local_lines:
        local_uni.update(words)
    for words in wiki_take:
        wiki_uni.update(words)
    vocab = set(local_uni)
    room = max(0, args.vocab_size - len(vocab))
    for w, _ in wiki_uni.most_common():
        if len(vocab) >= len(local_uni) + room:
            break
        vocab.add(w)
    print(f"vocab {len(vocab)} (local {len(local_uni)}, wiki {len(wiki_uni)} types)", flush=True)

    def canon(words):
        # keep only words in the vocabulary: rare wiki words are dropped rather than folded into <unk>, so <unk>
        # stays a rare token and pyctcdecode's OOV penalty keeps its meaning
        return tuple(w for w in words if w in vocab)

    def count_stream(stream, weight=1):
        c = [collections.Counter() for _ in range(args.order + 1)]
        for words in stream:
            kept = canon(words)
            if not kept:
                continue
            seq = ("<s>",) + kept + ("</s>",)
            for w in seq:
                c[1][(w,)] += weight
            for n in range(2, args.order + 1):
                for i in range(len(seq) - n + 1):
                    c[n][seq[i:i + n]] += weight
        return c

    print("counting local + wiki ...", flush=True)
    counts = count_stream(local_lines, args.local_weight)
    wc_counts = count_stream(wiki_take, 1)
    for n in range(1, args.order + 1):
        for gram, val in wc_counts[n].items():
            counts[n][gram] += val
    local_counts = count_stream(local_lines, 1)
    counts[1][("<unk>",)] = 1  # rare unseen-word token, kept low so OOV hypotheses are penalised
    for n in range(1, args.order + 1):
        print(n, "grams", len(counts[n]), flush=True)

    total_tokens = sum(counts[1].values())
    D = 0.4
    bo = math.log10(D)

    def logp(n, gram):
        h, w = gram[:-1], gram[-1]
        if n == 1:
            c = counts[1].get((w,), 0) + 0.1
            return math.log10(c / (total_tokens + 0.1 * len(counts[1])))
        hc = counts[n - 1].get(h, 0)
        c = counts[n].get(gram, 0)
        if hc == 0 or c == 0:
            return logp(n - 1, gram[1:]) + bo
        return math.log10(max(c - D, 0.0) / hc + (D / hc) * (10 ** logp(n - 1, gram[1:])))

    keep = [None, None, {}, {}]
    for n in range(2, args.order + 1):
        for gram, cnt in counts[n].items():
            if cnt >= args.min_count or local_counts[n].get(gram, 0) > 0:
                keep[n][gram] = cnt
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        f.write("\\data\\\n")
        f.write(f"ngram 1={len(counts[1])}\n")
        for n in range(2, args.order + 1):
            f.write(f"ngram {n}={len(keep[n])}\n")
        f.write("\n\\1-grams:\n")
        for gram, _ in counts[1].most_common():
            f.write(f"{logp(1, gram):.7f}\t{gram[0]}\t{bo:.7f}\n")
        for n in range(2, args.order + 1):
            f.write(f"\n\\{n}-grams:\n")
            for gram, _ in sorted(keep[n].items(), key=lambda kv: -kv[1]):
                f.write(f"{logp(n, gram):.7f}\t{' '.join(gram)}" + (f"\t{bo:.7f}\n" if n < args.order else "\n"))
        f.write("\n\\end\\\n")
    print(f"wrote {out} {out.stat().st_size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
