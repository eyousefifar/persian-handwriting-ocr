"""Build visual-order Persian character-LM corpus from local labels + Persian Wikipedia."""
from __future__ import annotations
import argparse, json, random, sys
from pathlib import Path
import pyarrow.parquet as pq
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from ketab_ocr.bidi import visual_label

def make_cleaner():
    alphabet = set(json.loads((ROOT / "models/coreml/v9_alphabet.json").read_text(encoding="utf-8")))
    def clean(t):
        v = visual_label(t, base=1)
        v = "".join(ch if ch in alphabet else " " for ch in v)
        return " ".join(v.split())
    return clean

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data/charlm/corpus3.txt"))
    ap.add_argument("--wiki-dir", default=str(ROOT / "data/wikipedia_fa/20231101.fa"))
    ap.add_argument("--wiki-chars", type=int, default=40_000_000)
    ap.add_argument("--local-chars", type=int, default=8_000_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    clean = make_cleaner(); rng = random.Random(args.seed)
    lines = []; total = 0
    # local labeled data
    local = []
    for l in (ROOT / "data/poh_text_all/labels.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(l)
        if r["split"] in ("train", "val") and r["align_cost"] <= 0.75:
            v = clean(r["label"])
            if len(v) >= 3: local.append(v)
    for path, limit in [("data/prepared/mphd/train.tsv", None), ("data/poh_rendered/train.tsv", None),
                        ("data/prepared/mr3z4_lines/train.tsv", None), ("data/prepared/dastkhat_crop/train.tsv", None),
                        ("data/synth_v3/labels.tsv", 40000)]:
        rows = (ROOT / path).read_text(encoding="utf-8").splitlines()
        for l in (rows[:limit] if limit else rows):
            p = l.split("\t")
            if len(p) < 2: continue
            v = clean(p[1])
            if len(v) >= 3: local.append(v)
    rng.shuffle(local)
    for v in local:
        if total >= args.local_chars: break
        lines.append(v); total += len(v) + 1
    print("local lines", len(lines), "chars", total, flush=True)
    # wikipedia shards in order, shuffled chunks per shard
    wiki = []; wtotal = 0
    for shard in sorted(Path(args.wiki_dir).glob("train-*.parquet")):
        pf = pq.ParquetFile(shard)
        for batch in pf.iter_batches(batch_size=2000, columns=["text"]):
            for text in batch.column(0).to_pylist():
                for para in (text or "").split("\n"):
                    para = para.strip()
                    if len(para) < 20: continue
                    for chunk in para.replace("۔", ".").split(". "):
                        v = clean(chunk)
                        if len(v) >= 20:
                            wiki.append(v); wtotal += len(v) + 1
            if wtotal >= args.wiki_chars * 1.5: break
        print("shard", shard.name, "wiki lines", len(wiki), "chars", wtotal, flush=True)
        if wtotal >= args.wiki_chars * 1.5: break
    rng.shuffle(wiki); wtake = []; wt = 0
    for v in wiki:
        if wt >= args.wiki_chars: break
        wtake.append(v); wt += len(v) + 1
    all_lines = lines + wtake; rng.shuffle(all_lines)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(all_lines), encoding="utf-8")
    print("wrote", out, "lines", len(all_lines), "chars", sum(len(x) + 1 for x in all_lines), flush=True)

if __name__ == "__main__":
    main()
