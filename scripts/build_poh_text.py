"""Render POH-Db Text writepads into line images.

Text writepads contain a paragraph (10-30 words) in multiple written lines.  Writers write line by line: a new
line begins when the pen jumps to the right and down.  Strokes are segmented on that x-reset, rendered at 48 px,
and stored with the full ground-truth text; the exact line labels are recovered afterward by a joint word
alignment of HTR candidates to the ground-truth paragraph (`scripts/align_poh_text.py`).
"""
from __future__ import annotations
import argparse, glob, json, sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from render_poh import parse_ink, render  # noqa: E402
from htr.split import writer_splits  # noqa: E402
from PIL import Image  # noqa: E402

NS = "{http://www.w3.org/2003/InkML}"


def load_gt(root: Path) -> dict[str, str]:
    gt = {}
    for path in (root / "GroundTruths/Text").glob("*.xml"):
        try: tree = ET.parse(path)
        except Exception: continue
        for text in tree.getroot().iter("text"):
            content = text.find("content")
            if content is not None and text.attrib.get("id"):
                value = " ".join("".join(content.itertext()).split())
                if value: gt[text.attrib["id"]] = value
    return gt


def annotate(path: Path) -> dict:
    root = ET.parse(path).getroot(); meta = {}
    for el in root.iter():
        if el.tag.split("}")[-1] == "annotationXML":
            for ch in el: meta[ch.tag.split("}")[-1]] = (ch.text or "").strip()
    return meta


def segment(strokes):
    stats = []
    for s in strokes:
        a = np.array(s); stats.append((a[:,0].mean(), a[:,1].mean(), a[:,0].min(), a[:,0].max(), a[:,1].min(), a[:,1].max()))
    st = np.array(stats)
    if len(st) < 2: return [list(range(len(st)))]
    W = st[:,3].max() - st[:,2].min(); H = st[:,5].max() - st[:,4].min()
    lines, cur = [], [0]
    for i in range(1, len(st)):
        dx = st[i,0] - st[i-1,0]; dy = st[i,1] - st[i-1,1]
        if dx > 0.20 * W and dy > 0.015 * H:
            lines.append(cur); cur = [i]
        else:
            cur.append(i)
    lines.append(cur)
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data/pohdb"))
    ap.add_argument("--out", default=str(ROOT / "data/poh_text"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-lines", type=int, default=8)
    args = ap.parse_args()
    root = Path(args.root); out = Path(args.out)
    gt = load_gt(root)
    files = sorted((root / "Writepads/Text").glob("*.inkml"))
    if args.limit: files = files[:args.limit]
    writer_of = {}
    records = []
    for path in files:
        try:
            meta = annotate(path); strokes = parse_ink(path)[1]
        except Exception:
            continue
        text = gt.get(meta.get("truthId", ""))
        if not text or not strokes: continue
        groups = segment(strokes)
        if not groups or len(groups) > args.max_lines: continue
        writer = meta.get("writerId", "unknown")
        writer_of[path.stem] = writer
        images = []
        for g in groups:
            image = render([strokes[i] for i in g])
            if image is None: break
            images.append(image)
        else:
            for index, image in enumerate(images):
                name = f"{path.stem}_l{index:02d}.png"
                target = out / "lines" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(image).save(target)
                records.append({"id": name[:-4], "image": str(target.relative_to(ROOT)), "writepad": path.stem,
                                "writer": writer, "line_index": index, "line_count": len(images), "gt": text})
    # writer split
    splits = writer_splits(sorted({r["writer"] for r in records}))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "meta.jsonl").open("w", encoding="utf-8") as f, (out / "all.tsv").open("w", encoding="utf-8") as t:
        for r in records:
            r["split"] = splits.get(r["writer"], "train")
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            t.write(f"{r['image']}\t{r['gt']}\n")
    from collections import Counter
    print("writepads", len(writer_of), "lines", len(records), "splits", Counter(r["split"] for r in records))


if __name__ == "__main__":
    main()
