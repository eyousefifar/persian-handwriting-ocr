"""Evaluate document-context hotwords for CTC beam+LM decoding.

First pass decodes every line with the word LM.  Lines are grouped into documents (e.g. a POH Text writepad
parigroup or an MR3z4 page).  For the second pass each line is decoded again with hotwords taken from the other
lines of its document, so repeated names/words can help without using ground-truth text.
"""
from __future__ import annotations
import argparse, json, re, time
from collections import Counter, defaultdict
from pathlib import Path
import torch
from pyctcdecode import build_ctcdecoder

ROOT = Path(__file__).resolve().parents[1]
import sys; sys.path.insert(0, str(ROOT))
from trainer.model import load_reader  # noqa: E402
from trainer.data import parse_source, read_tsv, evaluation_samples, evaluation_lines, LineOptions  # noqa: E402
from trainer.metrics import ErrorRates  # noqa: E402
from ketab_ocr.bidi import logical_from_visual  # noqa: E402

def doc_id(path: str) -> str:
    stem = Path(path).stem
    return re.sub(r"_l\d+$", "", stem)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "models/handwriting/ketab-htr-v7.safetensors"))
    ap.add_argument("--data", action="append", required=True)
    ap.add_argument("--lm", default=str(ROOT / "models/handwriting/word3u.arpa"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=4.0)
    ap.add_argument("--beam-width", type=int, default=50)
    ap.add_argument("--weights-hot", type=float, nargs="+", default=[0.0, 2.0, 5.0, 10.0])
    args = ap.parse_args()
    reader = load_reader(args.weights); dev = torch.device("cuda"); reader.model.to(dev).eval()
    samples = []
    for spec in args.data:
        s = parse_source(spec); samples += evaluation_samples(read_tsv(s.tsv)[: args.limit], reader.line_height, s.name)
    loader = evaluation_lines(samples, LineOptions(reader.line_height, 65536, 0, crop=False))
    labels = [""] + list(reader.alphabet)
    dec = build_ctcdecoder(labels, args.lm, alpha=args.alpha, beta=args.beta, unk_score_offset=-1.0)
    # first pass: collect all logprobs and visual texts
    cache = []
    with torch.no_grad():
        for x, w, batch in loader.loader:
            lp, ln = reader.model(x.to(dev), w.to(dev)); lp = lp.float().cpu().numpy(); ln = ln.cpu().numpy()
            for i, s in enumerate(batch):
                p = lp[i, : int(ln[i])]
                vis = dec.decode(p, beam_width=args.beam_width, beam_prune_logp=-10.0, token_min_logp=-5.0)
                cache.append((s, p, vis))
    docs = defaultdict(list)
    for i, (s, p, vis) in enumerate(cache):
        docs[doc_id(str(s.path))].append((i, vis))
    # build hotword sets per document (leave-one-out) from first-pass visual words
    hot_for = {}
    for d, items in docs.items():
        for idx, vis in items:
            words = []
            for j, other in items:
                if j == idx: continue
                words += [w for w in other.split() if len(w) >= 2]
            hot_for[idx] = [w for w, _ in Counter(words).most_common(40)]
    for weight in args.weights_hot:
        rates = ErrorRates(); t = time.time()
        for i, (s, p, vis) in enumerate(cache):
            if weight > 0 and hot_for[i]:
                text_vis = dec.decode(p, beam_width=args.beam_width, beam_prune_logp=-10.0, token_min_logp=-5.0,
                                      hotwords=hot_for[i], hotword_weight=weight)
            else:
                text_vis = vis
            rates.add(s.text, logical_from_visual(text_vis).strip(), s.source)
        r = rates.rates(); print(f"weight {weight}: CER {100*r['cer']:.2f}% WER {100*r['wer']:.2f}% exact {100*r['sequence_accuracy']:.1f}% time {time.time()-t:.1f}s")
        for k, v in r["sources"].items(): print("  ", k, round(100*v["cer"], 2), round(100*v["wer"], 2))

if __name__ == "__main__":
    main()
