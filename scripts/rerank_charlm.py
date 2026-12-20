"""Rerank CTC beam+word-LM n-best hypotheses with the neural character LM.

Beams come from pyctcdecode (word3u word trigram); the neural char LM scores their visual-order character
sequences and the final score is `word_combined + gamma * char_lm_sum`.  Tune gamma on validation sets only.
"""
from __future__ import annotations
import argparse, json, sys, time, multiprocessing, re
from collections import defaultdict
from pathlib import Path
import torch, torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from pyctcdecode import build_ctcdecoder
from trainer.model import load_reader
from trainer.data import parse_source, read_tsv, evaluation_samples, evaluation_lines, LineOptions
from trainer.metrics import ErrorRates
from ketab_ocr.bidi import logical_from_visual
from scripts.train_charlm import CharLM

def load_charlm(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]; model = CharLM(len(ck["vocab"]), **cfg).to(device).eval()
    model.load_state_dict(ck["model"])
    return model, ck["vocab"]

def max_len_of(model):
    return getattr(model, "max_len", 192)

@torch.no_grad()
def score_texts(model, vocab, texts, device, batch=256, max_len=192, prefixes=None):
    """Sum log P(text | prefix) over each text's characters (including <eos>).

    When `prefixes` is given, each text is conditioned on its own prefix (visual-order text of the previous
    line of the document); only the text's own characters are scored, not the prefix."""
    stoi = {c: i for i, c in enumerate(vocab)}; bos, eos, pad = stoi["<bos>"], stoi["<eos>"], stoi["<pad>"]
    out = []
    for start in range(0, len(texts), batch):
        chunk = texts[start:start+batch]
        prefs = prefixes[start:start+batch] if prefixes is not None else [""] * len(chunk)
        ids_list, masks = [], []
        for t, pref in zip(chunk, prefs):
            pids = [stoi.get(c, stoi.get(" ", 0)) for c in pref][-(max_len - 2):] if pref else []
            tids = [stoi.get(c, stoi.get(" ", 0)) for c in t]
            room = max_len - 2 - len(tids)
            if room < 0:
                tids = tids[: max_len - 2]; room = 0
            pids = pids[-room:] if room > 0 else []
            ids = [bos] + pids + tids + [eos]
            # target j predicts ids[j + 1]; prefix targets are positions < len(pids)
            mask = [1] * len(ids)
            for j in range(1 + len(pids)):
                mask[j] = 0
            ids_list.append(ids); masks.append(mask)
        L = max(len(x) for x in ids_list); x = torch.full((len(ids_list), L), pad, dtype=torch.long)
        m = torch.zeros((len(ids_list), L - 1), dtype=torch.float32)
        for i, (row, mask) in enumerate(zip(ids_list, masks)):
            x[i, : len(row)] = torch.tensor(row)
            m[i, : len(mask) - 1] = torch.tensor(mask[1:], dtype=torch.float32)
        x = x.to(device); m = m.to(device)
        logits = model(x[:, :-1]); lp = F.log_softmax(logits.float(), dim=-1)
        target = x[:, 1:]
        mask = (target != pad).float() * m
        safe = target.masked_fill(target == pad, 0)
        lsum = lp.gather(-1, safe.unsqueeze(-1)).squeeze(-1) * mask
        out += lsum.sum(1).cpu().tolist()
    return out

def doc_key(path):
    return re.sub(r"_l\d+$", "", Path(str(path)).stem)

def line_index(path):
    m = re.search(r"_l(\d+)$", Path(str(path)).stem)
    return int(m.group(1)) if m else 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "models/handwriting/ketab-htr-v7.safetensors"))
    ap.add_argument("--data", action="append", required=True)
    ap.add_argument("--lm", default=str(ROOT / "models/handwriting/word3u.arpa"))
    ap.add_argument("--charlm", default=str(ROOT / "models/handwriting/charlm.pt"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--alpha", type=float, default=0.5); ap.add_argument("--beta", type=float, default=4.0)
    ap.add_argument("--beam-width", type=int, default=50)
    ap.add_argument("--gammas", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.2, 0.3, 0.5])
    ap.add_argument("--top-beams", type=int, default=30)
    ap.add_argument("--decode-workers", type=int, default=0)
    ap.add_argument("--context", choices=["none", "prev"], default="none",
                    help="prev: condition each line on the first-pass decoded text of the previous line of its document")
    ap.add_argument("--context-chars", type=int, default=100)
    ap.add_argument("--dump", type=str, help="write source/path/reference/hypothesis TSV for the last gamma")
    ap.add_argument("--json", type=str, help="write the metrics JSON for the last gamma")
    args = ap.parse_args(); device = torch.device("cuda")
    reader = load_reader(args.weights); reader.model.to(device).eval()
    cm, vocab = load_charlm(args.charlm, device)
    samples = []
    for spec in args.data:
        s = parse_source(spec); samples += evaluation_samples(read_tsv(s.tsv)[: args.limit], reader.line_height, s.name)
    loader = evaluation_lines(samples, LineOptions(reader.line_height, 65536, 0, crop=False))
    dec = build_ctcdecoder([""] + list(reader.alphabet), args.lm, alpha=args.alpha, beta=args.beta, unk_score_offset=-1.0)
    # first pass: beams per line
    all_beams = []
    pool = multiprocessing.get_context("fork").Pool(args.decode_workers) if args.decode_workers > 0 else None
    with torch.no_grad():
        for x, w, batch in loader.loader:
            lp, ln = reader.model(x.to(device), w.to(device)); lp = lp.float().cpu().numpy(); ln = ln.cpu().numpy()
            pieces = [lp[i, : int(ln[i])] for i in range(len(batch))]
            if pool is None:
                batches_beams = [dec.decode_beams(p, beam_width=args.beam_width, beam_prune_logp=-10.0, token_min_logp=-5.0) for p in pieces]
                combined = 4
            else:
                batches_beams = dec.decode_beams_batch(pool, pieces, beam_width=args.beam_width, beam_prune_logp=-10.0, token_min_logp=-5.0)
                combined = 3
            for s, beams in zip(batch, batches_beams):
                beams = beams[: args.top_beams]
                all_beams.append((s, [(b[0], float(b[combined])) for b in beams]))
    if pool is not None:
        pool.close(); pool.join()
    texts = [t for _, bs in all_beams for t, _ in bs]
    ml = max_len_of(cm)
    scores = score_texts(cm, vocab, texts, device, max_len=ml)
    k = 0; lm = []
    for _, bs in all_beams:
        lm.append(scores[k:k+len(bs)]); k += len(bs)
    prefixes = None
    if args.context == "prev":
        # First-pass (word-LM) best text of the previous line in the same document, top to bottom.
        docs = defaultdict(list)
        for idx, (s, bs) in enumerate(all_beams):
            docs[doc_key(s.path)].append(idx)
        prefixes = [""] * len(all_beams)
        for d, idxs in docs.items():
            idxs.sort(key=lambda i: line_index(all_beams[i][0].path))
            prev = ""
            for i in idxs:
                text_s = all_beams[i][0].text
                prefixes[i] = prev[-args.context_chars :] if prev else ""
                vis = all_beams[i][1][0][0].strip() if all_beams[i][1] else ""
                prev = (prev + " " + vis).strip() if prev else vis
        beam_prefixes = [prefixes[i] for i, (s, bs) in enumerate(all_beams) for _ in bs]
        ctx_scores = score_texts(cm, vocab, texts, device, max_len=ml, prefixes=beam_prefixes)
        k2 = 0; lm_ctx = []
        for _, bs in all_beams:
            lm_ctx.append(ctx_scores[k2:k2+len(bs)]); k2 += len(bs)
        lm = lm_ctx
    records = []
    for gamma in args.gammas:
        rates = ErrorRates(); records = []
        for (s, bs), ls in zip(all_beams, lm):
            if not bs: continue
            best = max(range(len(bs)), key=lambda j: bs[j][1] + gamma * ls[j])
            hyp = logical_from_visual(bs[best][0]).strip()
            rates.add(s.text, hyp, s.source)
            records.append((s.source, str(s.path), s.text, hyp))
        r = rates.rates(); print(f"gamma {gamma}: CER {100*r['cer']:.2f}% WER {100*r['wer']:.2f}% exact {100*r['sequence_accuracy']:.1f}%")
        for n, v in r["sources"].items(): print("  ", n, round(100*v["cer"], 2), round(100*v["wer"], 2))
        last_r = r
    if args.dump:
        Path(args.dump).write_text("".join("\t".join(x) + "\n" for x in records), encoding="utf-8")
    if args.json:
        Path(args.json).write_text(json.dumps(last_r, ensure_ascii=False, indent=1), encoding="utf-8")

if __name__ == "__main__":
    main()
