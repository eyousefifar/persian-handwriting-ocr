"""Train a small character-level causal Transformer LM on visual-order Persian text.

Used as a second-stage reranker for CTC beam hypotheses: the word KenLM (word3u) produces several beams,
and the neural LM scores their character sequences with broader context.
"""
from __future__ import annotations
import argparse, json, math, random, time
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]

class CharLM(nn.Module):
    def __init__(self, vocab_size, d=256, layers=6, heads=8, ff=1024, max_len=256, dropout=0.1):
        super().__init__()
        self.d = d; self.max_len = max_len
        self.tok = nn.Embedding(vocab_size, d)
        self.pos = nn.Embedding(max_len, d)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size)
    def forward(self, x):
        B, L = x.shape
        pos = torch.arange(L, device=x.device)[None]
        h = self.tok(x) + self.pos(pos)
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=x.device), diagonal=1)
        pad = x == 0
        h = self.enc(h, mask=causal, src_key_padding_mask=pad)
        return self.head(self.norm(h))
    def logprobs(self, x):
        return F.log_softmax(self.forward(x), dim=-1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(ROOT / "data/charlm/corpus2.txt"))
    ap.add_argument("--out", default=str(ROOT / "models/handwriting/charlm.pt"))
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--ff", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--val-frac", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed); torch.manual_seed(args.seed)
    alphabet = json.loads((ROOT / "models/coreml/v9_alphabet.json").read_text(encoding="utf-8"))
    vocab = alphabet + ["<bos>", "<eos>", "<pad>"]
    stoi = {c: i for i, c in enumerate(vocab)}; bos, eos, pad = stoi["<bos>"], stoi["<eos>"], stoi["<pad>"]
    lines = [l for l in Path(args.corpus).read_text(encoding="utf-8").splitlines() if l.strip()]
    random.shuffle(lines)
    nval = max(1, int(len(lines) * args.val_frac)); val, train = lines[:nval], lines[nval:]
    def encode(line):
        ids = [bos] + [stoi[c] for c in line if c in stoi][: args.max_len - 2] + [eos]
        return ids
    train_ids = [encode(l) for l in train]; val_ids = [encode(l) for l in val]
    train_ids.sort(key=len); val_ids.sort(key=len)
    def make_batches(ids, shuffle):
        batches = [ids[i : i + args.batch] for i in range(0, len(ids), args.batch)]
        if shuffle: random.shuffle(batches)
        return batches
    def collate(batch):
        L = max(len(x) for x in batch)
        x = torch.full((len(batch), L), pad, dtype=torch.long)
        for i, row in enumerate(batch): x[i, : len(row)] = torch.tensor(row)
        return x[:, :-1], x[:, 1:]
    cfg = {"d": args.d, "layers": args.layers, "heads": args.heads, "ff": args.ff,
           "max_len": args.max_len, "dropout": args.dropout}
    model = CharLM(len(vocab), **cfg).cuda()
    print(f"charlm {sum(p.numel() for p in model.parameters())/1e6:.2f}M params d={args.d} layers={args.layers} "
          f"ff={args.ff} train lines {len(train_ids)} val lines {len(val_ids)}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=True)
    total_steps = args.epochs * len(make_batches(train_ids, False)); warm = max(1, int(0.05 * total_steps))
    def lr_at(step):
        if step < warm: return (step + 1) / warm
        p = (step - warm) / max(1, total_steps - warm); return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    step = 0; best = 1e9
    for epoch in range(1, args.epochs + 1):
        model.train(); t = time.time(); total = 0.0; nb = 0
        for batch in make_batches(train_ids, True):
            x, y = collate(batch); x = x.cuda(); y = y.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x); loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1), ignore_index=pad)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            total += loss.item(); nb += 1; step += 1
            if nb % 200 == 0: print(f"epoch {epoch} step {nb}/{len(train_ids)//args.batch} loss {total/nb:.3f} lr {sched.get_last_lr()[0]:.2e} {time.time()-t:.0f}s", flush=True)
        model.eval(); vloss = 0.0; vn = 0
        with torch.no_grad():
            for batch in make_batches(val_ids, False):
                x, y = collate(batch); x = x.cuda(); y = y.cuda()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x); loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1), ignore_index=pad)
                vloss += loss.item(); vn += 1
        vloss /= max(1, vn); print(f"epoch {epoch}: train {total/max(1,nb):.3f} val {vloss:.3f} ppl {math.exp(min(20,vloss)):.2f} {time.time()-t:.0f}s", flush=True)
        if vloss < best:
            best = vloss
            torch.save({"model": model.state_dict(), "vocab": vocab, "config": cfg, "val_loss": vloss}, args.out)
            print("saved", args.out, flush=True)

if __name__ == "__main__":
    main()
