"""Build a word-level ARPA language model on visual-order Persian text for CTC beam search.

The reader outputs visual order (left-to-right).  A line's logical text is converted with visual_label; its
words are then scored left-to-right.  The LM is a smoothed trigram over those visual words, written as ARPA so
KenLM/pyctcdecode can load it without the external lmplz binary.
"""
from __future__ import annotations
import argparse, json, math, random, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ketab_ocr.bidi import visual_label

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT/'models/handwriting/word3.arpa'))
    ap.add_argument('--order', type=int, default=3)
    ap.add_argument('--max-words', type=int, default=400000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--alphabet', default=str(ROOT/'models/coreml/v9_alphabet.json'))
    args = ap.parse_args()
    alphabet = set(json.loads(Path(args.alphabet).read_text(encoding='utf-8'))) | {' '}
    sources = [ROOT/'data/prepared/mphd/train.tsv', ROOT/'data/prepared/mr3z4_lines/train.tsv',
               ROOT/'data/prepared/dastkhat_crop/train.tsv', ROOT/'data/poh_rendered/train.tsv',
               ROOT/'data/synth_v3/labels.tsv']
    rng = random.Random(args.seed)
    lines = []
    total = 0
    for path in sources:
        if not path.is_file(): continue
        rows = []
        for line in path.read_text(encoding='utf-8').splitlines():
            if '\t' in line:
                rows.append(line.split('\t', 1)[1].strip())
        rng.shuffle(rows)
        for text in rows:
            visual = ''.join(ch if ch in alphabet else ' ' for ch in visual_label(text, base=1))
            words = visual.split()
            if not words: continue
            lines.append(tuple(words)); total += len(words)
            if total >= args.max_words: break
        if total >= args.max_words: break
    import json as _json
    _pt = ROOT / 'data/poh_text/labels.jsonl'
    if _pt.is_file():
        for _line in _pt.read_text(encoding='utf-8').splitlines():
            _r = _json.loads(_line)
            if _r.get('split') not in ('train', 'val'): continue
            visual = ''.join(ch if ch in alphabet else ' ' for ch in visual_label(_r['label'], base=1))
            words = tuple(visual.split())
            if words:
                lines.append(words); total += len(words)
    print('corpus', len(lines), 'lines', total, 'words')
    order = args.order
    counts = [Counter() for _ in range(order + 1)]
    for words in lines:
        seq = ('<s>',) + words + ('</s>',)
        for n in range(1, order + 1):
            for i in range(len(seq) - n + 1):
                counts[n][seq[i:i+n]] += 1
    for special in ('<s>', '</s>', '<unk>'):
        counts[1][(special,)] += 1
    for n in range(1, order + 1):
        print(n, 'grams', len(counts[n]))
    total_tokens = sum(counts[1].values())
    D = 0.4
    bo = math.log10(D)
    def logp(n, gram):
        h, w = gram[:-1], gram[-1]
        if n == 1:
            c = counts[1].get((w,), 0) + 0.1
            return math.log10(c / (total_tokens + 0.1 * len(counts[1])))
        hc = counts[n-1].get(h, 0); c = counts[n].get(gram, 0)
        if hc == 0 or c == 0:
            return logp(n-1, gram[1:]) + bo
        return math.log10(max(c - D, 0.0) / hc + (D / hc) * (10 ** logp(n-1, gram[1:])))
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', encoding='utf-8') as f:
        f.write('\\data\\\n')
        for n in range(1, order + 1): f.write(f'ngram {n}={len(counts[n])}\n')
        for n in range(1, order + 1):
            f.write(f'\n\\{n}-grams:\n')
            for gram, _ in counts[n].most_common():
                tokens = ' '.join(gram)
                if n < order: f.write(f'{logp(n, gram):.7f}\t{tokens}\t{bo:.7f}\n')
                else: f.write(f'{logp(n, gram):.7f}\t{tokens}\n')
        f.write('\n\\end\\\n')
    print('wrote', out, round(out.stat().st_size/1e6, 1), 'MB')
if __name__ == '__main__': main()
