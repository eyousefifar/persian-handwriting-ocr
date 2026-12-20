"""Check the native decoder against what it replaces: its LM against KenLM, its search against pyctcdecode.

    .venv/bin/python -m fastdecode.validate [--lines 600]
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import kenlm
from pyctcdecode import build_ctcdecoder

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastdecode import bench  # noqa: E402
from fastdecode.native import NativeDecoder, NativeLM  # noqa: E402
from ketab_ocr.bidi import visual_label  # noqa: E402
from trainer.model import load_reader  # noqa: E402

WEIGHTS = ROOT / "models/handwriting/ketab-htr-v7.safetensors"
ARPA = ROOT / "models/handwriting/word3u.arpa"
SETTINGS = ((50, -10.0, -5.0), (20, -10.0, -5.0), (8, -6.0, -3.0), (5, -4.0, -2.0))


def lm_check(lm: NativeLM, ken, alphabet: set[str], lines: int) -> None:
    """Score real lines, random word sequences and sequences with unknown words both ways."""
    arpa = ARPA.read_text(encoding="utf-8")
    vocab = [row.split("\t")[1] for row in arpa.split("\\1-grams:")[1].split("\\2-grams:")[0].splitlines() if "\t" in row]
    vocab = [w for w in vocab if w not in ("<s>", "</s>", "<unk>")]
    rng, sequences = random.Random(0), []
    for group in bench.load_sets():
        for sample in group.samples[:lines]:
            visual = "".join(ch if ch in alphabet else " " for ch in visual_label(sample.text, base=1))
            sequences.extend([" ".join(visual.split()), " ".join(rng.sample(vocab, rng.randint(1, 6)) + visual.split())])
    sequences += [" ".join(rng.choice(vocab) for _ in range(rng.randint(0, 12))) for _ in range(3000)]
    sequences += [" ".join((rng.choice(vocab) + "x") if rng.random() < 0.3 else rng.choice(vocab) for _ in range(rng.randint(1, 10)))
                 for _ in range(3000)]
    worst = max(abs(lm.score(text, bos=True, eos=True) - ken.score(text, bos=True, eos=True)) for text in sequences)
    print(f"LM: {len(sequences)} sequences, largest |fastdecode - kenlm| = {worst:.2e} log10")


def search_check(lm: NativeLM, lines: int) -> None:
    reader = load_reader(WEIGHTS)
    labels = [""] + list(reader.alphabet)
    decoder = build_ctcdecoder(labels, str(ARPA), alpha=0.5, beta=4.0, unk_score_offset=-1.0)
    native = NativeDecoder(lm, labels)
    for group in bench.load_sets():
        pieces = bench.posteriors(reader, group)[:lines]
        for beam, prune, min_logp in SETTINGS:
            reference = decoder.decode_batch(None, pieces, beam_width=beam, beam_prune_logp=prune, token_min_logp=min_logp)
            mine = [" ".join(t.split()) for t in native.decode(pieces, beam_width=beam, beam_prune_logp=prune, token_min_logp=min_logp)]
            same = sum(a == b for a, b in zip(reference, mine))
            print(f"search {group.name:<12} beam={beam:<3} prune={prune:<5} min_logp={min_logp:<4}: {same}/{len(pieces)} identical")
            if beam == 50:
                for a, b in zip(reference, mine):
                    if a != b:
                        print(f"   pyctcdecode: {a[:50]!r}\n   fastdecode:  {b[:50]!r}")
    native.close()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lines", type=int, default=600, help="lines per subset for the comparisons")
    args = parser.parse_args(argv)
    lm = NativeLM(ARPA)
    lm_check(lm, kenlm.Model(str(ARPA)), set(load_reader(WEIGHTS).alphabet) | {" "}, args.lines)
    search_check(lm, args.lines)
    lm.close()


if __name__ == "__main__":
    main()
