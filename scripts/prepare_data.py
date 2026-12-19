"""Prepare the real Persian handwriting datasets for HTR training.

    .venv/bin/python scripts/prepare_data.py [--limit N] [--workers N] [--datasets mphd mr3z4 dastkhat]

Every dataset becomes one or two tables under `data/prepared/<table>/`: `<split>.tsv` with
`image_path<TAB>text` per row (paths relative to the project root) and, where images are cut or copied, a
folder per split next to it. `data/prepared/summary.json` holds the counts and the character coverage of
every table. Progress goes to stdout and to `reports/prepare_run.log`."""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from htr import dastkhat, mphd, mr3z4  # noqa: E402
from htr.runlog import RunLog  # noqa: E402
from htr.split import SPLITS  # noqa: E402
from htr.summary import char_stats, load_alphabet  # noqa: E402
from htr.tsv import clear_table, read_tsv, write_tsv  # noqa: E402

STAGES = {"mphd": mphd.prepare, "mr3z4": mr3z4.prepare, "dastkhat": dastkhat.prepare}
# Tables a stage writes. Clear them before the stage runs, not after: the crops are part of its output.
TABLES = {"mphd": ("mphd",), "mr3z4": ("mr3z4_words", "mr3z4_lines"), "dastkhat": ("dastkhat",)}
SAMPLE_ROWS = 3  # rows printed per table and split at the end of a run


def main(argv=None) -> None:
    args = parse_args(argv)
    log = RunLog(Path(args.log))
    data_dir = Path(args.data_dir).resolve()
    out_dir = data_dir / "prepared"
    alphabet = load_alphabet(Path(args.alphabet))
    log(f"preparing {', '.join(args.datasets)}: data in {data_dir}, limit {args.limit or 'none'}, {args.workers} workers")

    summary = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "limit": args.limit,
        "paths_relative_to": "the project root (the parent of --data-dir)",
        "normalization": "NFC, Arabic yeh/kaf to Persian, control characters dropped, whitespace collapsed, ZWNJ kept",
        "alphabet": os.path.relpath(args.alphabet, ROOT),
        "datasets": {},
    }
    for name in args.datasets:
        log(f"== {name}")
        for table in TABLES[name]:
            clear_table(out_dir / table)
        for table, files, info in STAGES[name](data_dir, out_dir, args.limit, args.workers, log):
            for split in SPLITS:
                write_tsv(out_dir / table / f"{split}.tsv", files[split])
                info["splits"][split].update(char_stats(files[split], alphabet))
            check_table(out_dir / table, data_dir.parent, log)
            summary["datasets"][table] = info

    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for table, info in summary["datasets"].items():
        counts = ", ".join(f"{split} {info['splits'][split]['samples']}" for split in SPLITS)
        log(f"{table}: {counts}; summary {out_dir / 'summary.json'}")


def check_table(table_dir: Path, base: Path, log) -> None:
    """Read every TSV of a table back: each row two columns, every image where its path says. Then samples."""
    for split in SPLITS:
        rows = read_tsv(table_dir / f"{split}.tsv")
        missing = [image_path for image_path, _ in rows if not (base / image_path).is_file()]
        if missing:
            raise RuntimeError(f"{table_dir.name}/{split}.tsv: {len(missing)} images missing, e.g. {missing[:3]}")
        log(f"{table_dir.name}/{split}.tsv: {len(rows)} rows, 2 columns, all images present")
        for image_path, text in rows[:SAMPLE_ROWS]:
            log(f"    {image_path}\t{text}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Prepare the real handwriting datasets (MPHD, MR3z4, DastKhat).")
    parser.add_argument("--datasets", nargs="+", choices=list(STAGES), default=list(STAGES), help="which ones (default: all)")
    parser.add_argument("--limit", type=int, help="at most this many units per dataset: writers, pages, sentences")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="worker processes (default: one per CPU)")
    parser.add_argument("--data-dir", default=str(ROOT / "data"), help="folder holding mphd/, mr3z4/, dastkhat/; prepared/ goes inside it")
    parser.add_argument("--alphabet", default=str(ROOT / "models" / "coreml" / "v9_alphabet.json"), help="reader alphabet to measure coverage against")
    parser.add_argument("--log", default=str(ROOT / "reports" / "prepare_run.log"), help="progress log, appended to")
    return parser.parse_args(argv)


if __name__ == "__main__":
    main()
