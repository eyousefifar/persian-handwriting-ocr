#!/usr/bin/env python3
"""Run OCR.space free cloud API (Engine 2 + Engine 3) on benchmark images."""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import IMAGES, append_metric, load_gt, save_output, score_text  # noqa: E402

API_URL = "https://api.ocr.space/parse/image"
# Free demo key; override with OCR_SPACE_API_KEY for higher limits
DEFAULT_KEY = os.environ.get("OCR_SPACE_API_KEY", "helloworld")


def _multipart_post(url: str, fields: dict[str, str], file_field: str, file_path: Path, timeout: int = 120) -> tuple[int, str]:
    """POST multipart/form-data without requests dependency."""
    boundary = f"----OCRBoundary{uuid.uuid4().hex}"
    body = bytearray()
    for name, value in fields.items():
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        body.extend(str(value).encode("utf-8"))
        body.extend(b"\r\n")
    mime = mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
    data = file_path.read_bytes()
    body.extend(f"--{boundary}\r\n".encode())
    body.extend(
        f'Content-Disposition: form-data; name="{file_field}"; filename="{file_path.name}"\r\n'.encode()
    )
    body.extend(f"Content-Type: {mime}\r\n\r\n".encode())
    body.extend(data)
    body.extend(b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode())
    req = Request(url, data=bytes(body), method="POST")
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    req.add_header("Content-Length", str(len(body)))
    try:
        with urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")
    except URLError as e:
        raise RuntimeError(f"URL error: {e}") from e


def call_ocr_space(img: Path, engine: int, language: str, api_key: str) -> dict:
    t0 = time.perf_counter()
    fields = {
        "apikey": api_key,
        "language": language,
        "OCREngine": str(engine),
        "isOverlayRequired": "false",
        "scale": "true",
        "detectOrientation": "true",
    }
    try:
        status, raw = _multipart_post(API_URL, fields, "file", img, timeout=120)
    except Exception as e:
        return {
            "ok": False,
            "seconds": round(time.perf_counter() - t0, 3),
            "error": str(e)[:500],
            "text": "",
        }
    seconds = round(time.perf_counter() - t0, 3)
    try:
        payload = json.loads(raw)
    except Exception:
        return {
            "ok": False,
            "seconds": seconds,
            "error": f"HTTP {status}: {raw[:500]}",
            "text": "",
        }
    if payload.get("IsErroredOnProcessing"):
        err = payload.get("ErrorMessage") or payload.get("ErrorDetails") or payload
        return {"ok": False, "seconds": seconds, "error": str(err)[:2000], "text": ""}
    parts = []
    for pr in payload.get("ParsedResults") or []:
        parts.append(pr.get("ParsedText") or "")
    text = "\n".join(parts).strip()
    return {"ok": True, "seconds": seconds, "error": None, "text": text, "raw_exit": payload}


def run_engine(engine_id: int, language: str, api_key: str, parallel: int = 1) -> None:
    label = f"ocrspace_e{engine_id}_{language}"
    print(f"=== {label} parallel={parallel} ===", flush=True)
    gt = load_gt()

    def one(img: Path):
        stem = img.stem
        # Free tier is rate-limited; small stagger if parallel
        result = call_ocr_space(img, engine_id, language, api_key)
        if not result["ok"]:
            row = {
                "engine": label,
                "image": img.name,
                "stem": stem,
                "status": "error",
                "device": "api",
                "seconds": result["seconds"],
                "error": result["error"],
            }
            append_metric(row)
            return f"{stem}: ERROR {result['error'][:120]}"
        text = result["text"]
        path = save_output(label, stem, text)
        sc = score_text(stem, text, gt)
        row = {
            "engine": label,
            "image": img.name,
            "stem": stem,
            "status": "ok",
            "device": "api",
            "seconds": result["seconds"],
            "output": str(path),
            "chars": len(text),
            **sc,
        }
        append_metric(row)
        return (
            f"{stem}: hits={sc['hit_count']}/{sc['needle_count']} "
            f"ratio={sc['hit_ratio']} t={result['seconds']}s chars={len(text)}"
        )

    if parallel <= 1:
        for img in IMAGES:
            print(f"  {one(img)}", flush=True)
            time.sleep(1.5)  # be kind to free tier
    else:
        with ThreadPoolExecutor(max_workers=parallel) as ex:
            futs = {ex.submit(one, img): img for img in IMAGES}
            for fut in as_completed(futs):
                print(f"  {fut.result()}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", type=int, default=0, help="1/2/3 or 0=both 2 and 3")
    ap.add_argument("--language", default="auto", help="auto, fas, ara, eng, ...")
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--key", default=DEFAULT_KEY)
    args = ap.parse_args()

    engines = [2, 3] if args.engine == 0 else [args.engine]
    for e in engines:
        run_engine(e, args.language, args.key, parallel=args.parallel)


if __name__ == "__main__":
    main()
