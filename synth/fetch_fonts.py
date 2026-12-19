"""Fetch the font families that ``fonts/`` does not actually contain into ``synth/fonts_extra/``.

``fonts/raw/{Aref_Ruqaa,Estedad-v10.0,Lalezar,gandom-font-v1.0.0,parastoo-font-v1.0.0}.zip`` are GitHub
"Page not found" HTML pages saved under a ``.zip`` name, so those families were never unpacked, and the
Dastkhat font is not in ``fonts/`` at all. This script downloads them from their upstream repositories
(all OFL-1.1), pinned to a commit, and verifies every file parses as a font.

    .venv/bin/python -m synth.fetch_fonts            # downloads what is missing, keeps the rest

Existing files are kept, so the script is idempotent. ``fonts_extra/SOURCES.json`` records where each
file came from.
"""

from __future__ import annotations

import io
import json
import urllib.request
from pathlib import Path

from fontTools.ttLib import TTFont

DEST = Path(__file__).resolve().parent / "fonts_extra"
RAWHUB = "https://raw.githubusercontent.com"
NINE = ("Thin", "ExtraLight", "Light", "Regular", "Medium", "SemiBold", "Bold", "ExtraBold", "Black")
FIVE = ("Light", "Regular", "Medium", "SemiBold", "Bold")

# family -> (repository, commit, license file inside the repository)
REPOSITORIES = {
    "ArefRuqaa": ("google/fonts", "0971bed9ebd93c249db44ee5a31ec097da47fe24", "ofl/arefruqaa/OFL.txt"),
    "Lalezar": ("google/fonts", "0971bed9ebd93c249db44ee5a31ec097da47fe24", "ofl/lalezar/OFL.txt"),
    "Estedad": ("aminabedi68/Estedad", "cec98500d306944a613b4622f2f8cc126be6c864", "OFL.txt"),
    "Gandom": ("rastikerdar/gandom-font", "71fefea52f5b90616d227ff5c084b34c0e8c5c65", "LICENSE"),
    "Parastoo": ("rastikerdar/parastoo-font", "ab17e3b12fe84456c93e2d66e3e28231ae40c2de", "LICENSE"),
    "Dastkhat": ("dastyar-io/dastkhat-font", "19f4a12b56a89567b07e02500f0e4aed670e3644", "OFL.txt"),
}


def _font_files(family: str) -> list[str]:
    if family == "ArefRuqaa":
        return ["ofl/arefruqaa/ArefRuqaa-Regular.ttf"]
    if family == "Lalezar":
        return ["ofl/lalezar/Lalezar-Regular.ttf"]
    if family == "Estedad":
        return [f"fonts/ttf/Estedad-{weight}.ttf" for weight in NINE]
    if family == "Gandom":
        return ["dist/Gandom.ttf"]
    if family == "Parastoo":
        return ["dist/Parastoo.ttf", "dist/Parastoo-Bold.ttf"]
    return [f"fonts/Main/{style}/TTF/{style}-{weight}.ttf" for style, weights in (
        ("Dastkhat", NINE),
        ("DastkhatRound", FIVE),
        ("DastkhatDots", FIVE),
        ("DastkhatBar", FIVE),
    ) for weight in weights]


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "synth-fetch-fonts"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def main() -> None:
    sources_path = DEST / "SOURCES.json"
    sources: dict = json.loads(sources_path.read_text()) if sources_path.exists() else {}
    for family, (repo, commit, license_file) in REPOSITORIES.items():
        folder = DEST / family
        folder.mkdir(parents=True, exist_ok=True)
        for path in [*_font_files(family), license_file]:
            target = folder / Path(path).name
            if target.exists():
                continue
            url = f"{RAWHUB}/{repo}/{commit}/{path}"
            data = _get(url)
            if target.suffix.lower() in {".ttf", ".otf"}:  # an HTML error page must not pass for a font
                TTFont(io.BytesIO(data))
            target.write_bytes(data)
            sources[str(target.relative_to(DEST))] = {
                "url": url, "repository": repo, "commit": commit, "license": "OFL-1.1"}
            print(f"{family}: fetched {target.name} ({len(data)} bytes)")
    sources_path.write_text(json.dumps(sources, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
