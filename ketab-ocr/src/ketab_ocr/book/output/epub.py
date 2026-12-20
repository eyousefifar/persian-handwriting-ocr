"""EPUB 3 writer: one XHTML file per page chunk, a nested table of contents, right-to-left page progression."""

from __future__ import annotations

import uuid
import zipfile
from collections.abc import Sequence
from datetime import datetime, timezone
from html import escape
from pathlib import Path

from .render import CSS
from .toc import TocEntry, chunk_file, nav_html

XHTML = (
    '<?xml version="1.0" encoding="utf-8"?><html xmlns="http://www.w3.org/1999/xhtml" xml:lang="fa" dir="rtl">'
    '<head><title>{title}</title><link rel="stylesheet" href="style.css"/></head><body>{body}</body></html>'
)


def write_epub(
    path: str | Path, title: str, chunks: Sequence[str], toc: Sequence[TocEntry], assets: dict[str, bytes]
) -> None:
    """``assets``: image file name -> PNG bytes (referenced as ``assets/<name>`` in the chunks)."""
    items, spine = [], []
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)  # must be first, uncompressed
        z.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?>'
            '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
            '<rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>'
            "</rootfiles></container>",
        )
        for k, body in enumerate(chunks):
            z.writestr(f"OEBPS/{chunk_file(k)}", XHTML.format(title=k + 1, body=body))
            items.append(f'<item id="p{k}" href="{chunk_file(k)}" media-type="application/xhtml+xml"/>')
            spine.append(f'<itemref idref="p{k}"/>')
        for k, (name, data) in enumerate(sorted(assets.items())):
            z.writestr(f"OEBPS/assets/{name}", data)
            items.append(f'<item id="a{k}" href="assets/{escape(name)}" media-type="image/png"/>')
        z.writestr("OEBPS/style.css", CSS)
        z.writestr(
            "OEBPS/nav.xhtml",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
            f"<head><title>{escape(title)}</title></head>"
            f'<body><nav epub:type="toc">{nav_html(toc)}</nav></body></html>',
        )
        modified = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        z.writestr(
            "OEBPS/content.opf",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="id">'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
            f'<dc:identifier id="id">urn:uuid:{uuid.uuid4()}</dc:identifier>'
            f"<dc:title>{escape(title)}</dc:title><dc:language>fa</dc:language>"
            f'<meta property="dcterms:modified">{modified}</meta></metadata>'
            '<manifest><item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
            f'<item id="css" href="style.css" media-type="text/css"/>{"".join(items)}</manifest>'
            f'<spine page-progression-direction="rtl">{"".join(spine)}</spine></package>',
        )
