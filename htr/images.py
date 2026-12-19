"""Reading image files the moment the data is prepared."""

from __future__ import annotations

from pathlib import Path

from PIL import Image


def image_size(path: Path) -> tuple[int, int]:
    """(width, height) of an image, decoded in full: a truncated or corrupt file fails here, with its name,
    instead of in a training loop."""
    try:
        with Image.open(path) as image:
            image.load()
            return image.size
    except OSError as error:
        raise OSError(f"cannot read image {path}: {error}") from error
