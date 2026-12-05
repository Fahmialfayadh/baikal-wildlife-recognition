"""Synthetic tar fixtures for tests (generated at runtime, never committed)."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

from PIL import Image, ImageDraw


def pattern_image(
    size: tuple[int, int] = (320, 240),
    *,
    grayscale: bool = False,
) -> Image.Image:
    """Create a deterministic image with edges so Laplacian variance is non-zero."""
    mode = "L" if grayscale else "RGB"
    background = 60 if grayscale else (60, 90, 120)
    shape = 220 if grayscale else (220, 180, 40)
    image = Image.new(mode, size, background)
    draw = ImageDraw.Draw(image)
    margin = max(2, min(size) // 10)
    draw.rectangle(
        (margin, margin, size[0] - margin, size[1] - margin),
        outline=shape,
        width=max(1, min(size) // 40),
    )
    draw.ellipse(
        (size[0] // 3, size[1] // 3, size[0] // 2, size[1] // 2),
        fill=shape,
    )
    return image


def solid_image(
    size: tuple[int, int],
    color: int | tuple[int, int, int],
    *,
    grayscale: bool = False,
) -> Image.Image:
    return Image.new("L" if grayscale else "RGB", size, color)


def build_fixture_tar(
    tar_path: Path,
    members: dict[str, Image.Image] | None = None,
) -> list[str]:
    """Write a JPEG-only tar and return the member names it contains."""
    if members is None:
        members = {
            "badger/img1.jpg": pattern_image((320, 240)),
            "hare/img2.jpg": pattern_image((200, 150), grayscale=True),
            "deer/img3.jpg": pattern_image((640, 360)),
        }

    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, mode="w") as archive:
        for name, image in members.items():
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=90)
            payload = buffer.getvalue()
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return list(members)
