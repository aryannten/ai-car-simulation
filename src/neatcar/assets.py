"""Image loading, via Pillow only.

The prototype loaded images through pygame, which meant the collision mask could not
be built without an SDL video device. Decoding with Pillow into plain numpy arrays
keeps the whole simulation core importable on a headless server.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PIL import Image

__all__ = [
    "AssetError",
    "load_bool_mask",
    "load_rgb",
    "load_rgba",
    "resample_bool_nearest",
]

logger = logging.getLogger(__name__)


class AssetError(RuntimeError):
    """Raised when an image asset is missing or cannot be decoded."""


def _open(path: str | Path) -> Image.Image:
    file = Path(path)
    if not file.is_file():
        raise AssetError(f"asset not found: {file}")
    try:
        image = Image.open(file)
        image.load()
    except OSError as exc:
        raise AssetError(f"could not decode {file}: {exc}") from exc
    return image


def load_rgb(path: str | Path, size: tuple[int, int] | None = None) -> np.ndarray:
    """Load an image as ``uint8`` ``(height, width, 3)``.

    *size* is ``(width, height)``. Resampling here is bilinear because this is only
    ever the *visual* surface -- never the collision mask.
    """
    image = _open(path).convert("RGB")
    if size is not None and image.size != size:
        image = image.resize(size, Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.uint8)


def load_rgba(path: str | Path, size: tuple[int, int] | None = None) -> np.ndarray:
    """Load an image as ``uint8`` ``(height, width, 4)``."""
    image = _open(path).convert("RGBA")
    if size is not None and image.size != size:
        image = image.resize(size, Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.uint8)


def resample_bool_nearest(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour resample a boolean array to ``(width, height)``.

    Pure integer index arithmetic, so the result is exactly reproducible and can only
    ever contain values already present in the input. This is the whole point: the
    prototype ran ``smoothscale`` on the border PNG, which interpolates and yields
    grey pixels that then have to be re-thresholded, producing half-wall pixels whose
    classification depends on the scale factor.
    """
    width, height = size
    src_h, src_w = mask.shape
    if (src_w, src_h) == size:
        return mask
    rows = (np.arange(height) * (src_h / height)).astype(np.intp)
    cols = (np.arange(width) * (src_w / width)).astype(np.intp)
    np.clip(rows, 0, src_h - 1, out=rows)
    np.clip(cols, 0, src_w - 1, out=cols)
    return mask[rows[:, None], cols[None, :]]


def load_bool_mask(
    path: str | Path,
    *,
    threshold: int = 128,
    size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Load a collision mask as a boolean ``(height, width)`` array of *walls*.

    **Polarity, stated once for the whole codebase: bright pixels are wall, dark
    pixels are road.** ``assets/track1_border.png`` is a thin dark road ribbon on a
    large bright field; 64.4% of it is bright, consistent with that reading.

    Thresholding happens *before* any resampling, so the output is genuinely binary.
    """
    image = _open(path)
    # Take the max over colour channels rather than a luminance average: the mask is
    # authored in pure black and white, and max() is insensitive to channel weights.
    if image.mode in {"L", "1"}:
        luminance = np.asarray(image.convert("L"), dtype=np.uint8)
    else:
        luminance = np.asarray(image.convert("RGB"), dtype=np.uint8).max(axis=2)

    wall = luminance > threshold
    if size is not None:
        wall = resample_bool_nearest(wall, size)

    wall_fraction = float(wall.mean())
    if wall_fraction >= 0.999 or wall_fraction <= 0.001:
        raise AssetError(
            f"{Path(path).name}: mask is {wall_fraction:.1%} wall after thresholding at "
            f"{threshold} -- there is no drivable road. Check the image and the "
            f"polarity (bright = wall, dark = road)."
        )
    logger.debug(
        "loaded mask %s: %dx%d, %.1f%% wall",
        Path(path).name,
        wall.shape[1],
        wall.shape[0],
        wall_fraction * 100.0,
    )
    return np.ascontiguousarray(wall)
