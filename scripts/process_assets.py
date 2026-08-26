#!/usr/bin/env python3
"""Convert third-party art into the assets ``neatcar`` expects.

Replaces a script that hardcoded absolute paths into one machine's
``C:\\Users\\Aryan\\.gemini\\antigravity-ide\\brain\\<uuid>\\`` folder, so it could not run
anywhere else and silently did nothing useful when those files were absent. Sources are
arguments now.

Two algorithmic fixes over that version:

**Background removal by flood fill, not colour key.** It used
``Surface.set_colorkey((255, 255, 255))``, which makes *exactly* pure white transparent. AI
image generators do not emit exactly pure white -- the background is 250-255 with noise -- so
most of it stayed opaque, leaving the speckle still visible in ``assets/car.png``, while the
car's genuinely-white highlights *were* keyed out, punching holes in the body. Here the
background is found by flooding inward from the image border through near-background pixels,
so enclosed highlights are never removed no matter what colour they are.

**Vectorised mask building.** It looped ``get_at``/``set_at`` over 960,000 pixels in Python.
This does the same work as three numpy comparisons.

Usage:

    python scripts/process_assets.py --car sprite.png --track map.png --out assets
    python scripts/process_assets.py --car sprite.png --out /tmp/check --no-write-mask
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

TRACK_SIZE = (1200, 800)
CAR_SIZE = (40, 40)


# -- car ------------------------------------------------------------------------------


def _flood_from_border(candidate: np.ndarray) -> np.ndarray:
    """Pixels in *candidate* reachable from the image border, 4-connected.

    Iterative dilation rather than a stack-based fill: it is a handful of numpy ops per
    iteration and converges in as many iterations as the region is deep, which for a sprite
    is tens. Keeps the script dependency-free -- no scipy.
    """
    seed = np.zeros_like(candidate)
    seed[0, :] = candidate[0, :]
    seed[-1, :] = candidate[-1, :]
    seed[:, 0] = candidate[:, 0]
    seed[:, -1] = candidate[:, -1]
    return _grow(seed, candidate)


def _grow(seed: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    """Dilate *seed* within *candidate* until it stops changing."""
    reached = seed & candidate
    while True:
        grown = reached.copy()
        grown[1:, :] |= reached[:-1, :]
        grown[:-1, :] |= reached[1:, :]
        grown[:, 1:] |= reached[:, :-1]
        grown[:, :-1] |= reached[:, 1:]
        grown &= candidate
        if grown.sum() == reached.sum():
            return reached
        reached = grown


def _defringe(body: np.ndarray, rgb: np.ndarray, threshold: int) -> tuple[np.ndarray, int]:
    """Peel near-white pixels off the silhouette edge.

    Exact-match colour keying leaves behind every background pixel that was not *quite*
    pure white, and the ones touching the car survive step 1 of :func:`repair_alpha` because
    they are connected to it. They read as a white outline around the body.

    Only *boundary* pixels are eligible, and the peel repeats until nothing more qualifies,
    so the fringe erodes one ring at a time while interior white -- the roof stripe, the
    headlights -- is never a candidate at any iteration.
    """
    pale = rgb.min(axis=-1) >= threshold
    removed = 0
    while True:
        edge = body.copy()
        edge[1:, :] &= body[:-1, :]
        edge[:-1, :] &= body[1:, :]
        edge[:, 1:] &= body[:, :-1]
        edge[:, :-1] &= body[:, 1:]
        boundary = body & ~edge
        peel = boundary & pale
        if not peel.any():
            return body, removed
        body = body & ~peel
        removed += int(peel.sum())


def repair_alpha(
    image: Image.Image, *, defringe: bool = True, fringe_threshold: int = 200
) -> Image.Image:
    """Repair a sprite whose alpha channel is speckled, preserving the artwork.

    ``assets/car.png`` is in exactly this state: stray opaque pixels scattered across the
    transparent background, and pinholes punched through the body where the artwork happened
    to be the same colour as the background that was keyed out. Regenerating the sprite from
    scratch would fix it too, but it would also throw the art away, so:

    1. Keep only the opaque region connected to the centre of the image -- the car. Every
       detached speck goes.
    2. Fill any transparent pocket fully enclosed by the car, taking its colour from a
       median filter of the neighbourhood so the patch matches the surrounding paint.
    3. Peel the near-white fringe off the silhouette (see :func:`_defringe`).

    All three are shape operations on the alpha channel; the RGB of genuine car pixels is
    untouched.
    """
    rgba = np.asarray(image.convert("RGBA")).copy()
    opaque = rgba[..., 3] > 128
    if not opaque.any():
        raise SystemExit("image is fully transparent; nothing to repair")

    # Seed at the opaque centroid: for a centred sprite that is inside the body.
    ys, xs = np.nonzero(opaque)
    seed = np.zeros_like(opaque)
    seed[int(round(ys.mean())), int(round(xs.mean()))] = True
    body = _grow(seed, opaque)
    specks = int(opaque.sum() - body.sum())

    # A transparent pocket is a non-body pixel the border cannot reach.
    outside = _flood_from_border(~body)
    holes = ~body & ~outside
    filled = int(holes.sum())

    if filled:
        patch = np.asarray(image.convert("RGB").filter(ImageFilter.MedianFilter(5)))
        rgba[..., :3] = np.where(holes[..., None], patch, rgba[..., :3])

    body |= holes
    fringe = 0
    if defringe:
        body, fringe = _defringe(body, rgba[..., :3], fringe_threshold)

    rgba[..., 3] = np.where(body, 255, 0)
    print(
        f"       repaired: {specks} stray opaque px removed, {filled} pinhole(s) filled, "
        f"{fringe} fringe px peeled -> {int(body.sum())} opaque px"
    )
    return Image.fromarray(rgba, "RGBA")


def process_car(
    source: Path,
    size: tuple[int, int] = CAR_SIZE,
    *,
    tolerance: int = 34,
) -> Image.Image:
    """Cut the background out of a car sprite and scale it to *size*.

    The background colour is sampled from the four corners rather than assumed to be white,
    and *tolerance* is the per-channel distance still counted as background. Raising it eats
    into the car; lowering it leaves a halo.

    The result is scaled with the alpha channel already correct, so the edge is
    anti-aliased against transparency instead of against whatever the background was --
    scaling first and keying second is what produces a light fringe around the car.
    """
    image = Image.open(source).convert("RGBA")
    rgb = np.asarray(image, dtype=np.int16)[..., :3]

    corners = np.stack(
        [rgb[0, 0], rgb[0, -1], rgb[-1, 0], rgb[-1, -1]],
    )
    background = np.median(corners, axis=0)
    near = (np.abs(rgb - background).max(axis=-1) <= tolerance).astype(bool)

    outside = _flood_from_border(near)
    alpha = np.where(outside, 0, 255).astype(np.uint8)

    kept = int((alpha > 0).sum())
    total = alpha.size
    print(f"       background: {total - kept} px removed ({1 - kept / total:.1%} of the image)")
    if kept == 0:
        raise SystemExit(
            f"{source}: the whole image looked like background at tolerance {tolerance}; "
            f"lower --car-tolerance"
        )

    out = np.dstack([np.asarray(image)[..., :3], alpha])
    return Image.fromarray(out, "RGBA").resize(size, Image.LANCZOS)


# -- track ----------------------------------------------------------------------------


def process_track(
    source: Path,
    size: tuple[int, int] = TRACK_SIZE,
    *,
    green_margin: int = 20,
) -> tuple[Image.Image, Image.Image]:
    """Resize a track image and derive its border mask from grass colour.

    Returns ``(visual, border)`` where the border mask is **white for wall, black for
    road** -- the polarity :func:`neatcar.assets.load_bool_mask` expects.

    Grass is detected as "green dominates both other channels by *green_margin*". That is a
    heuristic and it will misclassify green artwork on the road; prefer
    ``scripts/generate_assets.py``, which draws the mask from the same centreline as the
    visual and so cannot disagree with it. Check the result with ``neatcar track --stats``.
    """
    image = Image.open(source).convert("RGB").resize(size, Image.LANCZOS)
    rgb = np.asarray(image, dtype=np.int16)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    grass = (g > r + green_margin) & (g > b + green_margin)

    # Threshold to a hard boolean and build the mask from that, never by resampling a
    # greyscale image: resampling produces intermediate values that are half wall.
    mask = np.where(grass, 255, 0).astype(np.uint8)
    print(f"       border mask: {grass.mean():.1%} wall (white), rest road (black)")
    if not 0.05 < grass.mean() < 0.95:
        print(
            "       WARNING: that ratio looks wrong for a road on a field. "
            "Try adjusting --green-margin, and check the result with 'neatcar track'."
        )
    return image, Image.fromarray(np.dstack([mask] * 3), "RGB")


# -- entry point ----------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--car", type=Path, help="source car sprite")
    parser.add_argument("--track", type=Path, help="source track image")
    parser.add_argument("--out", type=Path, default=Path("assets"), help="output directory")
    parser.add_argument("--car-tolerance", type=int, default=34)
    parser.add_argument("--green-margin", type=int, default=20)
    parser.add_argument(
        "--repair",
        type=Path,
        help="repair a sprite's speckled alpha in place of cutting a new background out; "
        "keeps the artwork, writes car.png",
    )
    parser.add_argument("--no-write-mask", action="store_true", help="visual only")
    parser.add_argument(
        "--no-defringe",
        action="store_true",
        help="with --repair, keep the near-white silhouette outline instead of peeling it",
    )
    parser.add_argument(
        "--fringe-threshold",
        type=int,
        default=200,
        help="minimum channel value counted as fringe white (default 200)",
    )
    parser.add_argument(
        "-f", "--force", action="store_true", help="overwrite files that already exist"
    )
    args = parser.parse_args(argv)

    if args.car is None and args.track is None and args.repair is None:
        parser.error("nothing to do: pass --car, --track and/or --repair")

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    def save(image: Image.Image, name: str) -> None:
        path = out / name
        if path.exists() and not args.force:
            print(f"skip   {path} (exists; pass --force to overwrite)")
            return
        image.save(path)
        print(f"wrote  {path}  {image.size[0]}x{image.size[1]} {image.mode}")

    if args.repair is not None:
        if not args.repair.is_file():
            parser.error(f"--repair {args.repair} does not exist")
        print(f"repair {args.repair}")
        save(
            repair_alpha(
                Image.open(args.repair),
                defringe=not args.no_defringe,
                fringe_threshold=args.fringe_threshold,
            ),
            "car.png",
        )

    if args.car is not None:
        if not args.car.is_file():
            parser.error(f"--car {args.car} does not exist")
        print(f"car    {args.car}")
        save(process_car(args.car, tolerance=args.car_tolerance), "car.png")

    if args.track is not None:
        if not args.track.is_file():
            parser.error(f"--track {args.track} does not exist")
        print(f"track  {args.track}")
        visual, border = process_track(args.track, green_margin=args.green_margin)
        save(visual, "track1.png")
        if not args.no_write_mask:
            save(border, "track1_border.png")

    return 0


if __name__ == "__main__":
    sys.exit(main())
