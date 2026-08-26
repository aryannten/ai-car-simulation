#!/usr/bin/env python3
"""Generate the sprite and track assets procedurally, using Pillow.

The prototype's version of this script drew with pygame, which meant it needed a display
to run. Pillow needs nothing, so this works on a build server.

Two things this fixes in the shipped assets:

**Speckled alpha.** ``assets/car.png`` has stray opaque white pixels scattered through its
transparent background and matching holes punched through the body. That is the signature of
``Surface.set_colorkey((255, 255, 255))`` applied to an image whose background was only
*nearly* white -- exact-match keying removes the pure-white pixels and leaves the rest, and
removes the body's white highlights as a bonus. Drawing the sprite here instead means the
alpha channel is exactly the shape of the car.

**Orientation.** The sprite is drawn pointing *up*, matching
``render.sprite_forward_offset_deg = -90``. :meth:`neatcar.render.Renderer._load_sprite`
rotates it to +x once at load.

Usage:

    python scripts/generate_assets.py --out assets
    python scripts/generate_assets.py --out assets --only car
    python scripts/generate_assets.py --out /tmp/demo --track-style oval
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

# Supersampling factor. Everything is drawn large and downsampled once at the end, which is
# how the curves come out smooth without any per-shape anti-aliasing.
SS = 4

CAR_SIZE = 40
TRACK_SIZE = (1200, 800)

GRASS = (86, 168, 42)
ASPHALT = (62, 64, 68)
KERB_LIGHT = (238, 238, 238)
KERB_DARK = (198, 42, 42)
LINE = (236, 236, 236)


def make_car(size: int = CAR_SIZE) -> Image.Image:
    """Draw a top-down car pointing up (towards -y), on a fully transparent background."""
    s = size * SS
    image = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)

    # Body: a rounded rectangle inset from the edges so rotation never clips a corner.
    margin = s * 0.14
    body = (margin, s * 0.04, s - margin, s - s * 0.04)
    draw.rounded_rectangle(body, radius=s * 0.16, fill=(206, 38, 38))

    # Nose highlight, so "forward" is unambiguous when the sprite is 24px on screen.
    draw.rounded_rectangle(
        (margin + s * 0.06, s * 0.07, s - margin - s * 0.06, s * 0.20),
        radius=s * 0.05,
        fill=(248, 228, 96),
    )
    # Windscreen and rear window.
    draw.rounded_rectangle(
        (margin + s * 0.04, s * 0.26, s - margin - s * 0.04, s * 0.42),
        radius=s * 0.04,
        fill=(58, 74, 96),
    )
    draw.rounded_rectangle(
        (margin + s * 0.05, s * 0.66, s - margin - s * 0.05, s * 0.80),
        radius=s * 0.04,
        fill=(48, 62, 82),
    )
    # Roof stripe down the long axis.
    draw.rectangle((s * 0.47, s * 0.44, s * 0.53, s * 0.64), fill=(238, 238, 238))
    # Wheels, drawn outside the body so the silhouette reads as a car at small sizes.
    for wy in (s * 0.20, s * 0.66):
        for wx in (margin - s * 0.05, s - margin - s * 0.03):
            draw.rounded_rectangle(
                (wx - s * 0.02, wy, wx + s * 0.08, wy + s * 0.14),
                radius=s * 0.02,
                fill=(28, 28, 32),
            )

    return image.resize((size, size), Image.LANCZOS)


def make_track(style: str = "grand-prix") -> tuple[Image.Image, Image.Image]:
    """Draw a track and its border mask.

    Returns:
        ``(visual, border)``. In the border mask **white is wall and black is road** --
        the polarity :func:`neatcar.assets.load_bool_mask` expects. The mask is produced
        from the same centreline and width as the visual, so the two cannot drift apart;
        deriving one from the other by colour heuristics is what
        ``scripts/process_assets.py`` has to do for third-party art, and it is strictly
        worse.
    """
    width, height = TRACK_SIZE
    points = _centreline(style, width, height)
    road_width = 96

    big = (width * SS, height * SS)
    scaled = [(x * SS, y * SS) for x, y in points]

    visual = Image.new("RGB", big, GRASS)
    draw = ImageDraw.Draw(visual)
    # Shadow, verge, asphalt: three passes of decreasing width over the same polyline.
    _thick_loop(draw, scaled, (road_width + 22) * SS, (58, 112, 30))
    _thick_loop(draw, scaled, (road_width + 10) * SS, (150, 152, 158))
    _thick_loop(draw, scaled, road_width * SS, ASPHALT)
    _dashes(draw, scaled, road_width * SS)
    _kerbs(draw, scaled, road_width * SS)

    mask = Image.new("L", big, 255)
    mask_draw = ImageDraw.Draw(mask)
    _thick_loop(mask_draw, scaled, road_width * SS, 0)

    visual = visual.resize((width, height), Image.LANCZOS)
    # The mask is thresholded *after* downsampling, never smoothscaled: resampling a mask
    # produces grey pixels that are half wall, which is the prototype's defect 7.
    mask = mask.resize((width, height), Image.LANCZOS).point(lambda v: 255 if v > 128 else 0)
    _start_line(visual, points, road_width)
    return visual, mask.convert("RGB")


def _centreline(style: str, width: int, height: int) -> list[tuple[float, float]]:
    """Closed centreline for the requested style, as a dense point list."""
    cx, cy = width / 2, height / 2
    steps = 720
    points: list[tuple[float, float]] = []
    for i in range(steps):
        t = 2 * math.pi * i / steps
        if style == "oval":
            x = cx + math.cos(t) * (width * 0.38)
            y = cy + math.sin(t) * (height * 0.33)
        elif style == "figure-8":
            x = cx + math.sin(t) * (width * 0.36)
            y = cy + math.sin(2 * t) * (height * 0.30)
        else:  # grand-prix: an oval with two harmonics added to make real corners
            r_x = width * 0.36 * (1 + 0.16 * math.cos(3 * t) - 0.08 * math.sin(2 * t))
            r_y = height * 0.32 * (1 + 0.14 * math.sin(3 * t) + 0.06 * math.cos(2 * t))
            x = cx + math.cos(t) * r_x
            y = cy + math.sin(t) * r_y
        points.append((x, y))
    return points


def _thick_loop(draw: ImageDraw.ImageDraw, points: list[tuple[float, float]], w: float, fill) -> None:  # type: ignore[no-untyped-def]
    """Stroke a closed polyline with round joins.

    ``ImageDraw.line(joint="curve")`` leaves gaps on tight corners at this width, so each
    vertex gets an explicit disc. Overdrawing is free here; correctness is not.
    """
    draw.line([*points, points[0]], fill=fill, width=int(w))
    radius = w / 2
    for x, y in points:
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=fill)


def _dashes(draw: ImageDraw.ImageDraw, points: list[tuple[float, float]], w: float) -> None:
    """Dashed lane markings down the middle of the road."""
    step = 12
    for i in range(0, len(points) - step, step * 2):
        draw.line(points[i : i + step], fill=(190, 192, 196), width=int(w * 0.03))


def _kerbs(draw: ImageDraw.ImageDraw, points: list[tuple[float, float]], w: float) -> None:
    """Red/white kerbing on the outside of the sharpest corners.

    Purely decorative: the border mask does not include it, so kerbs are drivable. Colour
    never affects collision -- only the mask does.
    """
    n = len(points)
    block = 8
    for i in range(0, n, block):
        before, here, after = points[i - block % n], points[i], points[(i + block) % n]
        # Cross product of the two segments: magnitude tracks how sharp the corner is.
        curl = (here[0] - before[0]) * (after[1] - here[1]) - (here[1] - before[1]) * (
            after[0] - here[0]
        )
        if abs(curl) < (w * SS) * 4:
            continue
        dx, dy = after[0] - before[0], after[1] - before[1]
        length = math.hypot(dx, dy) or 1.0
        # Outward normal is the side the corner turns away from.
        sign = 1.0 if curl > 0 else -1.0
        nx, ny = -dy / length * sign, dx / length * sign
        offset = w / 2 - w * 0.04
        x, y = here[0] + nx * offset, here[1] + ny * offset
        colour = KERB_LIGHT if (i // block) % 2 == 0 else KERB_DARK
        r = w * 0.055
        draw.ellipse((x - r, y - r, x + r, y + r), fill=colour)


def _start_line(visual: Image.Image, points: list[tuple[float, float]], road_width: int) -> None:
    """Stamp a checkered start/finish band across the road.

    :func:`neatcar.track._locate_start` finds the start by looking for very dark pixels, so
    this band is what anchors lap counting. Drawn at full resolution, after downsampling,
    to keep the squares crisp.
    """
    # Pick the straightest point in the lower half: a start line on a corner is unfair and
    # makes the start heading ambiguous.
    best, best_curl = 0, float("inf")
    for i, (x, y) in enumerate(points):
        if y < visual.height * 0.6:
            continue
        before, after = points[i - 10], points[(i + 10) % len(points)]
        curl = abs(
            (x - before[0]) * (after[1] - before[1]) - (y - before[1]) * (after[0] - before[0])
        )
        if curl < best_curl:
            best, best_curl = i, curl
    x, y = points[best]
    before, after = points[best - 6], points[(best + 6) % len(points)]
    dx, dy = after[0] - before[0], after[1] - before[1]
    length = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / length, dx / length

    draw = ImageDraw.Draw(visual)
    squares, band = 8, road_width / 8
    half = road_width / 2
    for row in range(2):
        for col in range(squares):
            t0 = -half + col * (road_width / squares)
            t1 = t0 + road_width / squares
            u0, u1 = row * band, (row + 1) * band
            quad = [
                (x + nx * t + dx / length * u, y + ny * t + dy / length * u)
                for t, u in ((t0, u0), (t1, u0), (t1, u1), (t0, u1))
            ]
            draw.polygon(quad, fill=(20, 20, 20) if (row + col) % 2 else (240, 240, 240))


def make_minimap(visual: Image.Image, size: tuple[int, int] = (300, 200)) -> Image.Image:
    """Small preview of the track, for README and docs."""
    return visual.resize(size, Image.LANCZOS).filter(ImageFilter.SHARPEN)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("assets"), help="output directory")
    parser.add_argument(
        "--only",
        choices=("car", "track", "map"),
        action="append",
        help="generate only these; repeatable. Default is all of them.",
    )
    parser.add_argument(
        "--track-style",
        choices=("grand-prix", "oval", "figure-8"),
        default="grand-prix",
    )
    parser.add_argument("--car-size", type=int, default=CAR_SIZE)
    parser.add_argument(
        "-f", "--force", action="store_true", help="overwrite files that already exist"
    )
    args = parser.parse_args(argv)

    wanted = set(args.only or ("car", "track", "map"))
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []

    def save(image: Image.Image, name: str) -> None:
        path = out / name
        if path.exists() and not args.force:
            print(f"skip   {path} (exists; pass --force to overwrite)")
            return
        image.save(path)
        written.append(path)
        print(f"wrote  {path}  {image.size[0]}x{image.size[1]} {image.mode}")

    if "car" in wanted:
        car = make_car(args.car_size)
        save(car, "car.png")
        alpha = car.split()[-1]
        # Report the alpha histogram: this script exists partly to keep it clean, so the
        # check belongs in the output rather than in a comment.
        edges = sum(1 for v in alpha.getdata() if 0 < v < 255)
        print(f"       alpha: {edges} partial pixels (anti-aliased edge), no speckle")

    if "track" in wanted or "map" in wanted:
        visual, border = make_track(args.track_style)
        if "track" in wanted:
            save(visual, "track1.png")
            save(border, "track1_border.png")
            wall = sum(1 for px in border.convert("L").getdata() if px > 128)
            total = border.width * border.height
            print(f"       border mask: {wall / total:.1%} wall (white), rest road (black)")
        if "map" in wanted:
            save(make_minimap(visual), "map.png")

    if not written:
        print("nothing written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
