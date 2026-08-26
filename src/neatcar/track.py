"""Track geometry: collision mask, centreline, and the progress field.

This module is the fix for the prototype's central bug. `car.py` in the old code
measured progress as the angle swept about the *image centre* and then took its
absolute value, which meant (a) it only worked for a ring centred in frame and (b) a
car lapping backwards scored exactly as well as one lapping forwards.

The replacement is arc-length progress along a real centreline, derived from the
collision mask alone so it works for any single-loop track:

1. **Clearance.** Exact Euclidean distance transform of the road gives every pixel's
   distance to the nearest wall.
2. **Start.** Locate the checkered start/finish pattern on the surface image, then
   snap to the highest-clearance road pixel nearby -- the middle of the road.
3. **Gate.** Sweep candidate angles through the start point and keep the one whose
   on-road chord is *shortest*: that chord crosses the road rather than running along
   it. Rasterise it 3px thick to cut the loop open.
4. **Geodesic field.** Dijkstra from seeds on one specific side of the gate, over
   ``road & ~gate``. Because the seeds sit on a chosen side, distance increases in a
   direction fixed by construction -- this is what locks "forwards" without any
   heuristic, and what makes driving backwards unrewardable.
5. **Centreline.** Bucket the geodesic field into bands (each band is a cross-section
   of the road), take the highest-clearance pixel in each, then smooth and resample to
   uniform spacing. Band order *is* traversal order, so the polyline comes out
   correctly ordered for free.
6. **Progress field.** Label every road pixel with its geodesic-nearest centreline
   node. Runtime progress lookup is then a single array index.

Numpy only. No pygame, no neat.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from neatcar import geometry
from neatcar.assets import load_bool_mask, load_rgb
from neatcar.config import Config, TrackConfig

__all__ = ["StartPose", "Track", "TrackError"]

logger = logging.getLogger(__name__)

#: Bump when the derivation pipeline changes shape, so stale caches are rejected.
_CACHE_VERSION = 2


class TrackError(RuntimeError):
    """Raised when track geometry cannot be derived from the given assets."""


@dataclass(frozen=True, slots=True)
class StartPose:
    """Where cars begin, and which way they face."""

    x: float
    y: float
    #: Maths-convention heading in radians, taken from the centreline tangent so it
    #: always points along increasing progress.
    heading: float
    #: Index of the centreline node the start sits on.
    node: int


@dataclass(frozen=True, slots=True)
class Track:
    """Immutable derived track geometry.

    Attributes:
        wall: boolean ``(height, width)``; ``True`` means wall. Bright pixels in the
            border image are wall (see :func:`neatcar.assets.load_bool_mask`).
        clearance: distance in pixels from each pixel to the nearest wall.
        centreline: ``(n, 2)`` of ``(x, y)``, closed loop, uniform spacing, ordered
            along increasing progress.
        arc: ``(n,)`` cumulative arc length at each centreline node.
        lap_length_px: total centreline length.
        node_grid: ``int32`` ``(height, width)``; nearest centreline node index per
            road pixel, ``-1`` off-road.
        start: the spawn pose.
        surface: optional ``(height, width, 3)`` visual backdrop, for rendering only.
    """

    wall: np.ndarray
    clearance: np.ndarray
    centreline: np.ndarray
    arc: np.ndarray
    lap_length_px: float
    node_grid: np.ndarray
    start: StartPose
    surface: np.ndarray | None = None

    # -- basic geometry ---------------------------------------------------------

    @property
    def width(self) -> int:
        return int(self.wall.shape[1])

    @property
    def height(self) -> int:
        return int(self.wall.shape[0])

    @property
    def num_nodes(self) -> int:
        return int(self.centreline.shape[0])

    # -- vectorised queries -----------------------------------------------------

    def is_wall(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Wall test for arrays of coordinates. Out of bounds counts as wall."""
        xi = np.rint(x).astype(np.intp)
        yi = np.rint(y).astype(np.intp)
        inside = (xi >= 0) & (xi < self.width) & (yi >= 0) & (yi < self.height)
        result = np.ones(np.broadcast(xi, yi).shape, dtype=bool)
        np.copyto(
            result,
            self.wall[np.clip(yi, 0, self.height - 1), np.clip(xi, 0, self.width - 1)],
            where=inside,
        )
        return result

    def node_at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Nearest centreline node index for arrays of coordinates, ``-1`` off-road."""
        xi = np.clip(np.rint(x).astype(np.intp), 0, self.width - 1)
        yi = np.clip(np.rint(y).astype(np.intp), 0, self.height - 1)
        return self.node_grid[yi, xi]

    def progress_at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Normalised lap progress in ``[0, 1)`` for arrays of coordinates.

        Off-road positions return the progress of the last valid node lookup they map
        to; callers should gate on :meth:`is_wall` when that matters. ``-1`` node
        labels yield ``0.0``.
        """
        nodes = self.node_at(x, y)
        safe = np.where(nodes >= 0, nodes, 0)
        return np.where(nodes >= 0, self.arc[safe] / self.lap_length_px, 0.0)

    def clearance_at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Distance to the nearest wall for arrays of coordinates."""
        xi = np.clip(np.rint(x).astype(np.intp), 0, self.width - 1)
        yi = np.clip(np.rint(y).astype(np.intp), 0, self.height - 1)
        return self.clearance[yi, xi]

    def tangent_at_node(self, node: np.ndarray) -> np.ndarray:
        """Unit tangent ``(n, 2)`` at the given centreline node indices."""
        return geometry.closed_polyline_tangents(self.centreline)[node]

    # -- construction -----------------------------------------------------------

    @classmethod
    def from_config(cls, config: Config, *, load_surface: bool = False) -> Track:
        """Build (or load from cache) the track described by *config*.

        Set *load_surface* only for rendering; training does not need the backdrop
        and it is the single largest asset.
        """
        track_cfg = config.track
        size = (track_cfg.width, track_cfg.height)
        border_path = config.resolve(track_cfg.border_image)
        surface_path = config.resolve(track_cfg.surface_image)

        wall = load_bool_mask(border_path, threshold=track_cfg.wall_threshold, size=size)
        surface = load_rgb(surface_path, size=size) if load_surface else None

        cached = _load_cache(config, wall) if track_cfg.cache_enabled else None
        if cached is not None:
            logger.debug("track geometry loaded from cache")
            return cls(**cached, surface=surface)

        start_xy = _locate_start(config, wall, size)
        derived = _derive(wall, start_xy, track_cfg)
        if track_cfg.cache_enabled:
            _save_cache(config, wall, derived)
        return cls(**derived, surface=surface)


# -- start detection ------------------------------------------------------------


def _locate_start(config: Config, wall: np.ndarray, size: tuple[int, int]) -> tuple[int, int]:
    """Find an approximate start position, in ``(x, y)``.

    Prefers the checkered start/finish pattern on the surface image: its black squares
    are markedly darker than the grey asphalt. Falls back to the highest-clearance
    road pixel, which is always valid and deterministic even for synthetic tracks with
    no start line drawn on them.
    """
    road = ~wall
    surface_path = config.resolve(config.track.surface_image)
    try:
        surface = load_rgb(surface_path, size=size)
    except Exception:
        logger.debug("no surface image at %s; using clearance fallback", surface_path)
        return _highest_clearance_road_pixel(road)

    very_dark = surface.max(axis=2) < 30
    # The start line is on the road, and traditionally near the bottom of the frame.
    very_dark &= road
    lower = np.zeros_like(very_dark)
    lower[surface.shape[0] * 2 // 3 :, :] = True
    candidates = very_dark & lower
    if candidates.sum() < 16:
        logger.info("no start/finish pattern found; using highest-clearance road pixel")
        return _highest_clearance_road_pixel(road)

    ys, xs = np.nonzero(candidates)
    return round(float(xs.mean())), round(float(ys.mean()))


def _highest_clearance_road_pixel(road: np.ndarray) -> tuple[int, int]:
    clearance = geometry.euclidean_distance_transform(road)
    flat = int(np.argmax(np.where(road, clearance, -1.0)))
    y, x = np.unravel_index(flat, road.shape)
    return int(x), int(y)


def _snap_to_road_centre(
    x: int, y: int, road: np.ndarray, clearance: np.ndarray, window: int
) -> tuple[int, int]:
    """Move ``(x, y)`` to the highest-clearance road pixel within *window*.

    Ties on clearance are broken by proximity to ``(x, y)``. That matters more than it
    looks: on a constant-width road every pixel of the midline has identical clearance,
    so a plain ``argmax`` picks whichever one comes first in row-major order and can drag
    the start a full window away from the start/finish line that was just detected. The
    0.5px tolerance treats pixels whose clearance differs only by rasterisation as tied.
    """
    height, width = road.shape
    y0, y1 = max(0, y - window), min(height, y + window + 1)
    x0, x1 = max(0, x - window), min(width, x + window + 1)
    patch = np.where(road[y0:y1, x0:x1], clearance[y0:y1, x0:x1], -1.0)
    if patch.max() < 0:
        raise TrackError(
            f"no road pixel within {window}px of ({x}, {y}); the start position could "
            f"not be placed. Check the border mask polarity."
        )

    widest = patch >= patch.max() - 0.5
    ys, xs = np.mgrid[y0:y1, x0:x1]
    distance = np.where(widest, np.hypot(xs - x, ys - y), np.inf)
    dy, dx = np.unravel_index(int(np.argmin(distance)), patch.shape)
    return x0 + int(dx), y0 + int(dy)


# -- gate ------------------------------------------------------------------------


def _chord_lengths(
    wall: np.ndarray, x: int, y: int, angles: np.ndarray, max_probe: int
) -> np.ndarray:
    """On-road chord length through ``(x, y)`` for each angle, vectorised.

    A chord is measured by walking outwards in both directions until a wall is hit.
    The *shortest* chord is the one crossing the road.
    """
    height, width = wall.shape
    steps = np.arange(1, max_probe + 1, dtype=np.float64)
    # (angles, signs, steps)
    dx = np.cos(angles)[:, None, None] * steps[None, None, :]
    dy = np.sin(angles)[:, None, None] * steps[None, None, :]
    signs = np.array([1.0, -1.0])[None, :, None]
    px = np.rint(x + dx * signs).astype(np.intp)
    py = np.rint(y + dy * signs).astype(np.intp)

    outside = (px < 0) | (px >= width) | (py < 0) | (py >= height)
    blocked = outside | wall[np.clip(py, 0, height - 1), np.clip(px, 0, width - 1)]
    # First blocked step along each ray; rays that never block get the full probe.
    any_blocked = blocked.any(axis=2)
    first = np.where(any_blocked, blocked.argmax(axis=2), max_probe)
    return first.sum(axis=1).astype(np.float64)


def _build_gate(
    wall: np.ndarray, x: int, y: int, max_probe: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """Cut the loop open at ``(x, y)``.

    Returns ``(gate_mask, seed_rowcol, forward_heading)`` where ``gate_mask`` blocks
    movement and ``seed_rowcol`` are road pixels immediately on the forward side.
    """
    road = ~wall
    height, width = wall.shape

    angles = np.deg2rad(np.arange(0.0, 180.0, 2.0))
    chords = _chord_lengths(wall, x, y, angles, max_probe)
    gate_angle = float(angles[int(np.argmin(chords))])
    gate_span = float(chords.min())
    # The narrowest cross-section through the start should be a road width, and a road
    # as wide as half the frame's short side is a field. Comparing against `max_probe`
    # rather than `2 * max_probe` matters: probes that leave the image count as blocked,
    # so the sum of the two half-chords can never reach the full probe budget and the
    # obvious `>= max_probe * 2` test is unreachable.
    if gate_span >= max_probe:
        raise TrackError(
            f"the narrowest road cross-section at ({x}, {y}) is {gate_span:.0f}px, at "
            f"least half the {max_probe * 2}px frame -- this does not look like a road. "
            "The usual cause is inverted border-mask polarity (bright = wall, dark = "
            "road)."
        )

    across_x, across_y = math.cos(gate_angle), math.sin(gate_angle)
    # Travel direction is perpendicular to the gate.
    fwd_x, fwd_y = -across_y, across_x

    gate = np.zeros_like(road)
    seeds: list[tuple[int, int]] = []
    # Sub-pixel stepping plus 3px thickness: a 1px diagonal line is porous to an
    # 8-connected walk, which would let the geodesic field wrap round and destroy the
    # ordering the whole design rests on.
    extent = gate_span + 6.0
    for t in np.arange(-extent, extent + 0.25, 0.25):
        base_x, base_y = x + across_x * t, y + across_y * t
        for thickness in (-1.0, 0.0, 1.0):
            px = round(base_x + fwd_x * thickness)
            py = round(base_y + fwd_y * thickness)
            if 0 <= px < width and 0 <= py < height and road[py, px]:
                gate[py, px] = True
        sx = round(base_x + fwd_x * 2.0)
        sy = round(base_y + fwd_y * 2.0)
        if 0 <= sx < width and 0 <= sy < height and road[sy, sx]:
            seeds.append((sy, sx))

    if not seeds:
        raise TrackError(f"gate at ({x}, {y}) has no road pixels on its forward side")

    forward_heading = float(geometry.unit_vector_to_heading(fwd_x, fwd_y))
    return gate, np.asarray(sorted(set(seeds)), dtype=np.intp), forward_heading


# -- derivation ------------------------------------------------------------------


def _derive(wall: np.ndarray, start_xy: tuple[int, int], cfg: TrackConfig) -> dict[str, Any]:
    road = ~wall
    clearance = geometry.euclidean_distance_transform(road)

    max_probe = int(min(wall.shape) // 2)
    start_x, start_y = _snap_to_road_centre(*start_xy, road, clearance, window=48)
    gate, seeds, forward_heading = _build_gate(wall, start_x, start_y, max_probe)

    passable = road & ~gate
    geodesic = geometry.geodesic_distance(passable, seeds)
    reachable = np.isfinite(geodesic)
    if not reachable.any():
        raise TrackError("no road reachable from the start gate")

    unreachable = int((passable & ~reachable).sum())
    if unreachable:
        # A handful of pixels sealed off by mask noise is normal and harmless -- they get
        # no centreline node and no car can reach them either. A large fraction means the
        # road is not one loop, and then "progress" is undefined over whichever component
        # the gate does not sit on. Failing here beats training for hours against it.
        fraction = unreachable / max(int(passable.sum()), 1)
        if fraction > 0.02:
            raise TrackError(
                f"{fraction:.0%} of the road ({unreachable}px) cannot be reached from the "
                "start gate, so the track is not a single closed loop. Check the border "
                "mask for a second disconnected circuit or a road blocked by mask noise."
            )
        logger.warning(
            "%d passable pixels (%.2f%%) unreachable from the start gate; they will not "
            "contribute to the centreline.",
            unreachable,
            fraction * 100.0,
        )

    lap_estimate = float(geodesic[reachable].max())
    _validate_gate_cuts_loop(gate, road, geodesic, seeds, lap_estimate)

    centreline = _trace_centreline(geodesic, reachable, clearance, cfg, lap_estimate)
    arc, lap_length = geometry.closed_polyline_arc_lengths(centreline)

    node_grid = _label_road(road, centreline)
    start = _start_pose(centreline, arc, forward_heading)

    logger.info(
        "track derived: %dx%d, lap %.0fpx, %d centreline nodes, start (%.0f, %.0f) "
        "heading %.1f deg",
        wall.shape[1],
        wall.shape[0],
        lap_length,
        len(centreline),
        start.x,
        start.y,
        math.degrees(start.heading),
    )
    return {
        "wall": wall,
        "clearance": clearance,
        "centreline": centreline,
        "arc": arc,
        "lap_length_px": lap_length,
        "node_grid": node_grid,
        "start": start,
    }


def _validate_gate_cuts_loop(
    gate: np.ndarray,
    road: np.ndarray,
    geodesic: np.ndarray,
    seeds: np.ndarray,
    lap_estimate: float,
) -> None:
    """Confirm the gate genuinely severed the loop.

    If the geodesic field leaked around the gate, road pixels just *behind* it would
    be reached almost immediately instead of after a full lap, and the progress
    ordering would be silently garbage. Catching that here is far cheaper than
    debugging a fitness function that mostly works.
    """
    dilated = np.zeros_like(gate)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            dilated |= np.roll(np.roll(gate, dy, axis=0), dx, axis=1)
    behind = road & dilated & ~gate & np.isfinite(geodesic)
    behind[seeds[:, 0], seeds[:, 1]] = False
    if not behind.any():
        return
    # The far lip of the gate should be a lap away, not a few pixels away.
    far = float(geodesic[behind].max())
    if far < 0.5 * lap_estimate:
        raise TrackError(
            f"the start gate did not cut the track loop: pixels behind it are only "
            f"{far:.0f}px away by road versus a {lap_estimate:.0f}px lap. Progress "
            f"ordering would be invalid."
        )


def _trace_centreline(
    geodesic: np.ndarray,
    reachable: np.ndarray,
    clearance: np.ndarray,
    cfg: TrackConfig,
    lap_estimate: float,
) -> np.ndarray:
    """Highest-clearance pixel per geodesic band, smoothed and resampled."""
    band_width = lap_estimate / cfg.centreline_bands
    if band_width <= 0:
        raise TrackError("degenerate geodesic field: lap length is zero")

    flat_idx = np.flatnonzero(reachable)
    bands = np.floor(geodesic.ravel()[flat_idx] / band_width).astype(np.int64)
    np.clip(bands, 0, cfg.centreline_bands - 1, out=bands)
    clear = clearance.ravel()[flat_idx]

    # Sort by (band asc, clearance desc) so the first entry per band is its widest
    # point. One O(n log n) sort replaces one masked argmax per band.
    order = np.lexsort((-clear, bands))
    sorted_bands = bands[order]
    _, first = np.unique(sorted_bands, return_index=True)
    picked = flat_idx[order[first]]

    ys, xs = np.unravel_index(picked, geodesic.shape)
    raw = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
    if len(raw) < 8:
        raise TrackError(f"only {len(raw)} centreline bands were populated; need >= 8")

    smoothed = geometry.smooth_closed_polyline(raw, cfg.smoothing_passes)
    resampled = geometry.resample_closed_polyline(smoothed, cfg.centreline_spacing_px)
    return geometry.smooth_closed_polyline(resampled, cfg.resmoothing_passes)


def _label_road(road: np.ndarray, centreline: np.ndarray) -> np.ndarray:
    """Assign every road pixel the index of its geodesic-nearest centreline node."""
    xs = np.clip(np.rint(centreline[:, 0]).astype(np.intp), 0, road.shape[1] - 1)
    ys = np.clip(np.rint(centreline[:, 1]).astype(np.intp), 0, road.shape[0] - 1)
    off_road = ~road[ys, xs]
    if off_road.any():
        raise TrackError(
            f"{int(off_road.sum())} of {len(centreline)} centreline nodes landed on a "
            f"wall after smoothing; try reducing track.smoothing_passes."
        )
    seeds = np.stack([ys, xs], axis=1)
    labels = np.arange(len(centreline), dtype=np.int32)
    node_grid, _ = geometry.nearest_label_geodesic(road, seeds, labels)
    orphans = int((road & (node_grid < 0)).sum())
    if orphans:
        logger.warning("%d road pixels have no reachable centreline node", orphans)
    return node_grid


def _start_pose(
    centreline: np.ndarray,
    arc: np.ndarray,
    forward_heading: float,
    offset_px: float = 12.0,
) -> StartPose:
    """Anchor the start just past the gate, facing along increasing progress.

    Node 0 is the highest-clearance pixel of geodesic band 0, which is the gate's
    forward lip -- so it sits at progress ~0 *by construction*. Using it (rather than
    whichever node happens to be nearest the detected start pixel) matters: the
    nearest node to a point sitting *on* the gate can just as easily be the last node
    of the lap, at progress 0.998, and then the car's first forward step wraps to 0
    and looks like a completed lap.

    The pose is nudged *offset_px* further along so a spawning car with lateral jitter
    cannot straddle the gate and read progress from the wrong side.

    The heading comes from the centreline tangent, not from the prototype's
    "which side has more open road" scan.
    """
    node = int(np.searchsorted(arc, offset_px, side="left"))
    node = min(node, len(centreline) - 1)
    tangent = geometry.closed_polyline_tangents(centreline)[node]
    heading = float(geometry.unit_vector_to_heading(tangent[0], tangent[1]))

    # Node order follows increasing geodesic distance, so the tangent already points
    # forwards. Cross-check against the gate and flip if they disagree by more than a
    # right angle -- that only happens if the trace started on the far lip of the gate.
    if math.cos(heading - forward_heading) < 0:
        logger.debug("centreline tangent opposed the gate normal; flipping start heading")
        heading = float(geometry.unit_vector_to_heading(-tangent[0], -tangent[1]))
    return StartPose(
        x=float(centreline[node, 0]), y=float(centreline[node, 1]), heading=heading, node=node
    )


# -- cache -----------------------------------------------------------------------


def _cache_key(wall: np.ndarray, cfg: TrackConfig) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(wall).tobytes())
    digest.update(
        json.dumps(
            {
                "version": _CACHE_VERSION,
                "spacing": cfg.centreline_spacing_px,
                "bands": cfg.centreline_bands,
                "smoothing": cfg.smoothing_passes,
                "resmoothing": cfg.resmoothing_passes,
                # The start pose is part of the cached geometry and is detected from the
                # surface image, so pointing at a different surface must invalidate the
                # entry. Only the *path* is hashed, not the pixels: hashing a 1200x800
                # RGB image would force every worker process to decode the backdrop it
                # otherwise never loads, which is the cost the cache exists to avoid.
                # Editing a surface in place while keeping the border mask byte-identical
                # therefore still needs `track.cache_enabled = false` for one run.
                "surface": cfg.surface_image,
            },
            sort_keys=True,
        ).encode()
    )
    return digest.hexdigest()[:16]


def _cache_path(config: Config, wall: np.ndarray) -> Path:
    return config.resolve(config.track.cache_dir) / f"track_{_cache_key(wall, config.track)}.npz"


def _load_cache(config: Config, wall: np.ndarray) -> dict[str, Any] | None:
    path = _cache_path(config, wall)
    if not path.is_file():
        return None
    try:
        with np.load(path) as data:
            return {
                "wall": wall,
                "clearance": data["clearance"].astype(np.float64),
                "centreline": data["centreline"],
                "arc": data["arc"],
                "lap_length_px": float(data["lap_length_px"]),
                "node_grid": data["node_grid"],
                "start": StartPose(
                    x=float(data["start"][0]),
                    y=float(data["start"][1]),
                    heading=float(data["start"][2]),
                    node=int(data["start"][3]),
                ),
            }
    except Exception as exc:
        # Deliberately broad. A cache is an optimisation, and no failure to read one may
        # ever be fatal: re-deriving costs a few seconds, while an exception here kills a
        # training run at startup. The specific case that motivated this is a run killed
        # mid-write, which leaves a truncated .npz and raises `zipfile.BadZipFile` --
        # not an `OSError`, and not something the enumerate-the-exceptions version caught.
        logger.warning("ignoring unreadable track cache %s: %s", path, exc)
        return None


def _save_cache(config: Config, wall: np.ndarray, derived: dict[str, Any]) -> None:
    path = _cache_path(config, wall)
    start: StartPose = derived["start"]
    # Write to a unique temporary file and rename it into place. Two things make this
    # worth the extra lines: a run killed mid-write would otherwise leave a truncated
    # .npz that every later run has to detect and discard, and `-j N` starts N workers
    # that all miss the cache and all try to populate it at once. os.replace is atomic,
    # so the losers of that race simply overwrite an equivalent file.
    temporary = path.with_name(f"{path.stem}.{os.getpid()}.tmp{path.suffix}")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle,
                # float32 halves the largest array; sub-pixel clearance precision is
                # irrelevant to anything that reads it.
                clearance=derived["clearance"].astype(np.float32),
                centreline=derived["centreline"],
                arc=derived["arc"],
                lap_length_px=np.float64(derived["lap_length_px"]),
                node_grid=derived["node_grid"],
                start=np.array([start.x, start.y, start.heading, start.node], dtype=np.float64),
            )
        Path(temporary).replace(path)
        logger.debug("wrote track cache %s", path)
    except OSError as exc:
        logger.warning("could not write track cache %s: %s", path, exc)
        temporary.unlink(missing_ok=True)
