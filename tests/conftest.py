"""Shared fixtures.

Almost every test here runs against a **synthetic ring track** rather than
``assets/track1_border.png``. Three reasons:

* The ring's geometry is known in closed form, so assertions can be exact rather than
  "whatever the pipeline produced last time".
* It is 240x240 instead of 1200x800, so the full derivation -- EDT, Dijkstra, centreline
  trace, per-pixel labelling -- takes a fraction of a second and can be a session
  fixture.
* The suite then passes in a checkout with no assets at all, which is what lets CI
  install the package rather than the repository.

``tests/test_assets.py`` and ``tests/test_track.py`` do touch the real files, guarded by
:func:`requires_bundled_assets`.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from neatcar import geometry
from neatcar.config import (
    Config,
    FitnessConfig,
    PathConfig,
    SensorConfig,
    SimConfig,
    TrackConfig,
)
from neatcar.track import StartPose, Track

# -- the ring ---------------------------------------------------------------------------

#: Ring dimensions, in pixels. The road is 30px wide, which is 2.5x the car's width, so a
#: competent policy can lap it but a careless one cannot.
RING_SIZE = 240
RING_CENTRE = 119.5
RING_INNER = 60.0
RING_OUTER = 90.0
#: Centreline radius, and the lap length that follows from it.
RING_RADIUS = (RING_INNER + RING_OUTER) / 2.0
RING_LAP_PX = 2.0 * math.pi * RING_RADIUS


def ring_wall_mask(
    size: int = RING_SIZE,
    inner: float = RING_INNER,
    outer: float = RING_OUTER,
) -> np.ndarray:
    """Boolean ``(size, size)`` wall mask for an annular road. ``True`` is wall."""
    ys, xs = np.mgrid[0:size, 0:size]
    radius = np.hypot(xs - RING_CENTRE, ys - RING_CENTRE)
    road = (radius >= inner) & (radius <= outer)
    return ~road


def corridor_wall_mask(
    height: int = 80, width: int = 200, top: int = 30, bottom: int = 50
) -> np.ndarray:
    """A straight horizontal corridor of road, walls everywhere else.

    Used where a test needs a wall in a known place -- sensor ranges, collision -- and
    the ring's curvature would only get in the way.
    """
    wall = np.ones((height, width), dtype=bool)
    wall[top:bottom, :] = False
    return wall


def corridor_track(wall: np.ndarray | None = None, *, midline_y: float = 40.0) -> Track:
    """Wrap a corridor mask in a :class:`Track` without running the derivation.

    A corridor is not a closed loop, so :meth:`Track.from_config` correctly refuses it --
    but :mod:`neatcar.car` only ever asks a track ``is_wall``, and a straight corridor
    puts walls at exactly known coordinates in a way no derived ring can. The centreline
    is a real polyline down the middle of the road, so progress and clearance queries
    still answer sensibly; it is simply traversed there and back rather than round.
    """
    wall = corridor_wall_mask() if wall is None else wall
    road = ~wall
    _height, width = wall.shape
    xs = np.linspace(width * 0.1, width * 0.9, 8)
    centreline = np.stack([xs, np.full(8, midline_y)], axis=1)
    arc, lap_length = geometry.closed_polyline_arc_lengths(centreline)

    # Nearest node by horizontal position, which for a straight corridor is the whole
    # story. Off-road pixels are -1, as everywhere else.
    columns = np.arange(width, dtype=np.float64)
    nearest = np.abs(columns[:, None] - xs[None, :]).argmin(axis=1).astype(np.int32)
    node_grid = np.where(road, nearest[None, :], -1).astype(np.int32)

    return Track(
        wall=wall,
        clearance=geometry.euclidean_distance_transform(road),
        centreline=centreline,
        arc=arc,
        lap_length_px=lap_length,
        node_grid=node_grid,
        start=StartPose(x=float(xs[0]), y=midline_y, heading=0.0, node=0),
    )


def write_mask_png(mask: np.ndarray, path: Path) -> Path:
    """Write a boolean wall mask as a PNG in the polarity the loader expects.

    Bright is wall, dark is road -- stated in :func:`neatcar.assets.load_bool_mask` and
    reproduced here so the fixture cannot silently disagree with it.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.where(mask, 255, 0).astype(np.uint8), mode="L").save(path)
    return path


def ring_config(root: Path, **track_overrides: object) -> Config:
    """A config anchored at *root*, expecting ``border.png`` to be a ring mask.

    ``surface_image`` deliberately points at a file that does not exist: start detection
    then falls back to the highest-clearance road pixel, which for a perfect annulus is
    reproducible. ``tests/test_track.py`` covers the start-line detection path
    separately, with a surface written for the purpose.

    Any :class:`TrackConfig` field can be overridden by keyword, including the ones set
    here -- the defaults are merged rather than passed positionally, so a caller can ask
    for a different frame size or a real surface image without a duplicate-keyword clash.
    """
    settings: dict[str, object] = {
        "surface_image": "no-surface.png",
        "border_image": "border.png",
        "width": RING_SIZE,
        "height": RING_SIZE,
        # 120 bands over a ~471px lap is a band every ~4px: fine enough to trace the
        # ring, coarse enough that every band is populated.
        "centreline_bands": 120,
        "cache_dir": ".cache",
    }
    settings.update(track_overrides)
    return Config(
        paths=PathConfig(root=str(root)),
        track=TrackConfig(**settings),  # type: ignore[arg-type]
        # 1500 steps is 25 simulated seconds, comfortably more than three laps of a
        # 471px ring, and short enough that a stuck test fails quickly.
        sim=SimConfig(max_steps=1500, max_steps_per_car=1500),
    )


# -- fixtures ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def ring_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Directory holding a ring ``border.png`` and a writable geometry cache."""
    root = tmp_path_factory.mktemp("ring")
    write_mask_png(ring_wall_mask(), root / "border.png")
    return root


@pytest.fixture(scope="session")
def config(ring_root: Path) -> Config:
    """Session config for the ring track. Frozen, so sharing it is safe."""
    return ring_config(ring_root)


@pytest.fixture(scope="session")
def track(config: Config) -> Track:
    """The derived ring geometry, built once for the whole session.

    ``Track`` is frozen but its arrays are not, so tests must treat this as read-only.
    A test that needs to mutate geometry should build its own via
    :func:`neatcar.track.Track.from_config`.
    """
    return Track.from_config(config)


@pytest.fixture
def fresh_config(tmp_path: Path) -> Config:
    """A per-test ring config with its own root, for anything that writes to disk."""
    write_mask_png(ring_wall_mask(), tmp_path / "border.png")
    return ring_config(tmp_path)


@pytest.fixture
def no_jitter_config(config: Config) -> Config:
    """The ring config with spawn jitter explicitly off, so episodes are pure."""
    return replace(config, sim=replace(config.sim, start_jitter_px=0.0, start_jitter_deg=0.0))


@pytest.fixture
def fitness_config() -> FitnessConfig:
    """Default reward shaping, named so tests read as statements about the contract."""
    return FitnessConfig()


@pytest.fixture
def sensors() -> SensorConfig:
    return SensorConfig()


# -- helpers ------------------------------------------------------------------------------


def requires_bundled_assets(config: Config) -> None:
    """Skip a test when the repository's own assets are not present.

    The package is installable without them, and the suite should pass in that state.
    """
    for name in ("surface_image", "border_image"):
        path = config.resolve(getattr(config.track, name))
        if not path.is_file():
            pytest.skip(f"bundled asset missing: {path}")


def ring_angle(x: float | np.ndarray, y: float | np.ndarray) -> np.ndarray:
    """Maths-convention angle of a point about the ring centre, in radians.

    Screen y points down, so the sign is flipped -- the same convention
    :func:`neatcar.geometry.unit_vector_to_heading` enforces.
    """
    return np.arctan2(-(np.asarray(y) - RING_CENTRE), np.asarray(x) - RING_CENTRE)
