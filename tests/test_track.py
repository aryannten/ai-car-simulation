"""Tests for :mod:`neatcar.track`.

The derivation pipeline is six stages deep and every one of them can fail quietly, so
these tests assert the *invariants each stage exists to establish* rather than golden
numbers:

* the centreline is a closed loop, entirely on road, uniformly spaced;
* every road pixel is labelled with a centreline node, so no car can drive into a region
  where progress is undefined;
* progress increases monotonically along the direction of travel -- the property the
  whole fitness contract rests on;
* the start pose faces along increasing progress;
* nothing about it depends on the loop being centred in the frame, which is exactly what
  the prototype's angle-about-the-image-centre measure required.

Most of it runs against the synthetic ring from ``conftest`` because the ring's geometry
is known in closed form.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from neatcar import geometry
from neatcar.config import Config
from neatcar.track import StartPose, Track, TrackError, _chord_lengths, _snap_to_road_centre
from tests.conftest import (
    RING_CENTRE,
    RING_LAP_PX,
    RING_RADIUS,
    corridor_wall_mask,
    requires_bundled_assets,
    ring_angle,
    ring_config,
    ring_wall_mask,
    write_mask_png,
)

# -- the centreline ------------------------------------------------------------------------


def test_centreline_is_a_closed_loop(track: Track) -> None:
    """First and last node are one spacing apart, not coincident.

    A duplicated closing vertex would make one arc-length segment zero and put two nodes
    at the same progress.
    """
    closing = float(np.linalg.norm(track.centreline[0] - track.centreline[-1]))
    assert closing == pytest.approx(6.0, rel=0.25)
    assert not np.allclose(track.centreline[0], track.centreline[-1])


def test_every_centreline_node_is_on_road(track: Track) -> None:
    """Smoothing pulls the polyline towards the inside of corners; it must not pull it
    off the road, or the reference line the cars are scored against is unreachable."""
    on_wall = track.is_wall(track.centreline[:, 0], track.centreline[:, 1])
    assert not on_wall.any(), f"{int(on_wall.sum())} of {track.num_nodes} nodes on a wall"


def test_centreline_is_uniformly_spaced(track: Track) -> None:
    segments = geometry.closed_polyline_segment_lengths(track.centreline)
    assert segments.mean() == pytest.approx(6.0, rel=0.1)
    assert segments.std() < 0.25
    assert segments.min() > 4.0


def test_centreline_follows_the_ring_radius(track: Track) -> None:
    """The ring's centreline is a circle of known radius, so this is checkable exactly.

    Laplacian smoothing shrinks a closed curve, which is the one systematic error here;
    a couple of pixels on a 75px radius is the expected magnitude.
    """
    radii = np.hypot(track.centreline[:, 0] - RING_CENTRE, track.centreline[:, 1] - RING_CENTRE)
    assert radii.mean() == pytest.approx(RING_RADIUS, abs=3.0)
    assert radii.std() < 1.5


def test_lap_length_matches_the_rings_circumference(track: Track) -> None:
    assert track.lap_length_px == pytest.approx(RING_LAP_PX, rel=0.05)
    assert track.lap_length_px == pytest.approx(float(track.arc[-1] + 6.0), rel=0.25)


def test_arc_lengths_are_strictly_increasing(track: Track) -> None:
    assert track.arc[0] == 0.0
    assert (np.diff(track.arc) > 0).all()
    assert track.arc[-1] < track.lap_length_px


def test_node_count_is_consistent_with_spacing(track: Track) -> None:
    assert track.num_nodes == pytest.approx(track.lap_length_px / 6.0, abs=1.0)


# -- the progress field ---------------------------------------------------------------------


def test_every_road_pixel_has_a_centreline_node(track: Track) -> None:
    """An unlabelled road pixel is a place a car can drive to and score nothing.

    The labelling is a geodesic flood from the centreline nodes over the road mask, so
    the only way to be unlabelled is to be in a region walled off from the racing line.
    """
    road = ~track.wall
    unlabelled = int((road & (track.node_grid < 0)).sum())
    assert unlabelled == 0, f"{unlabelled} of {int(road.sum())} road pixels unlabelled"


def test_wall_pixels_are_not_labelled(track: Track) -> None:
    assert (track.node_grid[track.wall] == -1).all()


def test_node_labels_are_in_range(track: Track) -> None:
    labels = track.node_grid[~track.wall]
    assert labels.min() >= 0
    assert labels.max() == track.num_nodes - 1


def test_each_centreline_node_labels_its_own_pixel(track: Track) -> None:
    """Node ``i`` must map back to itself, or progress is offset from the reference line.

    This is the strongest single check on the labelling: it fails if the flood's seed
    ordering, the rounding in :meth:`Track.node_at`, or the ``[y, x]`` indexing is wrong.
    """
    nodes = track.node_at(track.centreline[:, 0], track.centreline[:, 1])
    assert nodes.tolist() == list(range(track.num_nodes))


def test_progress_is_monotone_along_the_centreline(track: Track) -> None:
    progress = track.progress_at(track.centreline[:, 0], track.centreline[:, 1])
    assert progress[0] == pytest.approx(0.0)
    assert (np.diff(progress) > 0).all()
    assert progress.max() < 1.0


def test_progress_is_monotone_off_the_racing_line(track: Track) -> None:
    """A car does not drive down the exact centreline, so monotonicity has to survive
    lateral offset. Sub-pixel backsteps in corners are harmless -- the fitness high-water
    mark absorbs them -- but a systematic reversal would not be.
    """
    normals = geometry.closed_polyline_normals(track.centreline)
    for offset in (-10.0, 10.0):
        shifted = track.centreline + normals * offset
        assert not track.is_wall(shifted[:, 0], shifted[:, 1]).any()
        progress = track.progress_at(shifted[:, 0], shifted[:, 1])
        backsteps = int((np.diff(progress) < 0).sum())
        assert backsteps <= 2, f"{backsteps} backsteps at {offset:+.0f}px offset"


def test_progress_spans_the_whole_lap(track: Track) -> None:
    progress = track.progress_at(track.centreline[:, 0], track.centreline[:, 1])
    assert progress.min() == pytest.approx(0.0)
    assert progress.max() > 0.95


def test_progress_advances_in_the_direction_of_travel(track: Track) -> None:
    """Stepping a few pixels along the start heading must increase progress.

    "Forwards" is fixed by which side of the gate the geodesic flood is seeded from, and
    the start heading comes from the centreline tangent. If those two ever disagreed,
    every car would spawn facing backwards and the whole population would score zero --
    which looks exactly like a broken fitness function.
    """
    start = track.start
    dx, dy = geometry.heading_to_unit_vector(start.heading)
    ahead = track.progress_at(np.array([start.x + dx * 6.0]), np.array([start.y + dy * 6.0]))[0]
    here = track.progress_at(np.array([start.x]), np.array([start.y]))[0]
    assert ahead > here


# -- the start pose -------------------------------------------------------------------------


def test_start_is_on_road_and_in_the_middle_of_it(track: Track) -> None:
    assert not track.is_wall(np.array([track.start.x]), np.array([track.start.y]))[0]
    # The ring's road is 30px wide, so its centre has 15px of clearance.
    assert track.clearance_at(np.array([track.start.x]), np.array([track.start.y]))[0] > 12.0


def test_start_heading_comes_from_the_centreline_tangent(track: Track) -> None:
    """Not from the prototype's "which side has more open road" scan, which was fragile.

    Checked as an exact identity rather than a tolerance: the heading *is* the tangent,
    computed the same way, so anything other than equality means a flip was applied.
    """
    tangent = track.tangent_at_node(np.array([track.start.node]))[0]
    expected = float(geometry.unit_vector_to_heading(tangent[0], tangent[1]))
    assert track.start.heading == pytest.approx(expected)


def test_start_heading_is_tangential_to_the_ring(track: Track) -> None:
    """On a circle the tangent is perpendicular to the radius, so this is closed-form."""
    radial = float(ring_angle(track.start.x, track.start.y))
    # Either tangential direction is a right angle from the radius; the sign is fixed by
    # the gate, and checked separately by the progress-advances test.
    assert abs(math.cos(track.start.heading - radial)) == pytest.approx(0.0, abs=0.15)


def test_start_sits_just_after_the_gate_not_just_before_it(track: Track) -> None:
    """The failure mode ``_start_pose`` exists to avoid.

    The node nearest a point *on* the gate can just as easily be the last node of the
    lap, at progress 0.998. A car spawned there wraps to 0 on its first forward step and
    banks a phantom lap.
    """
    progress = track.progress_at(np.array([track.start.x]), np.array([track.start.y]))[0]
    assert 0.0 < progress < 0.1
    assert track.start.node < track.num_nodes // 4


# -- queries --------------------------------------------------------------------------------


def test_out_of_bounds_counts_as_wall(track: Track) -> None:
    """Cars leave the frame, and a car off the edge of the world has crashed."""
    xs = np.array([-1.0, 0.0, float(track.width), 1e6, -1e6])
    ys = np.array([0.0, -1.0, 0.0, 0.0, 0.0])
    assert track.is_wall(xs, ys).all()


def test_is_wall_broadcasts(track: Track) -> None:
    result = track.is_wall(np.array([[10.0, 20.0], [30.0, 40.0]]), np.array([[10.0], [30.0]]))
    assert result.shape == (2, 2)


def test_queries_accept_scalars(track: Track) -> None:
    assert track.is_wall(np.float64(0.0), np.float64(0.0)).item() is True
    assert float(track.clearance_at(np.float64(RING_CENTRE), np.float64(RING_CENTRE))) == 0.0


def test_dimensions_come_from_the_mask(track: Track, config: Config) -> None:
    assert (track.width, track.height) == (config.track.width, config.track.height)
    assert track.wall.shape == (config.track.height, config.track.width)


def test_off_road_progress_does_not_raise(track: Track) -> None:
    """Documented behaviour: ``-1`` labels read as 0.0 rather than indexing out of range."""
    centre = np.array([RING_CENTRE])
    assert track.progress_at(centre, centre)[0] == 0.0


# -- independence from framing --------------------------------------------------------------


def test_derivation_does_not_require_a_centred_loop(tmp_path: Path) -> None:
    """Prototype defect 2, directly.

    The old fitness measured the angle swept about the *image centre*, so it was only
    meaningful for a ring centred in frame. Nothing in this pipeline knows where the
    frame's centre is. The ring here is pushed into a corner and squashed into a
    non-square frame; the derived lap length must still match its true circumference.
    """
    height, width = 200, 320
    radius, inner, outer = 55.0, 40.0, 70.0
    cx, cy = 80.0, 75.0
    ys, xs = np.mgrid[0:height, 0:width]
    distance = np.hypot(xs - cx, ys - cy)
    wall = ~((distance >= inner) & (distance <= outer))

    write_mask_png(wall, tmp_path / "border.png")
    config = ring_config(tmp_path, width=width, height=height, centreline_bands=100)
    track = Track.from_config(config)

    assert track.lap_length_px == pytest.approx(2.0 * math.pi * radius, rel=0.06)
    progress = track.progress_at(track.centreline[:, 0], track.centreline[:, 1])
    assert (np.diff(progress) > 0).all()
    assert int(((~track.wall) & (track.node_grid < 0)).sum()) == 0


# -- start-line detection -------------------------------------------------------------------


def test_start_line_pattern_overrides_the_clearance_fallback(tmp_path: Path) -> None:
    """With a surface image, the start comes from the checkered pattern on it.

    The pattern is found as very-dark pixels in the bottom third of the frame, so the
    blob is painted at the bottom of the ring. Without it, the fallback picks the
    highest-clearance road pixel, which on a perfect annulus is a tie broken by
    row-major order -- somewhere near the top.
    """
    write_mask_png(ring_wall_mask(), tmp_path / "border.png")

    surface = np.full((240, 240, 3), 128, dtype=np.uint8)
    blob_x, blob_y = int(RING_CENTRE), int(RING_CENTRE + RING_RADIUS)
    surface[blob_y - 6 : blob_y + 7, blob_x - 6 : blob_x + 7] = 0
    Image.fromarray(surface, mode="RGB").save(tmp_path / "surface.png")

    config = ring_config(tmp_path, surface_image="surface.png")
    track = Track.from_config(config)

    # Start is nudged ~12px along the centreline from the gate, so allow a short arc.
    distance = math.hypot(track.start.x - blob_x, track.start.y - blob_y)
    assert distance < 30.0, f"start {distance:.0f}px from the painted start line"


def test_a_surface_with_no_start_pattern_falls_back(tmp_path: Path) -> None:
    """A plain asphalt surface must not break derivation, only the start's precision."""
    write_mask_png(ring_wall_mask(), tmp_path / "border.png")
    surface = np.full((240, 240, 3), 128, dtype=np.uint8)
    Image.fromarray(surface, mode="RGB").save(tmp_path / "surface.png")

    track = Track.from_config(ring_config(tmp_path, surface_image="surface.png"))
    assert not track.is_wall(np.array([track.start.x]), np.array([track.start.y]))[0]


def test_load_surface_attaches_the_backdrop(tmp_path: Path) -> None:
    write_mask_png(ring_wall_mask(), tmp_path / "border.png")
    Image.fromarray(np.full((240, 240, 3), 90, dtype=np.uint8), mode="RGB").save(
        tmp_path / "surface.png"
    )
    config = ring_config(tmp_path, surface_image="surface.png")

    assert Track.from_config(config).surface is None
    with_surface = Track.from_config(config, load_surface=True).surface
    assert with_surface is not None
    assert with_surface.shape == (240, 240, 3)


# -- the cache ------------------------------------------------------------------------------


def test_cache_is_written_and_reused(fresh_config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    """The second construction must not re-derive.

    Proven by breaking the derivation rather than by timing it: if ``_derive`` is called
    at all the test fails, which is unambiguous in a way a stopwatch is not.
    """
    first = Track.from_config(fresh_config)
    cached_files = list((fresh_config.resolve(fresh_config.track.cache_dir)).glob("track_*.npz"))
    assert len(cached_files) == 1

    def explode(*args: object, **kwargs: object) -> dict[str, object]:
        raise AssertionError("re-derived a cached track")

    monkeypatch.setattr("neatcar.track._derive", explode)
    second = Track.from_config(fresh_config)

    assert second.lap_length_px == pytest.approx(first.lap_length_px)
    assert second.centreline == pytest.approx(first.centreline)
    assert second.arc == pytest.approx(first.arc)
    assert np.array_equal(second.node_grid, first.node_grid)
    assert second.start == first.start
    # Clearance is stored as float32 to halve the file; sub-pixel precision is irrelevant
    # to every consumer, but the round-trip should still be tight.
    assert second.clearance == pytest.approx(first.clearance, abs=1e-3)


def test_cache_key_tracks_the_derivation_parameters(fresh_config: Config) -> None:
    Track.from_config(fresh_config)
    finer = replace(fresh_config, track=replace(fresh_config.track, centreline_spacing_px=4.0))
    Track.from_config(finer)

    cache_dir = fresh_config.resolve(fresh_config.track.cache_dir)
    assert len(list(cache_dir.glob("track_*.npz"))) == 2


def test_cache_key_tracks_the_surface_image(fresh_config: Config) -> None:
    """The start pose is detected from the surface and then cached with the geometry.

    Pointing at a different surface therefore has to invalidate the entry, or a track
    would keep the start line of the surface it was first derived with.
    """
    Track.from_config(fresh_config)
    other = replace(fresh_config, track=replace(fresh_config.track, surface_image="other.png"))
    Track.from_config(other)

    cache_dir = fresh_config.resolve(fresh_config.track.cache_dir)
    assert len(list(cache_dir.glob("track_*.npz"))) == 2


def test_cache_key_tracks_the_mask_itself(fresh_config: Config, tmp_path: Path) -> None:
    Track.from_config(fresh_config)
    write_mask_png(ring_wall_mask(inner=50.0, outer=85.0), tmp_path / "border.png")
    Track.from_config(fresh_config)

    cache_dir = fresh_config.resolve(fresh_config.track.cache_dir)
    assert len(list(cache_dir.glob("track_*.npz"))) == 2


def test_a_corrupt_cache_is_ignored_not_fatal(
    fresh_config: Config, caplog: pytest.LogCaptureFixture
) -> None:
    """A truncated ``.npz`` from a killed run must not poison every future run."""
    Track.from_config(fresh_config)
    cache_file = next((fresh_config.resolve(fresh_config.track.cache_dir)).glob("track_*.npz"))
    cache_file.write_bytes(b"PK\x03\x04 truncated")

    with caplog.at_level("WARNING"):
        track = Track.from_config(fresh_config)
    assert track.num_nodes > 8
    assert "unreadable track cache" in caplog.text


def test_cache_can_be_disabled(fresh_config: Config) -> None:
    config = replace(fresh_config, track=replace(fresh_config.track, cache_enabled=False))
    Track.from_config(config)
    assert not (config.resolve(config.track.cache_dir)).exists()


# -- gate construction ----------------------------------------------------------------------


def test_the_gate_is_laid_across_the_road_not_along_it() -> None:
    """``_chord_lengths`` is what fixes "forwards"; the shortest chord crosses the road.

    Asserted on the chord *length* rather than the winning angle. Integer rasterisation
    makes a band of near-perpendicular angles tie at the same pixel count -- 74 degrees
    and 90 degrees both clear 19 pixels across a 20px corridor -- and ``argmin`` breaks
    the tie by angle order. That is why the gate is rasterised 3px thick: it has to seal
    the road even when laid down a few degrees off square.

    The count is 19 rather than 20 because the function sums *clear* steps in each
    direction: probing from the corridor's midline gives 10 clear steps one way and 9 the
    other before a wall.
    """
    wall = corridor_wall_mask(height=80, width=200, top=30, bottom=50)
    angles = np.deg2rad(np.arange(0.0, 180.0, 2.0))
    chords = _chord_lengths(wall, x=100, y=40, angles=angles, max_probe=40)

    assert chords.min() == pytest.approx(19.0)
    # Along the corridor nothing blocks either ray, so both run out the probe budget.
    assert chords.max() == pytest.approx(80.0)

    best = float(angles[int(np.argmin(chords))])
    assert abs(math.sin(best)) > 0.9, f"gate {math.degrees(best):.0f}deg is not across the road"


def test_snapping_breaks_clearance_ties_by_proximity() -> None:
    """On a constant-width road every midline pixel has the same clearance.

    A plain ``argmax`` would return whichever tied pixel comes first in row-major order,
    which can be an entire window away from the start/finish line that was just detected
    on the surface image. The snap has to move the point *across* the road, not along it.
    """
    wall = corridor_wall_mask(height=80, width=200, top=30, bottom=50)
    road = ~wall
    clearance = geometry.euclidean_distance_transform(road)

    x, y = _snap_to_road_centre(100, 31, road, clearance, window=15)

    assert road[y, x]
    assert clearance[y, x] >= clearance[road].max() - 0.5
    assert x == 100, "moved along the road instead of across it"
    assert abs(y - 40) <= 1


def test_snapping_with_no_road_nearby_is_an_error() -> None:
    wall = corridor_wall_mask(height=80, width=200, top=30, bottom=50)
    road = ~wall
    clearance = geometry.euclidean_distance_transform(road)
    with pytest.raises(TrackError, match="no road pixel within"):
        _snap_to_road_centre(100, 5, road, clearance, window=10)


def test_an_open_field_is_rejected_not_silently_derived(tmp_path: Path) -> None:
    """A mask that is road everywhere has no road cross-section and no centreline.

    Failing loudly here is the point: the overwhelmingly likely cause is inverted mask
    polarity, and the alternative is a run that trains for hours against nonsense
    geometry. The wall here is a 2px frame, just enough that
    :func:`~neatcar.assets.load_bool_mask`'s "some wall, some road" check passes and the
    rejection has to come from the gate stage.
    """
    wall = np.zeros((240, 240), dtype=bool)
    wall[:2, :] = wall[-2:, :] = wall[:, :2] = wall[:, -2:] = True
    write_mask_png(wall, tmp_path / "border.png")

    with pytest.raises(TrackError, match="road cross-section"):
        Track.from_config(ring_config(tmp_path))


def test_a_track_that_is_not_one_loop_is_rejected(tmp_path: Path) -> None:
    """Two disjoint circuits: whichever one the gate misses has undefined progress.

    A few pixels sealed off by mask noise are only warned about -- no car can reach them
    either -- but half the road being unreachable means the geodesic ordering the fitness
    function depends on simply does not cover the track.
    """
    height, width = 240, 480
    ys, xs = np.mgrid[0:height, 0:width]
    road = np.zeros((height, width), dtype=bool)
    for cx in (120.0, 360.0):
        radius = np.hypot(xs - cx, ys - 120.0)
        road |= (radius >= 60.0) & (radius <= 90.0)
    write_mask_png(~road, tmp_path / "border.png")

    with pytest.raises(TrackError, match="not a single closed loop"):
        Track.from_config(ring_config(tmp_path, width=width, height=height))


# -- the bundled track ----------------------------------------------------------------------


@pytest.mark.slow
def test_the_bundled_track_derives_and_is_lappable() -> None:
    """The real asset, at full resolution. Slow because the derivation is a few seconds.

    Everything the ring tests assert has to hold here too -- the ring exists so that
    failures are diagnosable, not so that the real track goes unchecked.
    """
    config = Config.default()
    requires_bundled_assets(config)
    track = Track.from_config(config)

    assert not track.is_wall(track.centreline[:, 0], track.centreline[:, 1]).any()
    assert int(((~track.wall) & (track.node_grid < 0)).sum()) == 0
    assert track.node_at(track.centreline[:, 0], track.centreline[:, 1]).tolist() == list(
        range(track.num_nodes)
    )

    progress = track.progress_at(track.centreline[:, 0], track.centreline[:, 1])
    assert (np.diff(progress) > 0).all()
    assert track.lap_length_px > 1000.0

    assert isinstance(track.start, StartPose)
    assert not track.is_wall(np.array([track.start.x]), np.array([track.start.y]))[0]
    dx, dy = geometry.heading_to_unit_vector(track.start.heading)
    ahead = track.progress_at(
        np.array([track.start.x + dx * 8.0]), np.array([track.start.y + dy * 8.0])
    )
    assert ahead[0] > track.progress_at(np.array([track.start.x]), np.array([track.start.y]))[0]
