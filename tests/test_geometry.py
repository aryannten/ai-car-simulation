"""Tests for :mod:`neatcar.geometry`.

The distance transform is checked against brute force rather than against a golden file:
it is claimed to be *exact*, and an exact algorithm can be compared to the definition.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from neatcar import geometry

# -- the axis convention ----------------------------------------------------------------
#
# This is the single most bug-prone thing in the package. Arrays are indexed [y, x] with
# screen y growing downwards, while headings are maths angles (counter-clockwise, 0 = +x).
# The prototype open-coded the reconciliation in two files and they disagreed.


def test_heading_zero_points_along_positive_x() -> None:
    dx, dy = geometry.heading_to_unit_vector(0.0)
    assert dx == pytest.approx(1.0)
    assert dy == pytest.approx(0.0)


def test_quarter_turn_points_up_the_screen() -> None:
    """+pi/2 must *decrease* y, because screen y points down."""
    dx, dy = geometry.heading_to_unit_vector(math.pi / 2.0)
    assert dx == pytest.approx(0.0, abs=1e-12)
    assert dy == pytest.approx(-1.0)


def test_negative_quarter_turn_points_down_the_screen() -> None:
    _, dy = geometry.heading_to_unit_vector(-math.pi / 2.0)
    assert dy == pytest.approx(1.0)


def test_heading_round_trip() -> None:
    headings = np.linspace(-math.pi + 1e-9, math.pi, 37)
    dx, dy = geometry.heading_to_unit_vector(headings)
    assert geometry.unit_vector_to_heading(dx, dy) == pytest.approx(headings)


def test_heading_vectorises_over_arrays() -> None:
    dx, dy = geometry.heading_to_unit_vector(np.zeros(5))
    assert dx.shape == (5,)
    assert dy.shape == (5,)


# -- distance transform -----------------------------------------------------------------


def _brute_force_edt(mask: np.ndarray) -> np.ndarray:
    """The definition: distance from each True pixel to the nearest False pixel."""
    ys, xs = np.nonzero(~mask)
    if len(ys) == 0:
        return np.full(mask.shape, np.inf)
    grid_y, grid_x = np.mgrid[0 : mask.shape[0], 0 : mask.shape[1]]
    distances = np.hypot(
        grid_y[..., None] - ys[None, None, :], grid_x[..., None] - xs[None, None, :]
    )
    return np.where(mask, distances.min(axis=2), 0.0)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_edt_is_exact_against_brute_force(seed: int) -> None:
    rng = np.random.default_rng(seed)
    mask = rng.random((37, 41)) > 0.25
    assert geometry.euclidean_distance_transform(mask) == pytest.approx(_brute_force_edt(mask))


def test_edt_of_a_disc_matches_the_closed_form() -> None:
    """A disc of radius r has clearance r - d at distance d from its centre."""
    size, centre, radius = 81, 40.0, 30.0
    ys, xs = np.mgrid[0:size, 0:size]
    distance_from_centre = np.hypot(xs - centre, ys - centre)
    mask = distance_from_centre <= radius

    clearance = geometry.euclidean_distance_transform(mask)
    # The exact transform measures to the nearest *background pixel centre*, which sits
    # just outside the rasterised edge, so allow a pixel of slack.
    interior = mask & (distance_from_centre < radius - 2.0)
    expected = radius - distance_from_centre[interior]
    assert clearance[interior] == pytest.approx(expected, abs=1.5)


def test_edt_zero_on_background_pixels() -> None:
    mask = np.zeros((8, 8), dtype=bool)
    mask[2:6, 2:6] = True
    clearance = geometry.euclidean_distance_transform(mask)
    assert (clearance[~mask] == 0.0).all()
    assert (clearance[mask] > 0.0).all()


def test_edt_of_an_empty_mask_is_all_zero() -> None:
    assert (geometry.euclidean_distance_transform(np.zeros((5, 5), dtype=bool)) == 0.0).all()


def test_edt_rejects_non_2d_input() -> None:
    with pytest.raises(ValueError, match="2D mask"):
        geometry.euclidean_distance_transform(np.ones((3, 3, 3), dtype=bool))


def test_edt_handles_a_single_row() -> None:
    mask = np.array([[True, True, False, True]])
    result = geometry.euclidean_distance_transform(mask)
    assert result.ravel() == pytest.approx([2.0, 1.0, 0.0, 1.0])


# -- geodesic distance -------------------------------------------------------------------


def test_geodesic_distance_on_open_ground_is_euclidean_ish() -> None:
    """With nothing in the way, an 8-connected walk approximates straight-line distance."""
    passable = np.ones((41, 41), dtype=bool)
    dist = geometry.geodesic_distance(passable, np.array([[20, 20]]))
    ys, xs = np.mgrid[0:41, 0:41]
    euclidean = np.hypot(ys - 20, xs - 20)
    # Chamfer error: an 8-connected metric overestimates by up to ~8% off-axis.
    assert (dist >= euclidean - 1e-9).all()
    assert (dist <= euclidean * 1.09 + 1e-9).all()


def test_geodesic_distance_goes_around_a_wall() -> None:
    passable = np.ones((21, 21), dtype=bool)
    passable[:, 10] = False
    passable[20, 10] = True  # a single gap at the bottom
    dist = geometry.geodesic_distance(passable, np.array([[0, 0]]))
    # Reaching (0, 20) has to detour all the way down and back up, not cross directly.
    assert dist[0, 20] > 40.0
    assert np.isfinite(dist[0, 20])


def test_geodesic_distance_leaves_unreachable_regions_infinite() -> None:
    passable = np.zeros((10, 10), dtype=bool)
    passable[0:3, 0:3] = True
    passable[7:10, 7:10] = True
    dist = geometry.geodesic_distance(passable, np.array([[0, 0]]))
    assert np.isfinite(dist[0:3, 0:3]).all()
    assert np.isinf(dist[7:10, 7:10]).all()


def test_geodesic_distance_ignores_seeds_that_are_not_passable() -> None:
    passable = np.zeros((5, 5), dtype=bool)
    dist = geometry.geodesic_distance(passable, np.array([[2, 2]]))
    assert np.isinf(dist).all()


def test_geodesic_distance_with_no_seeds_is_all_infinite() -> None:
    dist = geometry.geodesic_distance(np.ones((4, 4), dtype=bool), np.zeros((0, 2), dtype=int))
    assert np.isinf(dist).all()


# -- label propagation -------------------------------------------------------------------


def test_nearest_label_splits_a_corridor_between_two_seeds() -> None:
    passable = np.ones((3, 21), dtype=bool)
    labels, dist = geometry.nearest_label_geodesic(
        passable, np.array([[1, 0], [1, 20]]), np.array([10, 20])
    )
    assert labels[1, 0] == 10
    assert labels[1, 20] == 20
    assert labels[1, 2] == 10
    assert labels[1, 18] == 20
    assert dist[1, 0] == 0.0


def test_nearest_label_will_not_cross_a_wall() -> None:
    """The reason this is geodesic and not Euclidean.

    Two seeds sit two pixels apart with a wall between them. Euclidean nearest would put
    the pixel next to seed A on seed B's side of the barrier; geodesic cannot.
    """
    passable = np.ones((9, 9), dtype=bool)
    passable[:, 4] = False
    labels, _ = geometry.nearest_label_geodesic(
        passable, np.array([[4, 3], [4, 5]]), np.array([0, 1])
    )
    assert (labels[:, :4][labels[:, :4] >= 0] == 0).all()
    assert (labels[:, 5:][labels[:, 5:] >= 0] == 1).all()


def test_nearest_label_marks_unreached_pixels_minus_one() -> None:
    passable = np.zeros((6, 6), dtype=bool)
    passable[0:2, 0:2] = True
    passable[4:6, 4:6] = True
    labels, _ = geometry.nearest_label_geodesic(passable, np.array([[0, 0]]), np.array([7]))
    assert (labels[4:6, 4:6] == -1).all()


def test_nearest_label_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="length mismatch"):
        geometry.nearest_label_geodesic(
            np.ones((3, 3), dtype=bool), np.array([[0, 0], [1, 1]]), np.array([0])
        )


# -- polylines ----------------------------------------------------------------------------


def _circle(count: int, radius: float = 50.0) -> np.ndarray:
    angle = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)
    return np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)


def test_smoothing_preserves_a_circle_up_to_shrinkage() -> None:
    """Laplacian smoothing is shape-preserving on a circle; it only shrinks the radius.

    The shrinkage is analytic: one pass scales an ``n``-gon's radius by
    ``0.5 + 0.5*cos(2*pi/n)``, so the total after ``p`` passes is that to the ``p``-th
    power. Pinning the number down matters because the centreline derivation smooths
    twice, and unbounded shrinkage would pull the racing line off the road.
    """
    count, radius, passes = 64, 50.0, 10
    circle = _circle(count, radius)
    smoothed = geometry.smooth_closed_polyline(circle, passes=passes)

    radii = np.linalg.norm(smoothed, axis=1)
    expected = radius * (0.5 + 0.5 * math.cos(2.0 * math.pi / count)) ** passes
    assert radii.std() < 1e-9
    assert radii.mean() == pytest.approx(expected)
    assert radii.mean() == pytest.approx(48.81, abs=0.01)


def test_smoothing_zero_passes_is_the_identity() -> None:
    circle = _circle(16)
    assert geometry.smooth_closed_polyline(circle, passes=0) == pytest.approx(circle)


def test_smoothing_wraps_around_the_closing_segment() -> None:
    """Vertex 0's neighbours are vertex 1 and vertex n-1, not just vertex 1."""
    points = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 3.0]])
    smoothed = geometry.smooth_closed_polyline(points, passes=1)
    assert smoothed[0, 1] == pytest.approx(0.75)  # 0.25*3.0 from the wrapped neighbour


def test_smoothing_rejects_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"\(n, 2\) polyline"):
        geometry.smooth_closed_polyline(np.zeros((4, 3)), passes=1)


def test_arc_lengths_of_a_circle_approach_its_circumference() -> None:
    circle = _circle(360, radius=100.0)
    arc, total = geometry.closed_polyline_arc_lengths(circle)
    assert arc[0] == 0.0
    assert (np.diff(arc) > 0).all()
    assert total == pytest.approx(2.0 * math.pi * 100.0, rel=1e-4)


def test_arc_lengths_include_the_closing_segment_in_the_total() -> None:
    square = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    arc, total = geometry.closed_polyline_arc_lengths(square)
    assert total == pytest.approx(40.0)
    assert arc == pytest.approx([0.0, 10.0, 20.0, 30.0])


def test_resampling_produces_uniform_spacing() -> None:
    resampled = geometry.resample_closed_polyline(_circle(17, radius=80.0), spacing=5.0)
    segments = geometry.closed_polyline_segment_lengths(resampled)
    assert segments.std() < 0.05
    assert segments.mean() == pytest.approx(5.0, rel=0.02)


def test_resampling_keeps_the_loop_closed_without_duplicating_a_vertex() -> None:
    resampled = geometry.resample_closed_polyline(_circle(40), spacing=4.0)
    assert not np.allclose(resampled[0], resampled[-1])
    closing = np.linalg.norm(resampled[0] - resampled[-1])
    assert closing == pytest.approx(4.0, rel=0.1)


def test_resampling_never_returns_fewer_than_eight_vertices() -> None:
    tiny = geometry.resample_closed_polyline(_circle(8, radius=1.0), spacing=100.0)
    assert len(tiny) == 8


def test_resampling_rejects_non_positive_spacing() -> None:
    with pytest.raises(ValueError, match="spacing must be > 0"):
        geometry.resample_closed_polyline(_circle(8), spacing=0.0)


def test_resampling_rejects_a_degenerate_polyline() -> None:
    with pytest.raises(ValueError, match="total length is zero"):
        geometry.resample_closed_polyline(np.zeros((8, 2)), spacing=1.0)


def test_tangents_are_unit_length_and_follow_vertex_order() -> None:
    circle = _circle(64, radius=30.0)
    tangents = geometry.closed_polyline_tangents(circle)
    assert np.linalg.norm(tangents, axis=1) == pytest.approx(np.ones(64))
    # Vertex order runs counter-clockwise in (x, y), so at (r, 0) the tangent is +y.
    assert tangents[0] == pytest.approx([0.0, 1.0], abs=1e-2)


def test_tangents_survive_coincident_neighbours() -> None:
    points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
    tangents = geometry.closed_polyline_tangents(points)
    assert np.isfinite(tangents).all()
    assert np.linalg.norm(tangents, axis=1) == pytest.approx(np.ones(4))


def test_normals_are_perpendicular_to_tangents() -> None:
    circle = _circle(32, radius=12.0)
    tangents = geometry.closed_polyline_tangents(circle)
    normals = geometry.closed_polyline_normals(circle)
    assert (tangents * normals).sum(axis=1) == pytest.approx(np.zeros(32), abs=1e-12)
    assert np.linalg.norm(normals, axis=1) == pytest.approx(np.ones(32))
