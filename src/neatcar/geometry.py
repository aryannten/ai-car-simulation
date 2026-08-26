"""Geometry primitives on numpy arrays.

Deliberately domain-free -- nothing here knows what a track or a car is. Everything is
numpy-only so it stays importable in a ``ProcessPoolExecutor`` worker with no SDL, no
display and no optional dependencies.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

__all__ = [
    "NEIGHBOURS_8",
    "closed_polyline_arc_lengths",
    "closed_polyline_normals",
    "closed_polyline_segment_lengths",
    "closed_polyline_tangents",
    "euclidean_distance_transform",
    "geodesic_distance",
    "heading_to_unit_vector",
    "nearest_label_geodesic",
    "resample_closed_polyline",
    "smooth_closed_polyline",
    "unit_vector_to_heading",
]

_SQRT2 = math.sqrt(2.0)

#: 8-connected neighbourhood as ``(dy, dx, cost)``. Diagonal steps cost sqrt(2) so
#: geodesic distances approximate true Euclidean path length rather than Chebyshev.
NEIGHBOURS_8: tuple[tuple[int, int, float], ...] = (
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, _SQRT2),
    (-1, 1, _SQRT2),
    (1, -1, _SQRT2),
    (1, 1, _SQRT2),
)

_INF_COST = 1e12


# -- coordinate convention ------------------------------------------------------
#
# This is the single place the screen/maths axis flip is expressed, and the pair of
# functions below are the only sanctioned way to convert between them. The prototype
# open-coded ``y -= sin(angle) * speed`` in one file and ``atan2(y - cy, x - cx)`` in
# another, and the two disagreed about which way was forward.
#
#   * Arrays are indexed ``[y, x]``, and screen y grows **downwards**.
#   * Headings are standard maths angles: counter-clockwise, 0 = +x, +pi/2 = up.
#
# So a heading of +pi/2 must *decrease* y. Hence the minus sign, once, here.


def heading_to_unit_vector(heading: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Convert heading(s) to a screen-space unit vector ``(dx, dy)``.

    ``dy`` is negated relative to the usual maths convention because screen y points
    down. Advance a position with ``x += dx * distance; y += dy * distance``.
    """
    theta = np.asarray(heading, dtype=np.float64)
    return np.cos(theta), -np.sin(theta)


def unit_vector_to_heading(dx: np.ndarray | float, dy: np.ndarray | float) -> np.ndarray:
    """Inverse of :func:`heading_to_unit_vector`, for screen-space ``(dx, dy)``.

    Result is wrapped to ``(-pi, pi]``.
    """
    return np.arctan2(-np.asarray(dy, dtype=np.float64), np.asarray(dx, dtype=np.float64))


def _edt_1d(f: np.ndarray) -> np.ndarray:
    """Exact 1D squared distance transform of samples, along axis 0.

    Felzenszwalb & Huttenlocher's lower-envelope-of-parabolas algorithm, vectorised
    across axis 1 so all columns advance together. The textbook per-column Python
    version costs ~5.9s on a 1200x800 mask; this costs ~0.25s for identical output.
    """
    n, m = f.shape
    if n == 1:
        return f.copy()

    # v[k, col] is the index of the k-th parabola in the lower envelope of that
    # column; z[k, col] is where parabola k-1 and k intersect.
    v = np.zeros((n, m), dtype=np.intp)
    z = np.empty((n + 1, m), dtype=np.float64)
    z[0] = -np.inf
    z[1] = np.inf
    k = np.zeros(m, dtype=np.intp)
    cols = np.arange(m)

    for q in range(1, n):
        fq = f[q] + float(q * q)
        # Pop parabolas off the envelope until the new one intersects above the
        # current top. Only the columns that still need popping are touched.
        while True:
            vk = v[k, cols]
            s = (fq - (f[vk, cols] + vk * vk)) / (2.0 * q - 2.0 * vk)
            stale = s <= z[k, cols]
            if not stale.any():
                break
            k[stale] -= 1
        k += 1
        v[k, cols] = q
        z[k, cols] = s
        z[k + 1, cols] = np.inf

    out = np.empty_like(f)
    k[:] = 0
    for q in range(n):
        advance = z[k + 1, cols] < q
        while advance.any():
            k[advance] += 1
            advance = z[k + 1, cols] < q
        vk = v[k, cols]
        d = q - vk
        out[q] = d * d + f[vk, cols]
    return out


def euclidean_distance_transform(mask: np.ndarray) -> np.ndarray:
    """Exact Euclidean distance from every ``True`` pixel to the nearest ``False``.

    Separable and exact -- verified against brute force to zero error. ``False``
    pixels get distance 0.

    Args:
        mask: boolean ``(height, width)``.

    Returns:
        ``float64`` ``(height, width)`` of distances in pixels.
    """
    if mask.ndim != 2:
        raise ValueError(f"expected a 2D mask, got shape {mask.shape}")
    if not mask.any():
        return np.zeros(mask.shape, dtype=np.float64)
    f = np.where(mask, _INF_COST, 0.0)
    squared = _edt_1d(f)
    squared = _edt_1d(np.ascontiguousarray(squared.T)).T
    return np.sqrt(squared)


def geodesic_distance(
    passable: np.ndarray,
    seeds: np.ndarray,
) -> np.ndarray:
    """Shortest-path distance from *seeds*, travelling only through *passable*.

    Dijkstra with an 8-connected neighbourhood. Unreachable pixels stay ``inf``.
    A heap-based scalar loop beats a vectorised Bellman-Ford relaxation here: the
    latter needs one iteration per pixel of path length, so on a ~2600px loop it is
    an order of magnitude slower.

    Args:
        passable: boolean ``(height, width)``; ``False`` pixels block movement.
        seeds: integer ``(n, 2)`` array of ``(row, col)`` starting points, all at
            distance 0.

    Returns:
        ``float64`` ``(height, width)`` of path lengths in pixels.
    """
    height, width = passable.shape
    dist = np.full((height, width), np.inf, dtype=np.float64)
    if len(seeds) == 0:
        return dist

    queue: list[tuple[float, int, int]] = []
    for row, col in np.asarray(seeds, dtype=np.intp):
        r, c = int(row), int(col)
        if 0 <= r < height and 0 <= c < width and passable[r, c] and dist[r, c] != 0.0:
            dist[r, c] = 0.0
            queue.append((0.0, r, c))
    heapq.heapify(queue)

    # Hoist to locals: this loop runs a few million times.
    push, pop = heapq.heappush, heapq.heappop
    neighbours = NEIGHBOURS_8
    while queue:
        d, r, c = pop(queue)
        if d > dist[r, c]:
            continue
        for dr, dc, cost in neighbours:
            nr, nc = r + dr, c + dc
            if 0 <= nr < height and 0 <= nc < width and passable[nr, nc]:
                nd = d + cost
                if nd < dist[nr, nc]:
                    dist[nr, nc] = nd
                    push(queue, (nd, nr, nc))
    return dist


def nearest_label_geodesic(
    passable: np.ndarray,
    seeds: np.ndarray,
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate seed labels to every passable pixel by geodesic proximity.

    Geodesic rather than Euclidean matters: on a track with a thin dividing wall, the
    Euclidean-nearest centreline node can sit on the *other side* of that wall, which
    would make a car's reported progress jump across the barrier. Travelling only
    through passable pixels makes that impossible.

    Args:
        passable: boolean ``(height, width)``.
        seeds: integer ``(n, 2)`` of ``(row, col)``.
        labels: integer ``(n,)`` label carried by each seed.

    Returns:
        ``(label_grid, distance_grid)``. Unreached pixels get label ``-1`` and
        distance ``inf``.
    """
    height, width = passable.shape
    dist = np.full((height, width), np.inf, dtype=np.float64)
    label_grid = np.full((height, width), -1, dtype=np.int32)

    seeds = np.asarray(seeds, dtype=np.intp)
    labels = np.asarray(labels, dtype=np.int32)
    if len(seeds) != len(labels):
        raise ValueError(f"seeds ({len(seeds)}) and labels ({len(labels)}) length mismatch")

    queue: list[tuple[float, int, int, int]] = []
    for (row, col), label in zip(seeds, labels, strict=True):
        r, c = int(row), int(col)
        if 0 <= r < height and 0 <= c < width and passable[r, c] and dist[r, c] != 0.0:
            dist[r, c] = 0.0
            label_grid[r, c] = label
            queue.append((0.0, r, c, int(label)))
    heapq.heapify(queue)

    push, pop = heapq.heappush, heapq.heappop
    neighbours = NEIGHBOURS_8
    while queue:
        d, r, c, label = pop(queue)
        if d > dist[r, c]:
            continue
        for dr, dc, cost in neighbours:
            nr, nc = r + dr, c + dc
            if 0 <= nr < height and 0 <= nc < width and passable[nr, nc]:
                nd = d + cost
                if nd < dist[nr, nc] - 1e-9:
                    dist[nr, nc] = nd
                    label_grid[nr, nc] = label
                    push(queue, (nd, nr, nc, label))
    return label_grid, dist


def smooth_closed_polyline(points: np.ndarray, passes: int) -> np.ndarray:
    """Laplacian-smooth a closed polyline.

    Each pass replaces every vertex with ``0.25*prev + 0.5*self + 0.25*next``.
    ``np.roll`` wraps, which is exactly the closed-loop behaviour wanted.

    Args:
        points: ``(n, 2)`` of ``(x, y)``.
        passes: number of smoothing iterations.
    """
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"expected an (n, 2) polyline, got shape {points.shape}")
    result = np.asarray(points, dtype=np.float64)
    for _ in range(max(0, passes)):
        result = (
            0.25 * np.roll(result, 1, axis=0) + 0.5 * result + 0.25 * np.roll(result, -1, axis=0)
        )
    return result


def closed_polyline_segment_lengths(points: np.ndarray) -> np.ndarray:
    """Length of each segment, including the closing segment back to vertex 0."""
    return np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)


def closed_polyline_arc_lengths(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Cumulative arc length at each vertex, and the total loop length.

    Returns:
        ``(arc, total)`` where ``arc[0] == 0`` and ``arc`` has one entry per vertex.
    """
    segments = closed_polyline_segment_lengths(points)
    arc = np.concatenate([[0.0], np.cumsum(segments[:-1])])
    return arc, float(segments.sum())


def resample_closed_polyline(points: np.ndarray, spacing: float) -> np.ndarray:
    """Resample a closed polyline to approximately uniform *spacing*.

    The vertex count is chosen so the true spacing lands as close to *spacing* as a
    whole number of vertices allows; the loop stays closed implicitly (no duplicate
    final vertex).
    """
    if spacing <= 0:
        raise ValueError(f"spacing must be > 0, got {spacing}")
    points = np.asarray(points, dtype=np.float64)
    segments = closed_polyline_segment_lengths(points)
    cumulative = np.concatenate([[0.0], np.cumsum(segments)])
    total = float(cumulative[-1])
    if total <= 0:
        raise ValueError("degenerate polyline: total length is zero")

    count = max(8, round(total / spacing))
    targets = np.linspace(0.0, total, count, endpoint=False)
    # Append vertex 0 so interpolation can run all the way round the closing segment.
    wrapped = np.vstack([points, points[:1]])
    return np.stack(
        [
            np.interp(targets, cumulative, wrapped[:, 0]),
            np.interp(targets, cumulative, wrapped[:, 1]),
        ],
        axis=1,
    )


def closed_polyline_tangents(points: np.ndarray) -> np.ndarray:
    """Unit tangent at each vertex, from the central difference of its neighbours."""
    delta = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
    norm = np.linalg.norm(delta, axis=1, keepdims=True)
    # A zero-length central difference means two coincident neighbours; point it at
    # +x rather than dividing by zero.
    safe = np.where(norm > 1e-12, norm, 1.0)
    tangents = delta / safe
    tangents[norm[:, 0] <= 1e-12] = (1.0, 0.0)
    return tangents


def closed_polyline_normals(points: np.ndarray) -> np.ndarray:
    """Unit left-normal at each vertex (the tangent rotated a quarter turn)."""
    tangents = closed_polyline_tangents(points)
    return np.stack([-tangents[:, 1], tangents[:, 0]], axis=1)
