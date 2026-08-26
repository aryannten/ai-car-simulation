"""Car physics, sensors and collision -- vectorised across the whole population.

Three deliberate departures from the prototype:

**Per-second units.** Every rate here is per second and is multiplied by ``dt`` at the
point of use. The prototype wrote ``self.speed += throttle * 0.5`` with no ``dt``, so
the car's actual acceleration was a function of how fast the renderer happened to be
running.

**One car object, N cars.** State is ``(N,)`` numpy arrays and one call steps the whole
fleet. The prototype ray-cast in an interpreted per-car loop -- 100 cars x 5 rays x 40
steps of scalar Python per frame.

**No pygame.** Collision is a rotated-rectangle probe against the wall mask instead of
``pygame.mask.from_surface`` overlap, which keeps the core importable headless.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from neatcar.config import CarConfig, SensorConfig
from neatcar.geometry import heading_to_unit_vector
from neatcar.track import Track

__all__ = ["CarState", "body_probe_offsets", "cast_rays", "collides", "observe"]


# -- sensors ---------------------------------------------------------------------


def cast_rays(
    x: np.ndarray,
    y: np.ndarray,
    heading: np.ndarray,
    track: Track,
    cfg: SensorConfig,
) -> np.ndarray:
    """Ray-cast distance sensors for ``n`` cars at once.

    Every ray for every car is sampled in a single ``(n, sensors, samples)`` pass and
    the first wall hit is found with ``argmax``, so the cost is one numpy traversal
    rather than ``n * sensors * samples`` interpreted iterations.

    Args:
        x, y, heading: ``(n,)`` car poses.
        track: supplies the wall mask.
        cfg: ray angles, range and sampling step.

    Returns:
        ``(n, len(cfg.angles_deg))`` distances normalised to ``[0, 1]``, where 1 means
        the ray reached its maximum range without hitting anything.
    """
    n = len(x)
    num_sensors = len(cfg.angles_deg)
    if n == 0:
        return np.zeros((0, num_sensors), dtype=np.float64)

    angles = np.deg2rad(np.asarray(cfg.angles_deg, dtype=np.float64))
    # (n, sensors): each car's heading offset by each fixed sensor angle.
    ray_heading = heading[:, None] + angles[None, :]
    dx, dy = heading_to_unit_vector(ray_heading)

    # Sample from the car's own centre outwards. A car whose centre is already inside
    # a wall reports 0 on every ray, which is the honest reading for a wreck.
    steps = np.arange(cfg.num_samples, dtype=np.float64) * cfg.step_px
    px = x[:, None, None] + dx[:, :, None] * steps[None, None, :]
    py = y[:, None, None] + dy[:, :, None] * steps[None, None, :]

    blocked = track.is_wall(px, py)
    hit_anywhere = blocked.any(axis=2)
    first_hit = np.where(hit_anywhere, blocked.argmax(axis=2), cfg.num_samples - 1)

    distance = first_hit.astype(np.float64) * cfg.step_px
    return np.clip(distance / cfg.max_range_px, 0.0, 1.0)


def observe(
    x: np.ndarray,
    y: np.ndarray,
    heading: np.ndarray,
    speed: np.ndarray,
    track: Track,
    sensors: SensorConfig,
    car: CarConfig,
) -> np.ndarray:
    """Build the observation matrix handed to the policies.

    Returns ``(n, sensors.observation_size)``: normalised ray distances, optionally
    followed by normalised speed. Without the speed term the network has to control
    throttle with no idea how fast it is already going.
    """
    rays = cast_rays(x, y, heading, track, sensors)
    if not sensors.include_speed:
        return rays
    normalised_speed = np.clip(speed / car.max_speed_px_s, -1.0, 1.0)
    return np.concatenate([rays, normalised_speed[:, None]], axis=1)


# -- collision -------------------------------------------------------------------


def body_probe_offsets(cfg: CarConfig) -> np.ndarray:
    """Probe points covering the car's footprint, in body coordinates.

    Body frame is ``(forward, left)`` in pixels. The four corners plus the centre plus
    *collision_edge_samples* interior points along each edge; that is enough to catch a
    wall thinner than the car, which corner-only probing would drive straight through.

    Returns:
        ``(p, 2)`` offsets.
    """
    half_length = cfg.length_px / 2.0
    half_width = cfg.width_px / 2.0
    points: list[tuple[float, float]] = [(0.0, 0.0)]
    for forward in (-half_length, half_length):
        for left in (-half_width, half_width):
            points.append((forward, left))

    extra = cfg.collision_edge_samples
    if extra > 0:
        fractions = np.linspace(-1.0, 1.0, extra + 2)[1:-1]
        for t in fractions:
            # Along the two long edges...
            points.append((t * half_length, -half_width))
            points.append((t * half_length, half_width))
            # ...and the two short ones.
            points.append((-half_length, t * half_width))
            points.append((half_length, t * half_width))
    return np.asarray(points, dtype=np.float64)


def probe_points(
    x: np.ndarray, y: np.ndarray, heading: np.ndarray, offsets: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate body-frame *offsets* into world space for ``n`` cars.

    Returns ``(px, py)``, each ``(n, p)``.
    """
    forward_x, forward_y = heading_to_unit_vector(heading)
    # Left of a heading is that heading plus a quarter turn.
    left_x, left_y = heading_to_unit_vector(heading + math.pi / 2.0)
    along = offsets[None, :, 0]
    across = offsets[None, :, 1]
    px = x[:, None] + along * forward_x[:, None] + across * left_x[:, None]
    py = y[:, None] + along * forward_y[:, None] + across * left_y[:, None]
    return px, py


def collides(
    x: np.ndarray, y: np.ndarray, heading: np.ndarray, track: Track, offsets: np.ndarray
) -> np.ndarray:
    """``(n,)`` boolean: does each car's footprint overlap a wall?"""
    if len(x) == 0:
        return np.zeros(0, dtype=bool)
    px, py = probe_points(x, y, heading, offsets)
    return track.is_wall(px, py).any(axis=1)


# -- state ------------------------------------------------------------------------


@dataclass(slots=True)
class CarState:
    """Mutable population state.

    Every field is declared here. The prototype conjured ``prev_track_angle``,
    ``angular_progress`` and ``_last_checked_progress`` into existence mid-run behind
    ``hasattr`` checks, which made the real state of a car impossible to read off.
    """

    x: np.ndarray
    y: np.ndarray
    heading: np.ndarray
    speed: np.ndarray
    alive: np.ndarray
    crashed: np.ndarray
    steps: np.ndarray
    distance_px: np.ndarray
    speed_sum: np.ndarray
    offsets: np.ndarray = field(repr=False)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    @property
    def num_alive(self) -> int:
        return int(self.alive.sum())

    @classmethod
    def spawn(
        cls,
        count: int,
        track: Track,
        car: CarConfig,
        *,
        jitter_px: float = 0.0,
        jitter_deg: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> CarState:
        """Create *count* cars at the track's start pose.

        Jitter is applied laterally (across the road, never along it) so no car is
        nudged past the start gate, and to the heading. Zero jitter -- the default --
        makes an episode a pure function of the policies.
        """
        generator = rng if rng is not None else np.random.default_rng(0)
        x = np.full(count, track.start.x, dtype=np.float64)
        y = np.full(count, track.start.y, dtype=np.float64)
        heading = np.full(count, track.start.heading, dtype=np.float64)

        if jitter_px > 0 and count > 1:
            left_x, left_y = heading_to_unit_vector(heading + math.pi / 2.0)
            lateral = generator.uniform(-jitter_px, jitter_px, count)
            lateral[0] = 0.0  # keep one car exactly on the reference pose
            x = x + lateral * left_x
            y = y + lateral * left_y
        if jitter_deg > 0 and count > 1:
            offset = np.deg2rad(generator.uniform(-jitter_deg, jitter_deg, count))
            offset[0] = 0.0
            heading = heading + offset

        return cls(
            x=x,
            y=y,
            heading=heading,
            speed=np.zeros(count, dtype=np.float64),
            alive=np.ones(count, dtype=bool),
            crashed=np.zeros(count, dtype=bool),
            steps=np.zeros(count, dtype=np.int64),
            distance_px=np.zeros(count, dtype=np.float64),
            speed_sum=np.zeros(count, dtype=np.float64),
            offsets=body_probe_offsets(car),
        )

    def advance(
        self,
        steering: np.ndarray,
        throttle: np.ndarray,
        car: CarConfig,
        dt: float,
        *,
        active: np.ndarray,
    ) -> None:
        """Integrate one step of *dt* seconds for the cars selected by *active*.

        *steering* and *throttle* are ``(len(active),)`` in ``[-1, 1]``; anything a
        policy returns outside that range is clipped rather than trusted.
        """
        if len(active) == 0:
            return
        steering = np.clip(np.asarray(steering, dtype=np.float64), -1.0, 1.0)
        throttle = np.clip(np.asarray(throttle, dtype=np.float64), -1.0, 1.0)

        speed = self.speed[active]
        # Braking is stronger than acceleration, as on a real car.
        rate = np.where(throttle >= 0.0, car.accel_px_s2, car.brake_px_s2)
        speed = speed + throttle * rate * dt
        speed = speed - speed * car.drag_per_s * dt
        speed = np.clip(speed, car.min_speed_px_s, car.max_speed_px_s)

        # Steering authority falls away with speed, so a stationary car cannot
        # pirouette. Without this, spinning on the spot is a viable strategy for
        # dodging the stagnation check.
        speed_fraction = np.clip(speed / car.max_speed_px_s, 0.0, 1.0)
        authority = speed_fraction**car.steer_speed_exponent
        yaw_rate = np.deg2rad(car.max_yaw_rate_deg_s) * steering * authority
        heading = self.heading[active] + yaw_rate * dt

        # The screen/maths axis flip lives in heading_to_unit_vector and nowhere else.
        dx, dy = heading_to_unit_vector(heading)
        travelled = speed * dt

        self.speed[active] = speed
        self.heading[active] = heading
        self.x[active] = self.x[active] + dx * travelled
        self.y[active] = self.y[active] + dy * travelled
        self.distance_px[active] += np.abs(travelled)
        self.speed_sum[active] += speed
        self.steps[active] += 1

    def mean_speed(self) -> np.ndarray:
        """Average speed over each car's lifetime, 0 for cars that never stepped."""
        return np.divide(
            self.speed_sum,
            self.steps,
            out=np.zeros_like(self.speed_sum),
            where=self.steps > 0,
        )
