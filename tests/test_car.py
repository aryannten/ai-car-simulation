"""Tests for :mod:`neatcar.car`.

Two prototype defects are pinned down here, and they are the two that produce plausible
but wrong behaviour rather than an exception:

* **The screen/maths axis flip.** Arrays are ``[y, x]`` with screen y growing downwards,
  headings are maths angles growing counter-clockwise. So a heading of ``+pi/2`` moves the
  car *up* the screen, towards smaller y. The prototype open-coded this in two files and
  they disagreed.
* **Per-second units.** Every rate is multiplied by ``dt`` at the point of use. The
  prototype wrote ``self.speed += throttle * 0.5``, so its cars accelerated harder on a
  fast machine.

The integrator is explicit Euler, so its error is analytic and the ``dt`` tests assert the
exact discretisation rather than a hand-tuned tolerance.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from neatcar.car import (
    CarState,
    body_probe_offsets,
    cast_rays,
    collides,
    observe,
    probe_points,
)
from neatcar.config import CarConfig, SensorConfig
from neatcar.track import Track
from tests.conftest import corridor_track, corridor_wall_mask

DT = 1.0 / 60.0

#: No drag and a modest acceleration, so displacement has a closed form. The default
#: config's drag is deliberately strong enough to bound top speed, which is right for
#: driving and wrong for arithmetic.
FRICTIONLESS = CarConfig(drag_per_s=0.0, accel_px_s2=100.0, max_speed_px_s=1000.0)


def _one_car(x: float, y: float, heading: float, speed: float = 0.0) -> CarState:
    return CarState(
        x=np.array([x]),
        y=np.array([y]),
        heading=np.array([heading]),
        speed=np.array([speed]),
        alive=np.ones(1, dtype=bool),
        crashed=np.zeros(1, dtype=bool),
        steps=np.zeros(1, dtype=np.int64),
        distance_px=np.zeros(1, dtype=np.float64),
        speed_sum=np.zeros(1, dtype=np.float64),
        offsets=body_probe_offsets(CarConfig()),
    )


ALL = np.array([0])


# -- the axis flip ---------------------------------------------------------------------------


def test_heading_zero_drives_along_positive_x() -> None:
    state = _one_car(100.0, 100.0, 0.0)
    state.advance(np.zeros(1), np.ones(1), FRICTIONLESS, DT, active=ALL)

    # v = a*dt after one step; the step moves v*dt.
    expected = FRICTIONLESS.accel_px_s2 * DT * DT
    assert state.x[0] == pytest.approx(100.0 + expected)
    assert state.y[0] == pytest.approx(100.0)


def test_heading_quarter_turn_drives_up_the_screen() -> None:
    """The sign flip, stated as plainly as it can be: ``+pi/2`` *decreases* y.

    Get this backwards and everything still runs -- cars drive, sensors read, fitness
    accumulates -- but the whole simulation is mirrored, and the bug only shows up as
    cars that inexplicably prefer one direction round the track.
    """
    state = _one_car(100.0, 100.0, math.pi / 2.0)
    state.advance(np.zeros(1), np.ones(1), FRICTIONLESS, DT, active=ALL)

    expected = FRICTIONLESS.accel_px_s2 * DT * DT
    assert state.x[0] == pytest.approx(100.0)
    assert state.y[0] == pytest.approx(100.0 - expected)


def test_heading_negative_quarter_turn_drives_down_the_screen() -> None:
    state = _one_car(100.0, 100.0, -math.pi / 2.0)
    state.advance(np.zeros(1), np.ones(1), FRICTIONLESS, DT, active=ALL)
    assert state.y[0] > 100.0


def test_heading_pi_drives_along_negative_x() -> None:
    state = _one_car(100.0, 100.0, math.pi)
    state.advance(np.zeros(1), np.ones(1), FRICTIONLESS, DT, active=ALL)
    assert state.x[0] < 100.0
    assert state.y[0] == pytest.approx(100.0, abs=1e-12)


def test_the_car_travels_the_distance_it_records() -> None:
    """``distance_px`` must be the length of the path actually taken."""
    state = _one_car(100.0, 100.0, 1.0)
    for _ in range(20):
        state.advance(np.zeros(1), np.ones(1), FRICTIONLESS, DT, active=ALL)
    straight_line = math.hypot(state.x[0] - 100.0, state.y[0] - 100.0)
    assert state.distance_px[0] == pytest.approx(straight_line)


# -- per-second units ------------------------------------------------------------------------


def test_speed_is_acceleration_times_elapsed_time() -> None:
    """One second of full throttle at 100 px/s^2 reaches 100 px/s, whatever ``dt`` is."""
    for dt in (1.0 / 30.0, 1.0 / 60.0, 1.0 / 240.0):
        state = _one_car(0.0, 0.0, 0.0)
        for _ in range(round(1.0 / dt)):
            state.advance(np.zeros(1), np.ones(1), FRICTIONLESS, dt, active=ALL)
        assert state.speed[0] == pytest.approx(FRICTIONLESS.accel_px_s2)


def test_euler_displacement_matches_its_closed_form() -> None:
    """Explicit Euler over-shoots the analytic ``a*T^2/2`` by exactly ``a*T*dt/2``.

    Asserting the exact discretisation rather than a tolerance means this test fails if
    ``dt`` is applied twice, not at all, or to the wrong term -- each of which changes the
    error's dependence on ``dt``.
    """
    accel, total_time = FRICTIONLESS.accel_px_s2, 1.0
    analytic = accel * total_time**2 / 2.0

    for dt in (1.0 / 30.0, 1.0 / 60.0, 1.0 / 240.0):
        state = _one_car(0.0, 0.0, 0.0)
        for _ in range(round(total_time / dt)):
            state.advance(np.zeros(1), np.ones(1), FRICTIONLESS, dt, active=ALL)
        assert state.x[0] == pytest.approx(analytic + accel * total_time * dt / 2.0)


def test_halving_dt_halves_the_integration_error() -> None:
    """First-order convergence, which is what "frame-rate independent" actually buys.

    The prototype's constants were per *frame*, so this ratio would have been 2.0 the
    other way round: half the step meant half the acceleration.
    """
    analytic = FRICTIONLESS.accel_px_s2 / 2.0

    def error(dt: float) -> float:
        state = _one_car(0.0, 0.0, 0.0)
        for _ in range(round(1.0 / dt)):
            state.advance(np.zeros(1), np.ones(1), FRICTIONLESS, dt, active=ALL)
        return abs(float(state.x[0]) - analytic)

    coarse, fine = error(1.0 / 60.0), error(1.0 / 120.0)
    assert fine == pytest.approx(coarse / 2.0, rel=1e-6)


def test_yaw_rate_is_per_second() -> None:
    """At full speed and full lock the car turns ``max_yaw_rate_deg_s`` degrees a second."""
    car = replace(FRICTIONLESS, max_yaw_rate_deg_s=180.0, steer_speed_exponent=0.0)
    state = _one_car(100.0, 100.0, 0.0, speed=car.max_speed_px_s)
    for _ in range(60):
        state.advance(np.ones(1), np.zeros(1), car, DT, active=ALL)
    assert math.degrees(state.heading[0]) == pytest.approx(180.0)


def test_positive_steering_turns_counter_clockwise() -> None:
    car = replace(FRICTIONLESS, steer_speed_exponent=0.0)
    state = _one_car(100.0, 100.0, 0.0, speed=car.max_speed_px_s)
    state.advance(np.ones(1), np.zeros(1), car, DT, active=ALL)
    assert state.heading[0] > 0.0


# -- speed limits and drag -------------------------------------------------------------------


def test_speed_is_clipped_to_the_configured_range() -> None:
    car = CarConfig()
    state = _one_car(100.0, 100.0, 0.0)
    for _ in range(600):
        state.advance(np.zeros(1), np.ones(1), car, DT, active=ALL)
    assert state.speed[0] <= car.max_speed_px_s

    for _ in range(600):
        state.advance(np.zeros(1), -np.ones(1), car, DT, active=ALL)
    assert state.speed[0] >= car.min_speed_px_s


def test_drag_settles_speed_at_the_documented_equilibrium() -> None:
    """``v_eq = throttle * accel / drag``, the relation the config docstring promises.

    It is worth pinning because the prototype's ratio put the equilibrium at 3x its own
    speed cap, so every throttle above 0.31 settled at top speed and two thirds of the
    network's control range did nothing at all.

    The documented formula is the continuous-time limit; Euler settles a factor of
    ``(1 - drag*dt)`` below it, which is 3.3% at 60Hz. Both are asserted -- the exact
    discrete fixed point, and its convergence to the documented value -- so the docstring
    stays honest as a rule for choosing constants without pretending to be exact.
    """
    car = CarConfig(accel_px_s2=600.0, drag_per_s=2.0, max_speed_px_s=1000.0)
    throttle = 0.4
    continuous = throttle * car.accel_px_s2 / car.drag_per_s

    settled = []
    for dt in (1.0 / 60.0, 1.0 / 600.0):
        state = _one_car(0.0, 0.0, 0.0)
        for _ in range(round(20.0 / dt)):  # 20s is 40 drag time constants
            state.advance(np.zeros(1), np.full(1, throttle), car, dt, active=ALL)
        assert state.speed[0] == pytest.approx(continuous * (1.0 - car.drag_per_s * dt))
        settled.append(float(state.speed[0]))

    assert abs(settled[1] - continuous) < abs(settled[0] - continuous) / 9.0


def test_braking_uses_the_brake_rate_not_the_acceleration_rate() -> None:
    """Reverse throttle must be scaled by ``brake_px_s2``, as on a real car."""
    car = replace(FRICTIONLESS, accel_px_s2=600.0, brake_px_s2=840.0)
    accelerating = _one_car(0.0, 0.0, 0.0)
    accelerating.advance(np.zeros(1), np.ones(1), car, DT, active=ALL)

    braking = _one_car(0.0, 0.0, 0.0, speed=200.0)
    braking.advance(np.zeros(1), -np.ones(1), car, DT, active=ALL)

    gained = float(accelerating.speed[0])
    lost = 200.0 - float(braking.speed[0])
    assert lost == pytest.approx(gained * car.brake_px_s2 / car.accel_px_s2)


def test_a_stationary_car_cannot_pirouette() -> None:
    """The anti-cheat property in the physics, complementing the one in the fitness.

    Steering authority scales with speed, so spinning on the spot is not available as a
    way to look busy while going nowhere.
    """
    state = _one_car(100.0, 100.0, 0.0)
    state.advance(np.ones(1), np.zeros(1), CarConfig(), DT, active=ALL)
    assert state.heading[0] == pytest.approx(0.0)


def test_policy_outputs_are_clipped_not_trusted() -> None:
    """A NEAT genome with no output activation can emit anything at all."""
    sane = _one_car(0.0, 0.0, 0.0)
    sane.advance(np.ones(1), np.ones(1), FRICTIONLESS, DT, active=ALL)

    wild = _one_car(0.0, 0.0, 0.0)
    wild.advance(np.full(1, 50.0), np.full(1, 50.0), FRICTIONLESS, DT, active=ALL)

    assert wild.speed[0] == pytest.approx(sane.speed[0])
    assert wild.heading[0] == pytest.approx(sane.heading[0])


# -- the active subset -----------------------------------------------------------------------


def test_only_active_cars_are_integrated() -> None:
    """Retired cars must be frozen, not merely ignored, or their final pose drifts."""
    state = CarState.spawn(3, corridor_track(), CarConfig())
    state.x[:] = [10.0, 20.0, 30.0]
    state.advance(np.zeros(1), np.ones(1), FRICTIONLESS, DT, active=np.array([1]))

    assert state.x[0] == 10.0
    assert state.x[2] == 30.0
    assert state.x[1] > 20.0
    assert state.steps.tolist() == [0, 1, 0]


def test_advancing_no_cars_is_a_no_op() -> None:
    state = _one_car(100.0, 100.0, 0.0)
    state.advance(np.zeros(0), np.zeros(0), FRICTIONLESS, DT, active=np.zeros(0, dtype=int))
    assert state.x[0] == 100.0
    assert state.steps[0] == 0


def test_mean_speed_is_zero_before_the_first_step() -> None:
    state = CarState.spawn(4, corridor_track(), CarConfig())
    assert state.mean_speed().tolist() == [0.0, 0.0, 0.0, 0.0]


def test_mean_speed_averages_over_a_cars_own_lifetime() -> None:
    state = _one_car(0.0, 0.0, 0.0)
    for _ in range(10):
        state.advance(np.zeros(1), np.ones(1), FRICTIONLESS, DT, active=ALL)
    assert state.mean_speed()[0] == pytest.approx(state.speed_sum[0] / 10.0)


# -- sensors ---------------------------------------------------------------------------------


def test_ray_readings_are_normalised_wall_distances() -> None:
    """Exact values, because the corridor's walls are at known integer rows.

    Sampling starts at the car's centre and steps 2px, so a wall 11px away is first seen
    at the 12px sample. The left ray looks up the screen (``+90`` degrees is ``-y``) at a
    wall 11px away; the right ray looks down at one 10px away.
    """
    track = corridor_track()
    sensors = SensorConfig(angles_deg=(90.0, 0.0, -90.0), max_range_px=200.0, step_px=2.0)
    rays = cast_rays(np.array([100.0]), np.array([40.0]), np.array([0.0]), track, sensors)

    assert rays.shape == (1, 3)
    assert rays[0, 0] == pytest.approx(12.0 / 200.0)  # up: wall at y=29
    assert rays[0, 2] == pytest.approx(10.0 / 200.0)  # down: wall at y=50


def test_an_unobstructed_ray_reads_one() -> None:
    track = corridor_track()
    sensors = SensorConfig(angles_deg=(0.0,), max_range_px=20.0, step_px=2.0)
    rays = cast_rays(np.array([100.0]), np.array([40.0]), np.array([0.0]), track, sensors)
    assert rays[0, 0] == pytest.approx(1.0)


def test_the_frame_edge_reads_as_a_wall() -> None:
    """A car approaching the edge of the world must see it coming."""
    track = corridor_track()
    sensors = SensorConfig(angles_deg=(0.0,), max_range_px=200.0, step_px=2.0)
    rays = cast_rays(np.array([100.0]), np.array([40.0]), np.array([0.0]), track, sensors)
    assert rays[0, 0] == pytest.approx(100.0 / 200.0)  # width 200, so x=200 is off-frame


def test_a_car_inside_a_wall_reads_zero_everywhere() -> None:
    """Documented behaviour: sampling starts at the car's own centre.

    Zero on every ray is the honest reading for a wreck, and it gives the network an
    unambiguous signal rather than a stale one.
    """
    track = corridor_track()
    sensors = SensorConfig()
    rays = cast_rays(np.array([100.0]), np.array([10.0]), np.array([0.0]), track, sensors)
    assert rays[0] == pytest.approx(np.zeros(len(sensors.angles_deg)))


def test_sensor_angles_are_relative_to_the_heading() -> None:
    """Turn the car around and the left and right readings swap."""
    track = corridor_track()
    sensors = SensorConfig(angles_deg=(90.0, -90.0), max_range_px=200.0, step_px=2.0)
    forward = cast_rays(np.array([100.0]), np.array([40.0]), np.array([0.0]), track, sensors)
    reversed_ = cast_rays(np.array([100.0]), np.array([40.0]), np.array([math.pi]), track, sensors)
    assert reversed_[0, 0] == pytest.approx(forward[0, 1])
    assert reversed_[0, 1] == pytest.approx(forward[0, 0])


def test_readings_stay_in_the_unit_interval(track: Track) -> None:
    sensors = SensorConfig()
    rng = np.random.default_rng(0)
    x = rng.uniform(0, track.width, 50)
    y = rng.uniform(0, track.height, 50)
    heading = rng.uniform(-math.pi, math.pi, 50)

    rays = cast_rays(x, y, heading, track, sensors)
    assert rays.shape == (50, len(sensors.angles_deg))
    assert (rays >= 0.0).all() and (rays <= 1.0).all()


def test_casting_for_an_empty_fleet_returns_an_empty_matrix() -> None:
    track = corridor_track()
    sensors = SensorConfig()
    rays = cast_rays(np.zeros(0), np.zeros(0), np.zeros(0), track, sensors)
    assert rays.shape == (0, len(sensors.angles_deg))


# -- observations ----------------------------------------------------------------------------


def test_observation_ends_with_normalised_speed() -> None:
    track = corridor_track()
    sensors, car = SensorConfig(include_speed=True), CarConfig()
    obs = observe(
        np.array([100.0]),
        np.array([40.0]),
        np.array([0.0]),
        np.array([car.max_speed_px_s / 2.0]),
        track,
        sensors,
        car,
    )
    assert obs.shape == (1, sensors.observation_size)
    assert obs[0, -1] == pytest.approx(0.5)


def test_observation_size_follows_the_config() -> None:
    track = corridor_track()
    car = CarConfig()
    with_speed = SensorConfig(angles_deg=(-45.0, 0.0, 45.0), include_speed=True)
    without = replace(with_speed, include_speed=False)

    args = (np.array([100.0]), np.array([40.0]), np.array([0.0]), np.array([0.0]), track)
    assert observe(*args, with_speed, car).shape == (1, 4)
    assert observe(*args, without, car).shape == (1, 3)
    assert with_speed.observation_size == 4
    assert without.observation_size == 3


# -- collision -------------------------------------------------------------------------------


def test_probe_offsets_cover_the_footprint() -> None:
    car = CarConfig(length_px=24.0, width_px=12.0, collision_edge_samples=2)
    offsets = body_probe_offsets(car)

    # centre + 4 corners + 4 per edge sample
    assert offsets.shape == (13, 2)
    assert (np.abs(offsets[:, 0]) <= car.length_px / 2.0 + 1e-9).all()
    assert (np.abs(offsets[:, 1]) <= car.width_px / 2.0 + 1e-9).all()
    assert (offsets[0] == 0.0).all()


def test_probe_offsets_shrink_to_corners_when_edge_sampling_is_off() -> None:
    offsets = body_probe_offsets(CarConfig(collision_edge_samples=0))
    assert offsets.shape == (5, 2)


def test_probe_points_rotate_with_the_heading() -> None:
    """Left of a heading is a quarter turn from it, which is up-screen at heading 0."""
    offsets = np.array([[0.0, 6.0]])  # 6px to the car's left
    px, py = probe_points(np.array([100.0]), np.array([100.0]), np.array([0.0]), offsets)
    assert px[0, 0] == pytest.approx(100.0)
    assert py[0, 0] == pytest.approx(94.0)


def test_a_car_in_the_middle_of_the_road_does_not_collide() -> None:
    track = corridor_track()
    offsets = body_probe_offsets(CarConfig())
    assert not collides(np.array([100.0]), np.array([40.0]), np.array([0.0]), track, offsets)[0]


def test_a_car_overlapping_a_wall_collides() -> None:
    track = corridor_track()
    offsets = body_probe_offsets(CarConfig())
    # Half the car's width is 6px, so a centre 3px from the wall puts its flank inside it.
    assert collides(np.array([100.0]), np.array([33.0]), np.array([0.0]), track, offsets)[0]


def test_collision_accounts_for_the_cars_rotation() -> None:
    """Sideways in a 20px corridor, a 24px-long car cannot fit.

    The prototype used ``pygame.mask.from_surface`` on a rotated sprite for this. Doing it
    geometrically is what keeps the core importable without a video device -- and it has
    to give the same answer, including the part where orientation matters.
    """
    track = corridor_track()
    offsets = body_probe_offsets(CarConfig())
    along = collides(np.array([100.0]), np.array([40.0]), np.array([0.0]), track, offsets)
    across = collides(
        np.array([100.0]), np.array([40.0]), np.array([math.pi / 2.0]), track, offsets
    )
    assert not along[0]
    assert across[0]


def test_edge_samples_catch_a_wall_the_corners_straddle() -> None:
    """A wall thinner than the car is exactly what corner-only probing drives through.

    The stripe here sits 4px ahead of the car's centre, between the centre probe and the
    front corners, so only the edge samples can see it.
    """
    wall = corridor_wall_mask()
    wall[30:50, 104] = True
    track = corridor_track(wall)

    thorough = body_probe_offsets(CarConfig(collision_edge_samples=2))
    corners_only = body_probe_offsets(CarConfig(collision_edge_samples=0))
    at = (np.array([100.0]), np.array([40.0]), np.array([0.0]))

    assert collides(*at, track, thorough)[0]
    assert not collides(*at, track, corners_only)[0]


def test_collision_for_an_empty_fleet_is_empty() -> None:
    track = corridor_track()
    offsets = body_probe_offsets(CarConfig())
    assert collides(np.zeros(0), np.zeros(0), np.zeros(0), track, offsets).shape == (0,)


# -- spawning --------------------------------------------------------------------------------


def test_spawn_puts_every_car_at_the_start_pose(track: Track) -> None:
    state = CarState.spawn(5, track, CarConfig())

    assert len(state) == 5
    assert (state.x == track.start.x).all()
    assert (state.y == track.start.y).all()
    assert (state.heading == track.start.heading).all()
    assert (state.speed == 0.0).all()
    assert state.alive.all()
    assert not state.crashed.any()
    assert state.num_alive == 5


def test_spawn_jitters_across_the_road_never_along_it(track: Track) -> None:
    """Longitudinal jitter could push a car past the start gate, which reads as a lap.

    So the offset is projected onto the road's normal only, and this test measures the
    component along the heading to prove it is zero.
    """
    state = CarState.spawn(64, track, CarConfig(), jitter_px=5.0)
    dx = state.x - track.start.x
    dy = state.y - track.start.y

    forward_x = math.cos(track.start.heading)
    forward_y = -math.sin(track.start.heading)
    along = dx * forward_x + dy * forward_y
    assert along == pytest.approx(np.zeros(64), abs=1e-9)
    assert np.hypot(dx, dy).max() <= 5.0 + 1e-9
    assert np.hypot(dx, dy).max() > 0.0


def test_the_first_spawned_car_is_always_the_reference_pose(track: Track) -> None:
    """One car on the exact reference pose keeps a jittered run comparable to a clean one."""
    state = CarState.spawn(32, track, CarConfig(), jitter_px=8.0, jitter_deg=10.0)
    assert state.x[0] == track.start.x
    assert state.y[0] == track.start.y
    assert state.heading[0] == track.start.heading


def test_heading_jitter_stays_within_its_bound(track: Track) -> None:
    state = CarState.spawn(64, track, CarConfig(), jitter_deg=7.0)
    offsets = np.degrees(state.heading - track.start.heading)
    assert np.abs(offsets).max() <= 7.0 + 1e-9
    assert np.abs(offsets).max() > 0.0


def test_spawning_is_reproducible_for_a_given_seed(track: Track) -> None:
    first = CarState.spawn(16, track, CarConfig(), jitter_px=5.0, rng=np.random.default_rng(7))
    second = CarState.spawn(16, track, CarConfig(), jitter_px=5.0, rng=np.random.default_rng(7))
    assert first.x == pytest.approx(second.x)
    assert first.y == pytest.approx(second.y)


def test_a_single_car_is_never_jittered(track: Track) -> None:
    """With one car there is no diversity to gain, and an offset start would be a bias."""
    state = CarState.spawn(1, track, CarConfig(), jitter_px=20.0, jitter_deg=45.0)
    assert state.x[0] == track.start.x
    assert state.heading[0] == track.start.heading


def test_spawned_cars_do_not_start_inside_a_wall(track: Track) -> None:
    """Jitter is bounded in config, but check it against the actual mask.

    A car spawned in a wall crashes on step one, and a whole generation of that looks
    exactly like a fitness function that does not work. The bound has to account for the
    car's *corners*: on a 30px ring road, 4px of lateral jitter plus half a 12px width
    plus the corner bulge of a 24px-long body swung 8 degrees off tangent is about as far
    as the road allows.
    """
    state = CarState.spawn(64, track, CarConfig(), jitter_px=4.0, jitter_deg=8.0)
    assert not collides(state.x, state.y, state.heading, track, state.offsets).any()
