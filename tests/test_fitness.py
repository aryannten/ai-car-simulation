"""The anti-cheat contract.

`CLAUDE.md` names this file the contract for fitness:

    If you change the fitness function, the anti-cheat tests in ``tests/test_fitness.py``
    are the contract: driving backwards, oscillating, and spinning in place must all
    score ~0.

The prototype scored ``abs(angular_progress) * 1000`` about the image centre, so a car
lapping the track backwards scored exactly as well as one lapping it forwards, and a car
oscillating over the same stretch of road accumulated reward on every pass. Both are
tested here as properties, not as regressions against recorded numbers -- a property
survives a rewrite of the reward weights, a golden number does not.

The tests drive :class:`~neatcar.fitness.FitnessTracker` with synthetic progress
sequences rather than a simulated car, so they describe the *reward rule* in isolation.
``tests/test_simulation.py`` covers the same properties end to end with real physics.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from neatcar.config import FitnessConfig
from neatcar.fitness import FitnessTracker

DT = 1.0 / 60.0


def _run(
    sequence: list[float],
    config: FitnessConfig,
    *,
    start: float = 0.0,
) -> FitnessTracker:
    """Feed one car a sequence of normalised progress readings."""
    tracker = FitnessTracker.create(np.array([start]), config)
    active = np.array([0])
    for value in sequence:
        tracker.update(np.array([value % 1.0]), active)
    return tracker


def _score(tracker: FitnessTracker, *, speed: float = 0.5, crashed: bool = False) -> float:
    return float(tracker.scores(np.array([speed]), np.array([crashed]))[0])


def _lap(steps: int = 100, *, start: float = 0.0, direction: int = 1) -> list[float]:
    """One full lap's worth of progress readings, forwards or backwards."""
    return [(start + direction * (i + 1) / steps) % 1.0 for i in range(steps)]


# -- the three cheats ----------------------------------------------------------------------


def test_driving_backwards_scores_nothing(fitness_config: FitnessConfig) -> None:
    """A full lap the wrong way earns zero, not a full lap's reward.

    This is the prototype's headline bug. ``abs()`` made this case indistinguishable
    from a correct lap.
    """
    backwards = _run(_lap(direction=-1), fitness_config)

    assert backwards.high_water[0] == pytest.approx(0.0)
    assert backwards.laps_completed[0] == 0
    assert _score(backwards) == pytest.approx(0.0)


def test_backwards_lap_scores_strictly_less_than_a_forward_lap(
    fitness_config: FitnessConfig,
) -> None:
    forwards = _score(_run(_lap(direction=1), fitness_config))
    backwards = _score(_run(_lap(direction=-1), fitness_config))
    assert backwards < forwards
    assert forwards > 1000.0


def test_backwards_wrap_counts_as_a_negative_lap(fitness_config: FitnessConfig) -> None:
    """Reversing over the start line must decrement the lap count, not increment it.

    Progress jumping 0.02 -> 0.98 is a car going *backwards* through the gate. Treating
    every large jump as a forward wrap -- the obvious one-sided implementation -- would
    hand out a lap bonus for it.
    """
    tracker = _run([0.02, 0.98, 0.94], fitness_config, start=0.02)
    assert tracker.wraps[0] == -1
    assert tracker.high_water[0] == pytest.approx(0.0)


def test_oscillating_earns_nothing_after_the_first_pass(
    fitness_config: FitnessConfig,
) -> None:
    """Retreading ground is free, because the reward is a high-water mark.

    An accumulator would pay for every traversal, which makes shuffling back and forth
    over one stretch of road strictly better than driving on.
    """
    once = _run([0.1, 0.2, 0.3], fitness_config)
    oscillating = _run([0.1, 0.2, 0.3, 0.2, 0.1, 0.2, 0.3, 0.2, 0.1, 0.2, 0.3], fitness_config)
    assert oscillating.high_water[0] == pytest.approx(once.high_water[0])
    assert _score(oscillating) == pytest.approx(_score(once))


def test_oscillating_across_the_gate_cannot_farm_lap_bonuses(
    fitness_config: FitnessConfig,
) -> None:
    """Crossing the start line back and forth pays once, not once per crossing.

    ``laps_completed`` is derived from the high-water mark rather than counting gate
    crossings, so the wrap counter oscillating between 0 and 1 is not worth anything.
    """
    shuffling = _run([0.99, 0.01, 0.99, 0.01, 0.99, 0.01] * 4, fitness_config, start=0.99)
    honest = _run(_lap(start=0.99), fitness_config, start=0.99)

    assert shuffling.laps_completed[0] == 0
    assert honest.laps_completed[0] == 1
    assert _score(shuffling) < _score(honest)


def test_spinning_in_place_scores_nothing(fitness_config: FitnessConfig) -> None:
    """A car that rotates without translating never changes its progress reading."""
    spinning = _run([0.25] * 200, fitness_config, start=0.25)
    assert spinning.high_water[0] == pytest.approx(0.0)
    assert _score(spinning, speed=1.0) == pytest.approx(0.0)


def test_flooring_it_into_a_wall_scores_nothing(fitness_config: FitnessConfig) -> None:
    """The speed term is gated on progress, so raw speed alone is worthless."""
    stationary = _run([0.0] * 10, fitness_config)
    assert _score(stationary, speed=1.0, crashed=True) == pytest.approx(0.0)


# -- what the contract rewards --------------------------------------------------------------


def test_more_laps_beats_fewer(fitness_config: FitnessConfig) -> None:
    one = _run(_lap(), fitness_config)
    one_and_a_half = _run(_lap() + _lap(start=0.0)[:50], fitness_config)

    assert one_and_a_half.high_water[0] > one.high_water[0]
    assert _score(one_and_a_half) > _score(one)


def test_progress_is_monotone_in_reward(fitness_config: FitnessConfig) -> None:
    """Reward must increase with distance covered, at every fraction of a lap."""
    scores = [_score(_run(_lap()[: int(f * 100)], fitness_config)) for f in (0.1, 0.3, 0.6, 0.9)]
    assert scores == sorted(scores)
    assert len(set(scores)) == len(scores)


def test_a_completed_lap_pays_the_lap_bonus(fitness_config: FitnessConfig) -> None:
    just_short = _run(_lap()[:-2], fitness_config)
    just_over = _run([*_lap(), 0.01], fitness_config)

    assert just_short.laps_completed[0] == 0
    assert just_over.laps_completed[0] == 1
    assert _score(just_over) - _score(just_short) > fitness_config.lap_bonus * 0.9


def test_speed_breaks_ties_between_equal_progress(fitness_config: FitnessConfig) -> None:
    """The only term left to optimise once a policy reliably finishes."""
    tracker = _run(_lap(), fitness_config)
    slow = _score(tracker, speed=0.2)
    fast = _score(tracker, speed=0.9)
    assert fast > slow


def test_speed_never_outweighs_a_lap_of_progress(fitness_config: FitnessConfig) -> None:
    """A fast half-lap must not beat a slow full lap, or the reward inverts."""
    fast_half = _score(_run(_lap()[:50], fitness_config), speed=1.0)
    slow_full = _score(_run(_lap(), fitness_config), speed=0.05)
    assert slow_full > fast_half


def test_crash_penalty_is_applied_once(fitness_config: FitnessConfig) -> None:
    tracker = _run(_lap(), fitness_config)
    clean = _score(tracker, crashed=False)
    crashed = _score(tracker, crashed=True)
    assert clean - crashed == pytest.approx(fitness_config.crash_penalty)


def test_scores_are_floored_at_zero(fitness_config: FitnessConfig) -> None:
    """Generation 1 is almost entirely crashes; negative fitness makes it unreadable."""
    tracker = _run([0.0, 0.0], fitness_config)
    assert _score(tracker, speed=0.0, crashed=True) == 0.0


# -- baseline handling -----------------------------------------------------------------------


def test_progress_is_measured_from_the_spawn_position(fitness_config: FitnessConfig) -> None:
    """A car spawned at progress 0.4 has covered nothing until it moves.

    Without the baseline subtraction its very first reading would look like 40% of a lap
    already banked.
    """
    tracker = _run([0.4], fitness_config, start=0.4)
    assert tracker.high_water[0] == pytest.approx(0.0)


def test_spawning_just_before_the_gate_does_not_grant_a_free_lap(
    fitness_config: FitnessConfig,
) -> None:
    """A car spawned at 0.998 crossing to 0.002 has moved 0.004 of a lap, not 1.004."""
    tracker = _run([0.999, 0.002], fitness_config, start=0.998)
    assert tracker.high_water[0] == pytest.approx(0.004, abs=1e-9)
    assert tracker.laps_completed[0] == 0


# -- stagnation -------------------------------------------------------------------------------


def test_a_stalled_car_is_retired(fitness_config: FitnessConfig) -> None:
    tracker = FitnessTracker.create(np.array([0.0]), fitness_config)
    active = np.array([0])
    window = round(fitness_config.stagnation_window_s / DT)

    for _ in range(window):
        tracker.update(np.array([0.0]), active)
    assert bool(tracker.stagnant(active, DT)[0])


def test_a_progressing_car_is_not_retired(fitness_config: FitnessConfig) -> None:
    tracker = FitnessTracker.create(np.array([0.0]), fitness_config)
    active = np.array([0])
    window = round(fitness_config.stagnation_window_s / DT)

    for step in range(window):
        tracker.update(np.array([(step + 1) / window * 0.5]), active)
    assert not bool(tracker.stagnant(active, DT)[0])


def test_stagnation_is_not_judged_mid_window(fitness_config: FitnessConfig) -> None:
    """A car must be given the full window before it is retired for using it."""
    tracker = FitnessTracker.create(np.array([0.0]), fitness_config)
    active = np.array([0])
    tracker.update(np.array([0.0]), active)
    assert not tracker.stagnant(active, DT).any()


def test_stagnation_window_resets_after_evaluation(fitness_config: FitnessConfig) -> None:
    """A car that stalls, recovers and stalls again must be judged on each window."""
    tracker = FitnessTracker.create(np.array([0.0]), fitness_config)
    active = np.array([0])
    window = round(fitness_config.stagnation_window_s / DT)

    for step in range(window):
        tracker.update(np.array([(step + 1) / window * 0.5]), active)
    assert not bool(tracker.stagnant(active, DT)[0])

    for _ in range(window):
        tracker.update(np.array([0.5]), active)
    assert bool(tracker.stagnant(active, DT)[0])


def test_stagnation_can_be_disabled(fitness_config: FitnessConfig) -> None:
    lenient = replace(fitness_config, min_progress_per_window=0.0)
    tracker = FitnessTracker.create(np.array([0.0]), lenient)
    active = np.array([0])
    for _ in range(round(lenient.stagnation_window_s / DT) * 2):
        tracker.update(np.array([0.0]), active)
    assert not tracker.stagnant(active, DT).any()


# -- fleet semantics ----------------------------------------------------------------------------


def test_cars_are_tracked_independently(fitness_config: FitnessConfig) -> None:
    """The tracker is vectorised; one car's wrap must not touch another's.

    Baselines differ per car, so each one's progress is measured from where *it* spawned.
    Only car 1 starts near the gate and crosses it, and only car 1's wrap counter moves.
    """
    tracker = FitnessTracker.create(np.array([0.30, 0.99, 0.50]), fitness_config)
    active = np.array([0, 1, 2])
    tracker.update(np.array([0.30, 0.99, 0.50]), active)
    tracker.update(np.array([0.35, 0.02, 0.50]), active)

    assert tracker.wraps.tolist() == [0, 1, 0]
    assert tracker.high_water[0] == pytest.approx(0.05)
    assert tracker.high_water[1] == pytest.approx(0.03)
    assert tracker.high_water[2] == pytest.approx(0.0)


def test_appearing_ahead_of_the_baseline_is_read_as_backwards(
    fitness_config: FitnessConfig,
) -> None:
    """A car whose reading jumps 0.0 -> 0.99 has reversed through the gate.

    The corollary of the test above: the sign comes from the size of the jump, so a
    tracker created with the wrong baseline reports backwards motion rather than a
    near-complete lap. Wrap detection has no way to distinguish the two, and scoring the
    ambiguous case as backwards is the safe direction to be wrong in.
    """
    tracker = _run([0.99], fitness_config, start=0.0)
    assert tracker.wraps[0] == -1
    assert tracker.high_water[0] == pytest.approx(0.0)


def test_retired_cars_keep_their_score(fitness_config: FitnessConfig) -> None:
    """Updating only the survivors must not disturb a car that already stopped."""
    tracker = FitnessTracker.create(np.zeros(2), fitness_config)
    tracker.update(np.array([0.4, 0.4]), np.array([0, 1]))
    banked = tracker.high_water[0]

    for value in (0.5, 0.6, 0.7):
        tracker.update(np.array([value]), np.array([1]))

    assert tracker.high_water[0] == pytest.approx(banked)
    assert tracker.high_water[1] == pytest.approx(0.7)


def test_empty_active_set_is_a_no_op(fitness_config: FitnessConfig) -> None:
    tracker = FitnessTracker.create(np.zeros(2), fitness_config)
    tracker.update(np.zeros(0), np.zeros(0, dtype=int))
    assert tracker.stagnant(np.zeros(0, dtype=int), DT).shape == (0,)
    assert tracker.high_water.tolist() == [0.0, 0.0]


def test_scores_shape_matches_the_fleet(fitness_config: FitnessConfig) -> None:
    tracker = FitnessTracker.create(np.zeros(7), fitness_config)
    scores = tracker.scores(np.zeros(7), np.zeros(7, dtype=bool))
    assert scores.shape == (7,)


# -- no abs() anywhere ----------------------------------------------------------------------------


def test_the_module_takes_no_absolute_values() -> None:
    """A structural check on the source, because ``abs()`` is precisely the prototype bug.

    Reintroducing it would make backwards progress indistinguishable from forwards, and
    the property tests above would only catch it if the ``abs`` happened to land on the
    exact expression they exercise.

    Checked over the parsed AST rather than the raw text: the module docstring quotes the
    offending prototype expression, so a substring search matches the *documentation* of
    the bug and never sees the code.
    """
    import ast
    import inspect

    from neatcar import fitness

    tree = ast.parse(inspect.getsource(fitness))
    referenced = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    referenced |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}

    forbidden = {"abs", "absolute", "fabs"}  # builtin, np.absolute, math.fabs
    assert not (forbidden & referenced), f"absolute value reintroduced: {forbidden & referenced}"
