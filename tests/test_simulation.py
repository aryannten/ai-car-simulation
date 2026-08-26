"""Tests for :mod:`neatcar.simulation` and :mod:`neatcar.evaluators`.

The interesting assertions here are end-to-end: a hand-written control policy is put on
the ring and the episode's *outcome* is checked. That is the level at which the
prototype's fitness bug was invisible -- every part worked, and the population still
learned to drive the wrong way round.

The headline test is :func:`test_the_same_policy_scores_nothing_from_a_reversed_start`.
It runs one policy on one track twice, changing nothing but the start heading, and the
run that laps backwards scores zero. Under the prototype's ``abs(angular_progress)`` the
two runs would have scored the same.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pytest

from neatcar.config import Config
from neatcar.evaluators import Policy, evaluate_policies, run_episode
from neatcar.simulation import RetireReason, Simulation
from neatcar.track import Track

# -- policies ---------------------------------------------------------------------------------

#: Observation layout for the default five-ray sensor set: ``[-90, -45, 0, +45, +90, speed]``,
#: with positive angles to the car's left.
RIGHT, RIGHT_45, LEFT_45, LEFT, SPEED = 0, 1, 3, 4, 5


def follower(obs: Sequence[float]) -> tuple[float, float]:
    """A look-ahead wall follower that laps the ring, used as the "competent" policy.

    The look-ahead term dominates: on a road curving left the ``+45`` ray sees further
    than the ``-45`` ray, so their difference is a curvature estimate rather than a
    lateral error, which is what makes this stable enough to lap without tuning. Verified
    to complete the ring's three-lap target across gains from 2 to 20.
    """
    steering = (obs[LEFT_45] - obs[RIGHT_45]) * 8.0 + (obs[LEFT] - obs[RIGHT]) * 10.0
    throttle = (0.5 - obs[SPEED]) * 5.0
    return steering, throttle


def idle(obs: Sequence[float]) -> tuple[float, float]:
    """Do nothing at all."""
    return 0.0, 0.0


def spinner(obs: Sequence[float]) -> tuple[float, float]:
    """Full steering lock, no throttle -- the prototype's pirouette exploit."""
    return 1.0, 0.0


def flat_out(obs: Sequence[float]) -> tuple[float, float]:
    """Full throttle, no steering: straight off the ring at the first corner."""
    return 0.0, 1.0


def reasons_of(result: object) -> list[str]:
    return [RetireReason(int(r)).name for r in result.reasons]  # type: ignore[attr-defined]


# -- lifecycle ---------------------------------------------------------------------------------


def test_reset_returns_the_first_observation(config: Config, track: Track) -> None:
    sim = Simulation.create(config, track)
    obs = sim.reset(7)

    assert obs.shape == (7, config.observation_size)
    assert sim.step_index == 0
    assert sim.active_indices.tolist() == list(range(7))
    assert not sim.done


def test_create_derives_the_track_when_none_is_given(fresh_config: Config) -> None:
    sim = Simulation.create(fresh_config)
    assert sim.track.lap_length_px > 0


def test_stepping_before_reset_is_an_error(config: Config, track: Track) -> None:
    """A clear exception, rather than an ``AttributeError`` from somewhere deeper."""
    sim = Simulation.create(config, track)
    for call in (
        lambda: sim.step(np.zeros((1, 2))),
        lambda: sim.result(),
        lambda: sim.observations(),
        lambda: sim.active_indices,
        lambda: sim.done,
    ):
        with pytest.raises(RuntimeError, match="reset"):
            call()


def test_reset_clears_the_previous_episode(config: Config, track: Track) -> None:
    sim = Simulation.create(config, track)
    run_episode([flat_out], sim)
    assert sim.step_index > 0

    sim.reset(3)
    assert sim.step_index == 0
    assert sim.active_indices.tolist() == [0, 1, 2]
    assert sim.result().fitness.tolist() == [0.0, 0.0, 0.0]


def test_observations_can_be_restricted_to_a_subset(config: Config, track: Track) -> None:
    """The evaluator observes only survivors, so the subset had better match the whole."""
    sim = Simulation.create(config, track)
    everything = sim.reset(5)
    subset = sim.observations(np.array([1, 3]))

    assert subset.shape == (2, config.observation_size)
    assert subset[0] == pytest.approx(everything[1])
    assert subset[1] == pytest.approx(everything[3])


def test_stepping_an_empty_fleet_still_advances_the_clock(config: Config, track: Track) -> None:
    """Otherwise an episode where everyone has crashed never reaches ``done``."""
    sim = Simulation.create(config, track)
    sim.reset(1)
    sim.state.alive[:] = False  # type: ignore[union-attr]

    assert sim.done
    sim.step(np.zeros((0, 2)))
    assert sim.step_index == 1


# -- retirement ------------------------------------------------------------------------------


def test_a_competent_policy_completes_the_lap_target(config: Config, track: Track) -> None:
    result = evaluate_policies([follower], config, track=track)

    assert reasons_of(result) == ["FINISHED"]
    assert result.max_laps == 3
    assert result.best_progress == pytest.approx(config.sim.target_laps, abs=0.01)
    # 3 laps + 3 lap bonuses, so comfortably above the progress term alone.
    assert result.best_fitness > 4000.0


def test_a_crash_is_recorded_as_a_crash(config: Config, track: Track) -> None:
    result = evaluate_policies([flat_out], config, track=track)

    assert reasons_of(result) == ["CRASHED"]
    assert 0.0 < result.best_progress < 0.2
    # It left the road on the ring's first corner, so it earned a little before dying.
    assert 0.0 < result.best_fitness < 100.0


def test_going_nowhere_is_retired_as_stagnation(config: Config, track: Track) -> None:
    """The window is ``stagnation_window_s`` long, so retirement is not immediate."""
    result = evaluate_policies([idle], config, track=track)
    expected_steps = round(config.fitness.stagnation_window_s / config.sim.dt)

    assert reasons_of(result) == ["STAGNATED"]
    assert result.steps.tolist() == [expected_steps]
    assert result.best_fitness == 0.0


def test_spinning_on_the_spot_scores_exactly_what_idling_does(config: Config, track: Track) -> None:
    """Steering authority scales with speed, so the pirouette exploit is not available."""
    spun = evaluate_policies([spinner], config, track=track)
    idled = evaluate_policies([idle], config, track=track)

    assert spun.fitness == pytest.approx(idled.fitness)
    assert spun.best_fitness == 0.0
    assert reasons_of(spun) == ["STAGNATED"]


def test_the_per_car_step_budget_retires_a_healthy_car(config: Config, track: Track) -> None:
    capped = replace(config, sim=replace(config.sim, max_steps_per_car=100))
    result = evaluate_policies([follower], capped, track=track)

    assert reasons_of(result) == ["STEP_LIMIT"]
    assert result.steps.tolist() == [100]
    assert result.best_progress > 0.3  # it was driving well when the budget ran out


def test_the_episode_cap_ends_the_run_with_cars_still_driving(config: Config, track: Track) -> None:
    """A car alive at the final step is ``EPISODE_END``, not silently ``ACTIVE``."""
    short = replace(config, sim=replace(config.sim, max_steps=50))
    result = evaluate_policies([follower], short, track=track)

    assert reasons_of(result) == ["EPISODE_END"]
    assert result.total_steps == 50
    assert RetireReason.ACTIVE.name not in reasons_of(result)


def test_reaching_the_lap_target_stops_the_car(config: Config, track: Track) -> None:
    half = replace(config, sim=replace(config.sim, target_laps=0.5))
    result = evaluate_policies([follower], half, track=track)

    assert reasons_of(result) == ["FINISHED"]
    assert result.best_progress == pytest.approx(0.5, abs=0.01)


def test_reason_counts_tally_the_whole_fleet(config: Config, track: Track) -> None:
    result = evaluate_policies([follower, idle, flat_out, spinner], config, track=track)

    assert result.reason_counts() == {"crashed": 1, "stagnated": 2, "finished": 1}
    assert sum(result.reason_counts().values()) == 4


# -- the anti-cheat contract, end to end ------------------------------------------------------


def test_the_same_policy_scores_nothing_from_a_reversed_start(config: Config, track: Track) -> None:
    """One policy, one track, one changed sign -- and the backwards run earns zero.

    This is the defect that made the prototype's whole run meaningless: fitness was
    ``abs(angular_progress) * 1000``, so these two episodes would have scored identically
    and evolution had no reason to prefer the right way round.

    The backwards car is not idle -- it drives real distance down the road, at speed, in
    perfect control -- and still scores nothing, because the gate seeding fixes which
    direction counts and the high-water mark only ever moves forward.
    """
    backwards_track = replace(
        track, start=replace(track.start, heading=track.start.heading + math.pi)
    )

    forwards = evaluate_policies([follower], config, track=track)
    reversed_sim = Simulation.create(config, backwards_track)
    backwards = run_episode([follower], reversed_sim)

    assert forwards.best_fitness > 4000.0
    assert backwards.best_fitness == 0.0
    assert backwards.best_progress == 0.0
    assert reasons_of(backwards) == ["STAGNATED"]
    # It really did drive: several car-lengths of road, not a twitch.
    assert reversed_sim.state.distance_px[0] > 5 * config.car.length_px  # type: ignore[union-attr]


def test_crashing_costs_more_than_the_progress_it_buys(config: Config, track: Track) -> None:
    """Ending a run in the wall must be worse than stopping short of it.

    Otherwise the cheapest way to bank progress is to aim at the outside of a corner and
    take whatever the last frame gives you.
    """
    crash = evaluate_policies([flat_out], config, track=track)
    penalty = config.fitness.crash_penalty
    progress_only = config.fitness.progress_weight * crash.best_progress

    assert crash.best_fitness < progress_only
    assert progress_only - crash.best_fitness > penalty / 2.0


def test_fitness_is_never_negative(config: Config, track: Track) -> None:
    """A crash on step one would otherwise score below a car that never moved."""
    result = evaluate_policies([flat_out, idle, spinner], config, track=track)
    assert (result.fitness >= 0.0).all()


def test_more_laps_beats_fewer(config: Config, track: Track) -> None:
    one = replace(config, sim=replace(config.sim, target_laps=1.0))
    two = replace(config, sim=replace(config.sim, target_laps=2.0))

    assert (
        evaluate_policies([follower], two, track=track).best_fitness
        > evaluate_policies([follower], one, track=track).best_fitness
    )


# -- fixed-length fleet ----------------------------------------------------------------------


def test_a_car_keeps_its_index_when_others_retire(config: Config, track: Track) -> None:
    """Genome *i* must stay car *i* for the whole episode.

    The prototype popped dead cars out of three parallel lists (``cars``, ``nets``,
    ``ge``) mid-iteration, so after the first crash every genome was being scored by
    somebody else's car. Here the mixed fleet's per-car results must equal each policy's
    result when run on its own.
    """
    mixed = evaluate_policies([follower, idle, flat_out, spinner], config, track=track)
    solo = [
        evaluate_policies([policy], config, track=track).best_fitness
        for policy in (follower, idle, flat_out, spinner)
    ]

    assert mixed.fitness.tolist() == pytest.approx(solo)
    assert reasons_of(mixed) == ["FINISHED", "STAGNATED", "CRASHED", "STAGNATED"]


def test_retired_cars_stop_accumulating_steps(config: Config, track: Track) -> None:
    result = evaluate_policies([follower, flat_out], config, track=track)
    assert result.steps[1] < result.steps[0]
    assert result.total_steps == result.steps.max()


# -- determinism -----------------------------------------------------------------------------


def test_two_identical_episodes_agree_exactly(config: Config, track: Track) -> None:
    """Bit-for-bit, not approximately: nothing in the core reads a clock or a global rng."""
    first = evaluate_policies([follower, flat_out], config, track=track)
    second = evaluate_policies([follower, flat_out], config, track=track)

    assert np.array_equal(first.fitness, second.fitness)
    assert np.array_equal(first.steps, second.steps)
    assert np.array_equal(first.reasons, second.reasons)


def test_an_explicit_rng_overrides_the_configured_seed(config: Config, track: Track) -> None:
    jittered = replace(config, sim=replace(config.sim, start_jitter_px=4.0))
    sim_a = Simulation.create(jittered, track)
    sim_b = Simulation.create(jittered, track)
    sim_a.reset(8, rng=np.random.default_rng(1))
    sim_b.reset(8, rng=np.random.default_rng(2))

    assert not np.array_equal(sim_a.state.x, sim_b.state.x)  # type: ignore[union-attr]


# -- the evaluator seam ----------------------------------------------------------------------


def test_evaluating_no_policies_is_an_error(config: Config, track: Track) -> None:
    with pytest.raises(ValueError, match="no policies"):
        evaluate_policies([], config, track=track)


def test_a_policy_must_return_both_controls(config: Config, track: Track) -> None:
    """``neat-python`` will happily hand back a one-element list if the config says so."""
    with pytest.raises(RuntimeError, match="steering and throttle"):
        evaluate_policies([lambda obs: (0.0,)], config, track=track)


def test_extra_policy_outputs_are_ignored(config: Config, track: Track) -> None:
    """Only the first two outputs are read, so a wider network is not an error."""
    result = evaluate_policies([lambda obs: (0.0, 1.0, 99.0)], config, track=track)
    assert reasons_of(result) == ["CRASHED"]


def test_policies_receive_one_observation_row_each(config: Config, track: Track) -> None:
    seen: list[int] = []

    def recorder(obs: Sequence[float]) -> tuple[float, float]:
        seen.append(len(obs))
        return 0.0, 0.0

    evaluate_policies([recorder], config, track=track)
    assert set(seen) == {config.observation_size}


def test_a_step_hook_sees_the_live_simulation(config: Config, track: Track) -> None:
    """This is the seam the renderer draws through, without the evaluator knowing."""
    step_indices: list[int] = []

    def hook(simulation: Simulation) -> bool:
        step_indices.append(simulation.step_index)
        return True

    result = evaluate_policies([follower], config, track=track, on_step=hook)
    assert step_indices == list(range(1, result.total_steps + 1))


def test_a_step_hook_can_abort_the_episode(config: Config, track: Track) -> None:
    """``ESC`` in the renderer, and the result must still be scored, not discarded."""
    calls = 0

    def hook(simulation: Simulation) -> bool:
        nonlocal calls
        calls += 1
        return calls < 30

    result = evaluate_policies([follower], config, track=track, on_step=hook)
    assert result.total_steps == 30
    assert reasons_of(result) == ["EPISODE_END"]
    assert result.best_progress > 0.0


def test_the_observation_width_guard_fires(
    config: Config, track: Track, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A defensive guard, unreachable through the public API -- and worth keeping.

    ``Config.observation_size`` is the single source of truth today, so the two cannot
    disagree. If a future sensor gains a term and forgets to declare it, this is the
    error the run should fail with rather than a shape mismatch inside NEAT.
    """
    monkeypatch.setattr(
        Simulation, "observations", lambda self, indices=None: np.zeros((1, 99)), raising=True
    )
    with pytest.raises(RuntimeError, match="observation width"):
        evaluate_policies([idle], config, track=track)


def test_a_lambda_is_a_valid_policy(config: Config, track: Track) -> None:
    """The whole point of the ``Callable`` interface: no NEAT needed to drive the sim."""
    policies: list[Policy] = [lambda obs: (0.0, 0.4), lambda obs: (-0.2, 0.6)]
    result = evaluate_policies(policies, config, track=track)
    assert len(result.fitness) == 2
