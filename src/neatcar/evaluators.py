"""Population evaluation, deliberately ignorant of NEAT.

The interface is ``Policy = Callable[[Sequence[float]], Sequence[float]]``: observation
in, ``(steering, throttle)`` out. A ``neat.nn.FeedForwardNetwork``'s ``activate`` method
happens to satisfy that signature, but so does ``lambda obs: (0.0, 1.0)``, which is what
lets the whole evaluation path be tested without evolving anything.

This is the seam that keeps ``import neat`` out of the simulation core.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence

import numpy as np

from neatcar.config import Config
from neatcar.simulation import EpisodeResult, Simulation
from neatcar.track import Track

__all__ = ["Policy", "evaluate_policies", "run_episode"]

logger = logging.getLogger(__name__)

#: Observation in, ``(steering, throttle)`` out. Both in ``[-1, 1]``.
Policy = Callable[[Sequence[float]], Sequence[float]]

#: Called after every step with the live simulation, so a renderer can draw the fleet
#: without the evaluator knowing what a renderer is. Return ``False`` to abort early.
StepHook = Callable[[Simulation], bool]


def run_episode(
    policies: Sequence[Policy],
    simulation: Simulation,
    *,
    rng: np.random.Generator | None = None,
    on_step: StepHook | None = None,
) -> EpisodeResult:
    """Run one episode with one policy per car.

    Only living cars are queried, and their observations are gathered in one batched
    numpy pass per step; the per-policy call is the only interpreted work left, which
    is unavoidable because ``neat-python`` networks are pure Python.

    Args:
        policies: one policy per car.
        simulation: a :class:`~neatcar.simulation.Simulation`; reset internally.
        rng: seeds spawn jitter.
        on_step: optional per-step callback; returning ``False`` ends the episode.

    Returns:
        The scored :class:`~neatcar.simulation.EpisodeResult`, one row per policy.
    """
    count = len(policies)
    if count == 0:
        raise ValueError("no policies to evaluate")

    simulation.reset(count, rng=rng)
    expected = simulation.config.observation_size

    while not simulation.done:
        active = simulation.active_indices
        # Only the survivors are observed; ray-casting the wrecks would dominate the
        # cost of the long tail of an episode.
        observations = simulation.observations(active)
        if observations.shape[1] != expected:
            raise RuntimeError(
                f"observation width {observations.shape[1]} does not match the "
                f"configured observation size {expected}"
            )

        actions = np.zeros((len(active), 2), dtype=np.float64)
        for row, car in enumerate(active):
            output = policies[car](observations[row])
            # Trust the count, not the values -- clipping happens in CarState.advance.
            if len(output) < 2:
                raise RuntimeError(
                    f"policy for car {car} returned {len(output)} output(s); "
                    f"steering and throttle are both required"
                )
            actions[row, 0] = output[0]
            actions[row, 1] = output[1]

        simulation.step(actions)
        if on_step is not None and not on_step(simulation):
            break

    return simulation.result()


def evaluate_policies(
    policies: Sequence[Policy],
    config: Config,
    *,
    track: Track | None = None,
    rng: np.random.Generator | None = None,
    on_step: StepHook | None = None,
) -> EpisodeResult:
    """Convenience wrapper that builds the simulation for you.

    Pass *track* to reuse already-derived geometry across generations; deriving it is
    a few seconds of work that should not be repeated every episode.
    """
    simulation = Simulation.create(config, track)
    return run_episode(policies, simulation, rng=rng, on_step=on_step)
