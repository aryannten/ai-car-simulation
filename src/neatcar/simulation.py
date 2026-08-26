"""Episode driver: steps a whole population and reports fitness.

Owns a :class:`~neatcar.track.Track`, a :class:`~neatcar.car.CarState` and a
:class:`~neatcar.fitness.FitnessTracker`, and knows nothing about NEAT. Retirement
reasons are recorded rather than inferred, because "why did generation 4 end after 60
steps" is the first question you ask when training stalls.

Cars are retired, never removed. The prototype popped dead cars out of three parallel
lists (``cars``, ``nets``, ``ge``) inside the loop it was iterating, which only worked
because it iterated a copy; keeping a fixed-length ``alive`` mask means genome *i* is
always car *i*.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

from neatcar.car import CarState, collides, observe
from neatcar.config import Config
from neatcar.fitness import FitnessTracker
from neatcar.track import Track

__all__ = ["EpisodeResult", "RetireReason", "Simulation"]

logger = logging.getLogger(__name__)


class RetireReason(IntEnum):
    """Why a car stopped driving."""

    ACTIVE = 0
    CRASHED = 1
    STAGNATED = 2
    STEP_LIMIT = 3
    FINISHED = 4
    EPISODE_END = 5


@dataclass(slots=True)
class EpisodeResult:
    """Outcome of one episode, for one population."""

    fitness: np.ndarray
    laps: np.ndarray
    progress: np.ndarray
    steps: np.ndarray
    reasons: np.ndarray
    total_steps: int

    @property
    def best_fitness(self) -> float:
        return float(self.fitness.max()) if len(self.fitness) else 0.0

    @property
    def best_progress(self) -> float:
        return float(self.progress.max()) if len(self.progress) else 0.0

    @property
    def max_laps(self) -> int:
        return int(self.laps.max()) if len(self.laps) else 0

    def reason_counts(self) -> dict[str, int]:
        """Human-readable tally of retirement reasons."""
        return {
            reason.name.lower(): int((self.reasons == reason).sum())
            for reason in RetireReason
            if (self.reasons == reason).any()
        }


@dataclass(slots=True)
class Simulation:
    """A resettable episode runner bound to one track and config."""

    config: Config
    track: Track
    state: CarState | None = field(default=None, repr=False)
    fitness: FitnessTracker | None = field(default=None, repr=False)
    reasons: np.ndarray | None = field(default=None, repr=False)
    step_index: int = 0

    @classmethod
    def create(cls, config: Config, track: Track | None = None) -> Simulation:
        """Build a simulation, deriving the track if one is not supplied."""
        return cls(config=config, track=track if track is not None else Track.from_config(config))

    # -- lifecycle ---------------------------------------------------------------

    def reset(self, count: int, *, rng: np.random.Generator | None = None) -> np.ndarray:
        """Spawn *count* cars and return the first observation ``(count, obs)``."""
        sim = self.config.sim
        self.state = CarState.spawn(
            count,
            self.track,
            self.config.car,
            jitter_px=sim.start_jitter_px,
            jitter_deg=sim.start_jitter_deg,
            rng=rng if rng is not None else np.random.default_rng(sim.seed),
        )
        initial_progress = self.track.progress_at(self.state.x, self.state.y)
        self.fitness = FitnessTracker.create(initial_progress, self.config.fitness)
        self.reasons = np.full(count, RetireReason.ACTIVE, dtype=np.int8)
        self.step_index = 0
        return self.observations()

    def observations(self, indices: np.ndarray | None = None) -> np.ndarray:
        """Observation matrix, for the whole fleet or just the cars in *indices*.

        Ray-casting is the dominant cost of a step, so restricting it to the cars that
        are still driving matters: late in an episode a handful of survivors would
        otherwise pay for ray-casting a hundred wrecks. Renderers want the full fleet,
        evaluators want :attr:`active_indices` -- hence the argument.

        Returns:
            ``(len(indices), observation_size)``, or ``(count, observation_size)`` when
            *indices* is ``None``.
        """
        state = self._require_state()
        if indices is None:
            x, y, heading, speed = state.x, state.y, state.heading, state.speed
        else:
            x, y = state.x[indices], state.y[indices]
            heading, speed = state.heading[indices], state.speed[indices]
        return observe(
            x,
            y,
            heading,
            speed,
            self.track,
            self.config.sensors,
            self.config.car,
        )

    @property
    def active_indices(self) -> np.ndarray:
        """Indices of cars still driving."""
        return np.flatnonzero(self._require_state().alive)

    @property
    def done(self) -> bool:
        """True once nothing is driving or the episode step cap is reached."""
        state = self._require_state()
        return not state.alive.any() or self.step_index >= self.config.sim.max_steps

    # -- stepping ----------------------------------------------------------------

    def step(self, actions: np.ndarray) -> None:
        """Apply one step of control.

        Args:
            actions: ``(num_active, 2)`` of ``(steering, throttle)``, in the order given
                by :attr:`active_indices`.
        """
        state = self._require_state()
        tracker = self._require_fitness()
        reasons = self._require_reasons()
        active = self.active_indices
        if len(active) == 0:
            self.step_index += 1
            return

        actions = np.asarray(actions, dtype=np.float64).reshape(len(active), 2)
        state.advance(
            actions[:, 0], actions[:, 1], self.config.car, self.config.sim.dt, active=active
        )
        self.step_index += 1

        # Crash first: a car that has left the road must not be credited with the
        # progress of the position it crashed into.
        crashed = collides(
            state.x[active], state.y[active], state.heading[active], self.track, state.offsets
        )
        if crashed.any():
            hit = active[crashed]
            state.alive[hit] = False
            state.crashed[hit] = True
            reasons[hit] = RetireReason.CRASHED

        survivors = active[~crashed]
        if len(survivors):
            tracker.update(
                self.track.progress_at(state.x[survivors], state.y[survivors]), survivors
            )

            stagnated = tracker.stagnant(survivors, self.config.sim.dt)
            if stagnated.any():
                stalled = survivors[stagnated]
                state.alive[stalled] = False
                reasons[stalled] = RetireReason.STAGNATED

            over_budget = state.steps[survivors] >= self.config.sim.max_steps_per_car
            if over_budget.any():
                expired = survivors[over_budget]
                state.alive[expired] = False
                reasons[expired] = RetireReason.STEP_LIMIT

            finished = tracker.high_water[survivors] >= self.config.sim.target_laps
            if finished.any():
                winners = survivors[finished]
                state.alive[winners] = False
                reasons[winners] = RetireReason.FINISHED

    def result(self) -> EpisodeResult:
        """Score the episode. Safe to call once the loop has finished."""
        state = self._require_state()
        tracker = self._require_fitness()
        reasons = self._require_reasons()
        reasons = np.where(reasons == RetireReason.ACTIVE, RetireReason.EPISODE_END, reasons)

        mean_speed = state.mean_speed() / self.config.car.max_speed_px_s
        return EpisodeResult(
            fitness=tracker.scores(mean_speed, state.crashed),
            laps=tracker.laps_completed,
            progress=np.maximum(tracker.high_water, 0.0),
            steps=state.steps.copy(),
            reasons=reasons,
            total_steps=self.step_index,
        )

    # -- internals ---------------------------------------------------------------

    def _require_state(self) -> CarState:
        if self.state is None:
            raise RuntimeError("Simulation.reset() must be called before stepping")
        return self.state

    def _require_fitness(self) -> FitnessTracker:
        if self.fitness is None:
            raise RuntimeError("Simulation.reset() must be called before stepping")
        return self.fitness

    def _require_reasons(self) -> np.ndarray:
        if self.reasons is None:
            raise RuntimeError("Simulation.reset() must be called before stepping")
        return self.reasons
