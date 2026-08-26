"""Fitness accounting, and the anti-cheat properties it has to guarantee.

`CLAUDE.md` calls fitness "the thing that breaks silently", and the prototype is the
proof: it scored ``abs(angular_progress) * 1000`` about the image centre, so a car
lapping the track backwards scored exactly as well as one lapping it forwards, and the
whole measure was meaningless on a track whose loop is not centred in frame.

The contract enforced here, and tested in ``tests/test_fitness.py``:

* **Backwards earns nothing.** Progress is signed, and only its forward *high-water
  mark* is rewarded. A car that sets off the wrong way drives cumulative progress
  negative and the high-water mark never leaves zero.
* **Retreading earns nothing.** Because the reward is a high-water mark rather than an
  accumulator, reversing and re-covering ground adds nothing the first pass did not
  already pay for. This is what kills the oscillation exploit.
* **Spinning earns nothing.** Turning on the spot does not move the car along the
  centreline, so progress does not change. (`neatcar.car` also scales steering
  authority by speed, so a stationary car cannot even rotate.)
* **Speed only counts if you are going somewhere.** The speed tie-breaker is
  multiplied by progress, so flooring it into a wall scores zero.

There is no ``abs()`` anywhere in this module, and that is deliberate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neatcar.config import FitnessConfig

__all__ = ["FitnessTracker"]


@dataclass(slots=True)
class FitnessTracker:
    """Per-car progress bookkeeping for one episode.

    Progress arrives as a normalised position in ``[0, 1)`` around the loop. That
    wraps, so it is unwrapped into a signed cumulative lap count before anything is
    rewarded.
    """

    config: FitnessConfig
    #: Raw progress reading at spawn. Everything is measured relative to this, so a
    #: start pose that sits slightly before or after the gate cannot be mistaken for a
    #: completed lap on the very first step.
    baseline: np.ndarray
    #: Previous raw reading, for wrap detection.
    previous: np.ndarray
    #: Signed count of gate crossings: +1 forwards, -1 backwards.
    wraps: np.ndarray
    #: Best cumulative progress ever reached, in laps. The reward.
    high_water: np.ndarray
    #: high_water at the start of the current stagnation window.
    window_start: np.ndarray
    #: Steps elapsed in the current stagnation window.
    window_steps: np.ndarray

    @classmethod
    def create(cls, initial_progress: np.ndarray, config: FitnessConfig) -> FitnessTracker:
        """Start tracking a fleet spawned at *initial_progress*."""
        baseline = np.asarray(initial_progress, dtype=np.float64).copy()
        count = len(baseline)
        return cls(
            config=config,
            baseline=baseline,
            previous=baseline.copy(),
            wraps=np.zeros(count, dtype=np.int64),
            high_water=np.zeros(count, dtype=np.float64),
            window_start=np.zeros(count, dtype=np.float64),
            window_steps=np.zeros(count, dtype=np.int64),
        )

    # -- per-step update ---------------------------------------------------------

    def update(self, progress: np.ndarray, active: np.ndarray) -> None:
        """Fold in this step's progress readings for the cars in *active*.

        *progress* is ``(len(active),)`` normalised positions in ``[0, 1)``.
        """
        if len(active) == 0:
            return
        progress = np.asarray(progress, dtype=np.float64)
        delta = progress - self.previous[active]

        # A jump of more than half a lap in one step is a gate crossing, not motion.
        # Both directions must be handled: driving backwards over the start line takes
        # progress from ~0.0 to ~0.99, which is a *negative* lap.
        forward = delta < -0.5
        backward = delta > 0.5
        self.wraps[active] += forward.astype(np.int64) - backward.astype(np.int64)
        self.previous[active] = progress

        cumulative = self.wraps[active] + progress - self.baseline[active]
        # np.maximum, not "if greater": the high-water mark is the entire anti-cheat
        # mechanism. Accumulating deltas here instead would reward oscillation.
        self.high_water[active] = np.maximum(self.high_water[active], cumulative)
        self.window_steps[active] += 1

    def stagnant(self, active: np.ndarray, dt: float) -> np.ndarray:
        """``(len(active),)`` boolean: which active cars have stopped progressing?

        Evaluated once per stagnation window; cars mid-window are reported as fine.
        Retiring stalled cars early is what stops one hopeless genome from holding the
        entire generation hostage for the full step budget.
        """
        if len(active) == 0:
            return np.zeros(0, dtype=bool)
        window_length = max(1, round(self.config.stagnation_window_s / dt))
        due = self.window_steps[active] >= window_length
        if not due.any():
            return np.zeros(len(active), dtype=bool)

        gained = self.high_water[active] - self.window_start[active]
        result = due & (gained < self.config.min_progress_per_window)

        # Reset only the windows that were actually evaluated.
        due_ids = active[due]
        self.window_start[due_ids] = self.high_water[due_ids]
        self.window_steps[due_ids] = 0
        return result

    # -- outputs -----------------------------------------------------------------

    @property
    def laps_completed(self) -> np.ndarray:
        """Whole laps of forward progress, derived from the high-water mark.

        Deriving this from ``high_water`` rather than counting raw gate crossings means
        a car cannot inflate it by shuffling back and forth across the start line.
        """
        return np.floor(np.maximum(self.high_water, 0.0)).astype(np.int64)

    def scores(self, mean_speed_normalised: np.ndarray, crashed: np.ndarray) -> np.ndarray:
        """Final fitness per car.

        Args:
            mean_speed_normalised: ``(n,)`` lifetime mean speed over max speed.
            crashed: ``(n,)`` boolean, ended the episode against a wall.
        """
        config = self.config
        progress = np.maximum(self.high_water, 0.0)

        reward = config.progress_weight * progress
        reward = reward + config.lap_bonus * self.laps_completed
        # Gate the speed tie-breaker on progress, capped at one lap's worth of credit:
        # a fast car that goes nowhere must not out-score a slow car that laps.
        reward = reward + (
            config.speed_weight
            * np.clip(mean_speed_normalised, 0.0, 1.0)
            * np.minimum(progress, 1.0)
        )
        reward = reward - config.crash_penalty * crashed.astype(np.float64)

        # NEAT tolerates negative fitness, but a floor of zero keeps species-mean
        # bookkeeping readable and stops the crash penalty from dominating generation 1,
        # where essentially every genome crashes.
        return np.maximum(reward, 0.0)
