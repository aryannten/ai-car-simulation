"""Load a trained genome and watch it drive.

Imports ``neat`` because a pickled genome is inert without the genome classes and the
config that shaped it -- see :mod:`neatcar.training` for the same reasoning.

Genomes saved by :meth:`neatcar.metrics.RunDirectory.save_genome` carry their NEAT config
alongside them, so a replay does not depend on ``neat_config.txt`` still matching the run
that produced it. Bare genomes -- the prototype's format -- are still accepted, falling
back to the configured file.
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import neat

from neatcar.config import Config
from neatcar.evaluators import run_episode
from neatcar.simulation import EpisodeResult, Simulation
from neatcar.track import Track
from neatcar.training import load_neat_config

__all__ = ["LoadedGenome", "ReplayError", "load_genome", "replay"]

logger = logging.getLogger(__name__)


class ReplayError(RuntimeError):
    """Raised when a genome cannot be loaded or is incompatible with the config."""


@dataclass(slots=True)
class LoadedGenome:
    """A genome plus the NEAT config needed to turn it into a network."""

    genome: Any
    neat_config: neat.Config
    path: Path

    @property
    def num_inputs(self) -> int:
        return int(self.neat_config.genome_config.num_inputs)

    def build_network(self) -> Any:
        return neat.nn.FeedForwardNetwork.create(self.genome, self.neat_config)


def _default_genome_path(config: Config) -> Path:
    """Find a genome to replay: the configured path, else the newest run's best.

    Looking in ``runs/`` matters because :func:`neatcar.training.train` writes there, so
    ``neatcar replay`` immediately after ``neatcar train`` should just work.
    """
    configured = config.resolve(config.train.best_genome_path)
    if configured.is_file():
        return configured

    runs_dir = config.resolve(config.train.runs_dir)
    if runs_dir.is_dir():
        candidates = sorted(
            runs_dir.glob("*/best_genome.pkl"), key=lambda p: p.stat().st_mtime, reverse=True
        )
        if candidates:
            return candidates[0]
    raise ReplayError(
        f"no genome found at {configured} and no runs under {runs_dir}; train one first"
    )


def load_genome(config: Config, path: str | Path | None = None) -> LoadedGenome:
    """Unpickle a genome and reconcile its input width against the simulation."""
    target = Path(path) if path is not None else _default_genome_path(config)
    if not target.is_file():
        raise ReplayError(f"genome file not found: {target}")

    with target.open("rb") as handle:
        payload = pickle.load(handle)

    if isinstance(payload, dict) and "genome" in payload:
        genome = payload["genome"]
        neat_config = payload.get("neat_config")
    else:
        # Prototype format: a bare genome with no config attached.
        genome, neat_config = payload, None

    if neat_config is None:
        logger.info("%s has no embedded NEAT config; falling back to the configured file", target)
        neat_config = load_neat_config(
            config.resolve(config.train.neat_config),
            observation_size=config.observation_size,
            action_size=config.action_size,
        )

    loaded = LoadedGenome(genome=genome, neat_config=neat_config, path=target)
    if loaded.num_inputs != config.observation_size:
        raise ReplayError(
            f"{target} expects {loaded.num_inputs} inputs but the current sensor "
            f"configuration produces {config.observation_size}. This genome was trained "
            f"against a different observation space and cannot be replayed as-is; retrain "
            f"or restore the matching [sensors] settings."
        )
    return loaded


def replay(
    config: Config,
    *,
    genome_path: str | Path | None = None,
    render: bool = True,
    loops: int = 0,
    track: Track | None = None,
) -> EpisodeResult:
    """Run one genome, optionally on screen.

    Args:
        config: resolved config.
        genome_path: which genome; defaults to the configured path or the newest run.
        render: open a window. ``False`` scores the genome headlessly.
        loops: how many times to repeat. ``0`` means loop until the window is closed
            when rendering, or exactly once when headless.
        track: reuse already-derived geometry.

    Returns:
        The final :class:`~neatcar.simulation.EpisodeResult`.
    """
    loaded = load_genome(config, genome_path)
    logger.info("replaying %s (%d inputs)", loaded.path, loaded.num_inputs)

    derived = track if track is not None else Track.from_config(config, load_surface=render)
    simulation = Simulation.create(config, derived)
    policy = loaded.build_network().activate

    if not render:
        headless = run_episode([policy], simulation)
        _log_outcome(headless)
        return headless

    from neatcar.render import Renderer

    # Loop state lives in a dict rather than closure cells so ``on_step`` can be defined
    # once, outside the retry loop, instead of rebound on every restart.
    flags = {"stop": False, "aborted": False}
    result: EpisodeResult | None = None

    with Renderer(config) as renderer:
        renderer.open(derived)
        status = {"genome": loaded.path.name}

        def on_step(sim: Simulation) -> bool:
            command = renderer.pump()
            if command.quit:
                flags["stop"] = True
                flags["aborted"] = True
                return False
            if command.restart:
                flags["aborted"] = True
                return False
            # Keep drawing while paused, otherwise the window appears frozen and stops
            # reporting events to the window manager.
            while renderer.paused and not flags["stop"]:
                if renderer.pump().quit:
                    flags["stop"] = True
                    flags["aborted"] = True
                    return False
                renderer.draw(sim, status)
            renderer.draw(sim, status)
            return True

        remaining = loops if loops > 0 else -1
        while not flags["stop"]:
            flags["aborted"] = False
            result = run_episode([policy], simulation, on_step=on_step)
            if not flags["aborted"]:
                _log_outcome(result)
            if remaining > 0:
                remaining -= 1
                if remaining == 0:
                    break

    if result is None:  # window closed before a single step completed
        raise ReplayError("replay window was closed before the episode started")
    return result


def _log_outcome(result: EpisodeResult) -> None:
    logger.info(
        "fitness %.1f | %.3f laps | %d steps | %s",
        result.best_fitness,
        result.best_progress,
        result.total_steps,
        ", ".join(f"{k}={v}" for k, v in result.reason_counts().items()) or "-",
    )
