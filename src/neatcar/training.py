"""NEAT training loop. The only module in the package that imports ``neat``.

Everything below the evaluator seam takes plain callables, so NEAT appears here and in
:mod:`neatcar.replay` and nowhere else. That is what keeps the simulation core testable
without evolving anything, and what keeps ``ProcessPoolExecutor`` workers cheap.

Two prototype failures this module exists to prevent:

**Losing the run to Ctrl+C.** The prototype pickled the best genome only after
``p.run(..., 10000)`` returned, so interrupting it destroyed every generation of work.
Here the best genome is written *every generation*, atomically, alongside NEAT
checkpoints, and ``KeyboardInterrupt`` is caught and the artifacts flushed.

**Silent observation/input mismatch.** ``num_inputs`` in the NEAT config and the sensor
count in :mod:`neatcar.config` are two numbers that must agree, edited in different
files. :func:`load_neat_config` reconciles them, treating the simulation as the single
source of truth and logging loudly when it has to override.
"""

from __future__ import annotations

import logging
import math
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import neat
import numpy as np

from neatcar.config import Config
from neatcar.evaluators import run_episode
from neatcar.metrics import GenerationRecord, RunDirectory
from neatcar.simulation import EpisodeResult, Simulation
from neatcar.track import Track

__all__ = ["TrainingResult", "load_neat_config", "train"]

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class TrainingResult:
    """What a finished (or interrupted) run produced."""

    best_genome: Any
    best_fitness: float
    best_laps: float
    generations_run: int
    run_dir: Path
    #: True when the run stopped because of Ctrl+C rather than reaching its generation
    #: budget. The artifacts are still valid.
    interrupted: bool = False


# -- NEAT config reconciliation ------------------------------------------------------


def load_neat_config(
    path: str | Path,
    *,
    observation_size: int,
    action_size: int,
    warn: bool = True,
) -> neat.Config:
    """Load a NEAT config file and force its IO width to match the simulation.

    ``neat-python`` derives ``input_keys`` from ``num_inputs`` once, at construction, and
    never recomputes it. Assigning ``num_inputs`` alone therefore produces a config that
    *claims* the new width while still building genomes with the old one -- verified
    against neat-python 2.0.0. Both fields are set here.

    Args:
        warn: log on override. Pool workers pass ``False``; the parent has already said
            it once and N workers repeating it is just noise.
    """
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"NEAT config not found: {config_path}")

    neat_config = neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        str(config_path),
    )
    genome_config = neat_config.genome_config

    if genome_config.num_inputs != observation_size:
        if warn:
            logger.warning(
                "%s declares num_inputs=%d but the configured sensor set produces %d "
                "observations; overriding to %d. Update the file to silence this.",
                config_path.name,
                genome_config.num_inputs,
                observation_size,
                observation_size,
            )
        genome_config.num_inputs = observation_size
        genome_config.input_keys = [-i - 1 for i in range(observation_size)]

    if genome_config.num_outputs != action_size:
        if warn:
            logger.warning(
                "%s declares num_outputs=%d but the car takes %d actions "
                "(steering, throttle); overriding to %d.",
                config_path.name,
                genome_config.num_outputs,
                action_size,
                action_size,
            )
        genome_config.num_outputs = action_size
        genome_config.output_keys = list(range(action_size))

    return neat_config


# -- worker-side evaluation ----------------------------------------------------------

#: Per-process cache. Populated by :func:`_worker_init` so that each worker derives the
#: track and loads the NEAT config once, not once per generation.
_WORKER: dict[str, Any] = {}


def _worker_init(config_dict: dict[str, Any], neat_config_path: str) -> None:
    """Initialise a pool worker.

    Runs once per process. The track comes from the ``.npz`` cache written by the parent,
    so this costs a file read rather than a few seconds of Dijkstra.
    """
    config = Config.from_dict(config_dict)
    _WORKER["config"] = config
    _WORKER["neat_config"] = load_neat_config(
        neat_config_path,
        observation_size=config.observation_size,
        action_size=config.action_size,
        warn=False,
    )
    _WORKER["simulation"] = Simulation.create(config, Track.from_config(config))


def _worker_evaluate(payload: bytes) -> bytes:
    """Evaluate one chunk of genomes. Args and return value are pickled by hand.

    Genome objects pickle fine, but sending them as a single ``bytes`` blob rather than a
    list keeps the amount of per-item pickling machinery the pool has to run down to one
    call, which measurably matters for a 100-genome population every generation.
    """
    genomes: list[tuple[int, Any]] = pickle.loads(payload)
    simulation: Simulation = _WORKER["simulation"]
    neat_config = _WORKER["neat_config"]
    result = _evaluate_chunk(genomes, simulation, neat_config)
    return pickle.dumps(result)


def _evaluate_chunk(
    genomes: list[tuple[int, Any]],
    simulation: Simulation,
    neat_config: neat.Config,
    on_step: Any = None,
) -> tuple[list[float], EpisodeResult]:
    """Run one episode with one car per genome and return their fitnesses."""
    policies = [
        neat.nn.FeedForwardNetwork.create(genome, neat_config).activate for _, genome in genomes
    ]
    result = run_episode(policies, simulation, on_step=on_step)
    return [float(value) for value in result.fitness], result


# -- the loop ------------------------------------------------------------------------


class _Trainer:
    """Owns the population, the run directory and the worker pool for one run."""

    def __init__(
        self,
        config: Config,
        *,
        generations: int,
        workers: int,
        seed: int | None,
        run_name: str | None,
        write_plots: bool,
        on_generation: Any = None,
        on_step: Any = None,
        track: Track | None = None,
    ) -> None:
        self.config = config
        self.generations = generations
        self.seed = seed
        self.write_plots = write_plots
        self.on_generation = on_generation
        self.on_step = on_step

        self.neat_config_path = config.resolve(config.train.neat_config)
        self.neat_config = load_neat_config(
            self.neat_config_path,
            observation_size=config.observation_size,
            action_size=config.action_size,
        )

        # Derive the track once in the parent. This also warms the .npz cache that the
        # workers read, so they never pay the derivation cost.
        self.track = track if track is not None else Track.from_config(config)
        self.simulation = Simulation.create(config, self.track)

        self.run = RunDirectory(config.resolve(config.train.runs_dir), run_name)
        self.run.snapshot_config(config.to_toml(), self.neat_config_path)

        self.workers = _resolve_worker_count(workers)
        if self.workers > 1 and on_step is not None:
            # A per-step callback cannot cross a process boundary: the steps happen in
            # the worker. Watching a run therefore forces single-process evaluation.
            logger.info("per-step hook supplied; evaluating in-process instead of %d", self.workers)
            self.workers = 1
        self.executor: ProcessPoolExecutor | None = None

        self.generation = 0
        self.best_genome: Any = None
        self.best_fitness = -math.inf
        self.best_laps = 0.0
        self.total_env_steps = 0
        self.population: neat.Population | None = None

    # -- pool ----------------------------------------------------------------

    def __enter__(self) -> _Trainer:
        if self.workers > 1:
            logger.info("starting %d worker processes", self.workers)
            self.executor = ProcessPoolExecutor(
                max_workers=self.workers,
                initializer=_worker_init,
                initargs=(self.config.to_dict(), str(self.neat_config_path)),
            )
        return self

    def __exit__(self, *exc: object) -> None:
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=True)
            self.executor = None

    # -- evaluation ----------------------------------------------------------

    def evaluate(self, genomes: list[tuple[int, Any]], neat_config: neat.Config) -> None:
        """NEAT's fitness callback. Assigns ``genome.fitness`` in place."""
        started = time.perf_counter()
        if self.executor is None:
            fitnesses, results = self._evaluate_serial(genomes, neat_config)
        else:
            fitnesses, results = self._evaluate_parallel(genomes)

        for (_, genome), value in zip(genomes, fitnesses, strict=True):
            genome.fitness = value

        self.generation += 1
        self._record(genomes, fitnesses, results, time.perf_counter() - started)

    def _evaluate_serial(
        self, genomes: list[tuple[int, Any]], neat_config: neat.Config
    ) -> tuple[list[float], list[EpisodeResult]]:
        fitnesses, result = _evaluate_chunk(genomes, self.simulation, neat_config, self.on_step)
        return fitnesses, [result]

    def _evaluate_parallel(
        self, genomes: list[tuple[int, Any]]
    ) -> tuple[list[float], list[EpisodeResult]]:
        assert self.executor is not None
        chunks = _chunk(genomes, self.workers)
        payloads = [pickle.dumps(chunk) for chunk in chunks]
        fitnesses: list[float] = []
        results: list[EpisodeResult] = []
        for blob in self.executor.map(_worker_evaluate, payloads):
            chunk_fitness, chunk_result = pickle.loads(blob)
            fitnesses.extend(chunk_fitness)
            results.append(chunk_result)
        return fitnesses, results

    # -- bookkeeping ---------------------------------------------------------

    def _record(
        self,
        genomes: list[tuple[int, Any]],
        fitnesses: list[float],
        results: list[EpisodeResult],
        elapsed: float,
    ) -> None:
        values = np.asarray(fitnesses, dtype=np.float64)
        best_index = int(values.argmax())
        generation_best = float(values[best_index])

        laps = max((float(np.max(r.progress)) for r in results if len(r.progress)), default=0.0)
        env_steps = sum(r.total_steps for r in results)
        self.total_env_steps += env_steps

        # Save whenever this generation beat the record. NEAT's own elitism can lose a
        # genome to a species going extinct, so "best ever" has to be tracked here.
        if generation_best > self.best_fitness:
            self.best_fitness = generation_best
            self.best_genome = genomes[best_index][1]
            self.best_laps = laps
            self.run.save_genome(self.best_genome, self.neat_config)

        reasons: dict[str, int] = {}
        for result in results:
            for name, count in result.reason_counts().items():
                reasons[name] = reasons.get(name, 0) + count

        mean_steps = float(np.mean([np.mean(r.steps) for r in results])) if results else 0.0
        species = len(self.population.species.species) if self.population is not None else 0

        record = GenerationRecord(
            generation=self.generation,
            elapsed_s=round(elapsed, 3),
            best_fitness=round(generation_best, 2),
            mean_fitness=round(float(values.mean()), 2),
            median_fitness=round(float(np.median(values)), 2),
            best_fitness_ever=round(self.best_fitness, 2),
            best_progress_laps=round(laps, 4),
            max_laps=max((r.max_laps for r in results), default=0),
            population=len(genomes),
            species=species,
            mean_steps=round(mean_steps, 1),
            total_env_steps=env_steps,
            retire_reasons=reasons,
        )
        self.run.append(record)

        logger.info(
            "gen %3d | best %8.1f (ever %8.1f) | mean %7.1f | laps %5.2f | "
            "species %2d | %4.1fs | %s",
            record.generation,
            record.best_fitness,
            record.best_fitness_ever,
            record.mean_fitness,
            record.best_progress_laps,
            record.species,
            record.elapsed_s,
            _format_reasons(reasons),
        )
        if self.on_generation is not None:
            self.on_generation(record)

    def finish(self, *, interrupted: bool) -> TrainingResult:
        """Flush plots and return the result. Safe to call after an interruption."""
        if self.write_plots:
            plot = self.run.write_plots()
            if plot is not None:
                logger.info("wrote %s", plot)
        if self.best_genome is not None:
            self.run.save_genome(self.best_genome, self.neat_config)
            logger.info(
                "best genome: fitness %.1f, %.2f laps -> %s",
                self.best_fitness,
                self.best_laps,
                self.run.best_genome_path,
            )
        else:
            logger.warning("no genome was evaluated; nothing to save")

        return TrainingResult(
            best_genome=self.best_genome,
            best_fitness=self.best_fitness if self.best_genome is not None else 0.0,
            best_laps=self.best_laps,
            generations_run=self.generation,
            run_dir=self.run.path,
            interrupted=interrupted,
        )


def train(
    config: Config,
    *,
    generations: int | None = None,
    workers: int | None = None,
    seed: int | None = None,
    run_name: str | None = None,
    write_plots: bool | None = None,
    on_generation: Any = None,
    on_step: Any = None,
    track: Track | None = None,
) -> TrainingResult:
    """Evolve a population and return the best genome found.

    Args:
        config: resolved :class:`~neatcar.config.Config`.
        generations: overrides ``config.train.generations``.
        workers: overrides ``config.train.workers``; 0 or 1 means in-process.
        seed: seeds NEAT's own RNG for a reproducible run.
        run_name: subdirectory under ``runs/``; defaults to a UTC timestamp.
        write_plots: overrides ``config.train.write_plots``.
        on_generation: called with each :class:`~neatcar.metrics.GenerationRecord`.
        on_step: per-step hook passed straight to
            :func:`~neatcar.evaluators.run_episode`; this is how a renderer watches
            training without this module knowing pygame exists. Forces one worker.
        track: reuse already-derived geometry instead of building it.

    ``KeyboardInterrupt`` is caught, not propagated: the artifacts are already on disk
    and the partial result is worth returning.

    Note:
        With *seed* set, a run is reproducible for a fixed *workers* value, and identical
        across worker counts as long as ``sim.start_jitter_px`` and
        ``sim.start_jitter_deg`` are zero. Jitter is drawn per car *within* an episode, so
        splitting the population into chunks changes which sample each genome gets. The
        distribution is unaffected -- only the pairing -- so ``-j`` remains sound for
        training; it is just not bit-comparable against a different ``-j``.
    """
    train_config = config.train
    total = generations if generations is not None else train_config.generations
    trainer = _Trainer(
        config,
        generations=total,
        workers=workers if workers is not None else train_config.workers,
        seed=seed,
        run_name=run_name,
        write_plots=write_plots if write_plots is not None else train_config.write_plots,
        on_generation=on_generation,
        on_step=on_step,
        track=track,
    )

    with trainer:
        population = neat.Population(trainer.neat_config, seed=seed)
        trainer.population = population
        population.add_reporter(neat.StatisticsReporter())
        if train_config.checkpoint_interval > 0:
            population.add_reporter(
                neat.Checkpointer(
                    generation_interval=train_config.checkpoint_interval,
                    filename_prefix=str(trainer.run.checkpoint_prefix),
                )
            )

        logger.info(
            "run %s | %d generations | pop %d | %d inputs -> %d outputs | %s",
            trainer.run.path.name,
            total,
            trainer.neat_config.pop_size,
            trainer.neat_config.genome_config.num_inputs,
            trainer.neat_config.genome_config.num_outputs,
            f"{trainer.workers} workers" if trainer.workers > 1 else "single process",
        )

        interrupted = False
        try:
            population.run(trainer.evaluate, total)
        except KeyboardInterrupt:
            interrupted = True
            logger.warning(
                "interrupted at generation %d; artifacts are in %s",
                trainer.generation,
                trainer.run.path,
            )
        except neat.CompleteExtinctionException:
            # Not an error: it means stagnation settings wiped every species. The best
            # genome so far is still the answer.
            logger.warning("all species went extinct at generation %d", trainer.generation)

        return trainer.finish(interrupted=interrupted)


# -- helpers -------------------------------------------------------------------------


#: Worker count that ``workers=0`` resolves to, capped deliberately low.
#:
#: Process parallelism has less headroom here than it looks, because the simulation is
#: already vectorised across the whole fleet. Splitting a population into W chunks means
#: W independent episodes, each running until *its own* slowest car retires, so the fixed
#: numpy overhead of a step is paid W times over. Measured on a 12-core machine, 5
#: generations, identical best fitness at every worker count:
#:
#: ===========  =========  =========  =========  =========
#: population   1 worker   4 workers  8 workers  12 workers
#: ===========  =========  =========  =========  =========
#: 100          3.78 s     3.02 s     3.13 s     3.44 s
#:              (1.00x)    (1.25x)    (1.21x)    (1.10x)
#: 400          10.98 s    5.68 s     5.84 s     6.57 s
#:              (1.00x)    (1.93x)    (1.88x)    (1.67x)
#: ===========  =========  =========  =========  =========
#:
#: Throughput peaks at four workers and *degrades* past it in both cases, so handing the
#: job every core available makes runs slower. Bigger populations amortise the overhead
#: better, which is the case where raising ``-j`` explicitly is worth it.
_AUTO_WORKER_CAP = 4


def _resolve_worker_count(requested: int) -> int:
    """Translate ``0`` into an auto value, and clamp to what the machine has."""
    available = os.cpu_count() or 1
    if requested <= 0:
        return max(1, min(_AUTO_WORKER_CAP, available))
    return min(requested, available)


def _chunk(items: list[tuple[int, Any]], count: int) -> list[list[tuple[int, Any]]]:
    """Split *items* into at most *count* near-equal chunks, preserving order.

    Order matters: fitnesses are reassembled by concatenating chunk results, so the
    chunks must come back in the order they went out (``Executor.map`` guarantees this).
    """
    if count <= 1 or len(items) <= 1:
        return [items]
    size = math.ceil(len(items) / count)
    return [items[i : i + size] for i in range(0, len(items), size)]


def _format_reasons(reasons: dict[str, int]) -> str:
    if not reasons:
        return "-"
    return " ".join(f"{name}={count}" for name, count in sorted(reasons.items()))
