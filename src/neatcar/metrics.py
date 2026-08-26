"""Run artifacts: where a training run writes itself down.

Every run gets its own directory so two runs cannot overwrite each other's results,
and everything needed to interpret or reproduce it lands in that one place: the
resolved config, a JSONL row per generation, the best genome so far, NEAT checkpoints
and optional plots.

The JSONL choice is deliberate. It is appended and flushed per generation, so a run
killed at generation 37 still has 37 usable rows -- the prototype wrote nothing at all
until the whole 10000-generation run returned. It is also trivially readable with
``pandas.read_json(..., lines=True)`` without this package installed.

matplotlib is imported *inside* :func:`write_plots`, so ``import neatcar.metrics`` stays
cheap and the dependency stays genuinely optional.
"""

from __future__ import annotations

import json
import logging
import pickle
import shutil
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

__all__ = ["GenerationRecord", "RunDirectory", "read_metrics"]

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class GenerationRecord:
    """One generation's worth of numbers.

    Kept flat and JSON-native so a row is a stable, self-describing schema rather than
    something only this package can parse.
    """

    generation: int
    #: Wall-clock seconds spent evaluating this generation.
    elapsed_s: float
    best_fitness: float
    mean_fitness: float
    median_fitness: float
    #: Best fitness seen in *any* generation so far, so a plot needs no post-processing.
    best_fitness_ever: float
    best_progress_laps: float
    max_laps: int
    population: int
    species: int
    #: Mean number of simulation steps survived, a readable proxy for competence.
    mean_steps: float
    total_env_steps: int
    #: Tally from :meth:`neatcar.simulation.EpisodeResult.reason_counts`.
    retire_reasons: dict[str, int] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))


class RunDirectory:
    """Filesystem layout for a single training run.

    Args:
        root: parent directory for runs, e.g. ``runs/``.
        name: subdirectory name; defaults to a UTC timestamp.
    """

    #: Files a run always produces, so callers do not hardcode names.
    METRICS_NAME = "metrics.jsonl"
    CONFIG_NAME = "config.toml"
    BEST_GENOME_NAME = "best_genome.pkl"
    NEAT_CONFIG_NAME = "neat_config.txt"

    def __init__(self, root: Path | str, name: str | None = None) -> None:
        stamp = name or datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        self.path = Path(root) / stamp
        self.checkpoints = self.path / "checkpoints"
        self.path.mkdir(parents=True, exist_ok=True)
        self.checkpoints.mkdir(exist_ok=True)
        self._metrics_path = self.path / self.METRICS_NAME
        self._records: list[GenerationRecord] = []

    def __repr__(self) -> str:
        return f"RunDirectory({str(self.path)!r})"

    # -- paths -------------------------------------------------------------------

    @property
    def metrics_path(self) -> Path:
        return self._metrics_path

    @property
    def best_genome_path(self) -> Path:
        return self.path / self.BEST_GENOME_NAME

    @property
    def checkpoint_prefix(self) -> Path:
        return self.checkpoints / "neat-checkpoint-"

    @property
    def records(self) -> list[GenerationRecord]:
        """Records appended so far, in order."""
        return list(self._records)

    # -- writes ------------------------------------------------------------------

    def snapshot_config(self, config_toml: str, neat_config_path: Path | str | None = None) -> None:
        """Record exactly what this run was configured with.

        Copies the NEAT config verbatim rather than summarising it, because "which
        mutation rates produced this genome" is unanswerable afterwards otherwise.
        """
        (self.path / self.CONFIG_NAME).write_text(config_toml, encoding="utf-8")
        if neat_config_path is not None:
            source = Path(neat_config_path)
            if source.is_file():
                shutil.copyfile(source, self.path / self.NEAT_CONFIG_NAME)
            else:
                logger.warning("NEAT config %s not found; not snapshotted", source)

    def append(self, record: GenerationRecord) -> None:
        """Append one generation and flush it to disk immediately.

        Opened and closed per row on purpose: an interpreter killed hard between
        generations still leaves a complete, valid file.
        """
        self._records.append(record)
        with self._metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(record.to_json() + "\n")

    def save_genome(self, genome: object, neat_config: object | None = None) -> Path:
        """Pickle the best genome, atomically.

        Written to a temporary file and moved into place, so a crash mid-write cannot
        leave a truncated pickle where a valid one used to be. The NEAT config travels
        with the genome because a genome alone cannot be turned back into a network.
        """
        payload = {"genome": genome, "neat_config": neat_config}
        target = self.best_genome_path
        temp = target.with_suffix(".pkl.tmp")
        with temp.open("wb") as handle:
            pickle.dump(payload, handle)
        temp.replace(target)
        return target

    def write_plots(self) -> Path | None:
        """Render the fitness curve. Returns ``None`` if matplotlib is unavailable.

        A missing plotting library must not fail a training run that has already
        succeeded, so the import error is caught and logged rather than raised.
        """
        if not self._records:
            return None
        try:
            import matplotlib

            matplotlib.use("Agg")  # no display in CI or on a training server
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning("matplotlib not installed; skipping plots")
            return None

        generations = [r.generation for r in self._records]
        figure, (top, bottom) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

        top.plot(generations, [r.best_fitness for r in self._records], label="best")
        top.plot(generations, [r.best_fitness_ever for r in self._records], "--", label="best ever")
        top.plot(generations, [r.mean_fitness for r in self._records], label="mean")
        top.plot(generations, [r.median_fitness for r in self._records], ":", label="median")
        top.set_ylabel("fitness")
        top.set_title("neatcar training")
        top.legend()
        top.grid(alpha=0.3)

        bottom.plot(generations, [r.best_progress_laps for r in self._records], label="best laps")
        bottom.axhline(1.0, color="grey", linestyle="--", linewidth=1, label="one lap")
        bottom.set_xlabel("generation")
        bottom.set_ylabel("laps")
        bottom.legend()
        bottom.grid(alpha=0.3)

        target = self.path / "fitness.png"
        figure.tight_layout()
        figure.savefig(target, dpi=120)
        plt.close(figure)
        return target


def read_metrics(path: Path | str) -> list[dict[str, Any]]:
    """Read a ``metrics.jsonl`` back, skipping any row that will not parse.

    A run killed mid-write leaves a partial last row; that is expected, not corrupt. A
    bad row anywhere else is skipped too rather than losing the whole file, so the
    warning names the line number instead of assuming it was the last one.
    """
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError:
                logger.warning("ignoring unparseable row %d of %s", number, path)
    return rows
