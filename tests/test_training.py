"""Tests for :mod:`neatcar.training` -- the NEAT glue.

``CLAUDE.md`` names this module and :mod:`neatcar.render` as the two least-verified parts
of the rebuild, so this file goes past "it starts": every test that runs an evolution runs
a real one, on the synthetic ring, and asserts on what landed on disk.

Three contracts are worth the runtime:

**Prototype defect 6, the interruption.** The prototype pickled the best genome only after
``p.run(..., 10000)`` returned, so ``Ctrl+C`` at generation 400 destroyed the run.
:func:`test_an_interrupted_run_keeps_everything_it_had` interrupts a run mid-flight and
asserts the genome on disk loads and drives.

**The ``num_inputs`` reconciliation.** ``neat-python`` computes ``input_keys`` from
``num_inputs`` once at construction and never again, so assigning ``num_inputs`` alone
yields a config that reports the new width while still *building* the old one. That is a
silent, plausible-looking failure, and
:func:`test_overriding_the_input_width_also_rewrites_the_input_keys` pins it by inspecting
a genome that was actually constructed.

**Parallel evaluation agreeing with serial.** ``-j 4`` splits the population into chunks
that become independent episodes, so it is not obviously equivalent to one big episode.
:func:`test_parallel_evaluation_agrees_with_serial_exactly` shows it is, bit for bit.

The evolutions are marked ``slow``; ``pytest -m "not slow"`` keeps the pure-function tests.
"""

from __future__ import annotations

import logging
import os
import pickle
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from neatcar.config import Config, SensorConfig
from neatcar.metrics import read_metrics
from tests.conftest import ring_config, ring_wall_mask, write_mask_png

neat = pytest.importorskip("neat", reason="training needs neat-python")

from neatcar import training  # noqa: E402  (after the skip, so a bare install still collects)
from neatcar.training import load_neat_config, train  # noqa: E402

#: The NEAT config the repository ships, used as the base for the small test variants so
#: the shipped file is exercised rather than a hand-written stand-in.
REPO_NEAT_CONFIG = Path(__file__).resolve().parents[1] / "neat_config.txt"


def neat_config_text() -> str:
    if not REPO_NEAT_CONFIG.is_file():
        pytest.skip(f"no NEAT config to adapt: {REPO_NEAT_CONFIG}")
    return REPO_NEAT_CONFIG.read_text(encoding="utf-8")


def write_neat_config(path: Path, **settings: object) -> Path:
    """Copy the shipped NEAT config with some scalar settings substituted.

    Regex substitution rather than ``configparser`` round-tripping because the file's
    comments are the useful part of it and a round trip would strip them.
    """
    text = neat_config_text()
    for key, value in settings.items():
        text, count = re.subn(rf"(?m)^{key}\s*=.*$", f"{key} = {value}", text)
        assert count == 1, f"{key} appears {count} times in {REPO_NEAT_CONFIG.name}"
    path.write_text(text, encoding="utf-8")
    return path


# -- fixtures ---------------------------------------------------------------------------------


@pytest.fixture
def run_root(tmp_path: Path) -> Path:
    """A scratch project root holding a ring mask and a small NEAT config."""
    write_mask_png(ring_wall_mask(), tmp_path / "border.png")
    write_neat_config(tmp_path / "neat_config.txt", pop_size=12)
    return tmp_path


@pytest.fixture
def small_config(run_root: Path) -> Config:
    """Ring track, twelve genomes, short episodes, no spawn jitter.

    Jitter is off so that runs are comparable across worker counts -- see
    :func:`test_parallel_evaluation_agrees_with_serial_exactly` for why that matters.
    """
    config = ring_config(run_root)
    return replace(
        config,
        sim=replace(
            config.sim,
            max_steps=400,
            max_steps_per_car=400,
            start_jitter_px=0.0,
            start_jitter_deg=0.0,
        ),
    )


# -- the shipped NEAT config ------------------------------------------------------------------


def test_the_shipped_neat_config_already_matches_the_simulation(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The reconciliation is a safety net, not the normal path.

    If the shipped file needed overriding, every real run would open with two warnings and
    operators would learn to ignore them.
    """
    default = Config.default()
    with caplog.at_level(logging.WARNING, logger="neatcar.training"):
        loaded = load_neat_config(
            write_neat_config(tmp_path / "n.txt"),
            observation_size=default.observation_size,
            action_size=default.action_size,
        )

    assert loaded.genome_config.num_inputs == default.observation_size == 6
    assert loaded.genome_config.num_outputs == default.action_size == 2
    assert caplog.text == ""


def test_a_missing_neat_config_says_so(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="NEAT config not found"):
        load_neat_config(tmp_path / "absent.txt", observation_size=6, action_size=2)


def test_overriding_the_input_width_also_rewrites_the_input_keys(tmp_path: Path) -> None:
    """The neat-python 2.0 trap, checked on a genome that was really constructed.

    ``num_inputs`` is read once, in ``DefaultGenomeConfig.__init__``, to build
    ``input_keys``. Setting only ``num_inputs`` gives a config that *reports* six inputs
    and *builds* three-input genomes, and the network then silently ignores the sensors
    past the third -- a car driving on partial information with nothing logged.
    """
    path = write_neat_config(tmp_path / "narrow.txt", num_inputs=3)
    loaded = load_neat_config(path, observation_size=6, action_size=2)

    assert loaded.genome_config.num_inputs == 6
    assert loaded.genome_config.input_keys == [-1, -2, -3, -4, -5, -6]

    # The assertion that actually matters: a genome NEAT really built from this config
    # accepts six inputs. Going through Population is what supplies the innovation tracker
    # that `configure_new` needs, and it is the path training.py itself takes.
    population = neat.Population(loaded, seed=0)
    genome = next(iter(population.population.values()))
    network = neat.nn.FeedForwardNetwork.create(genome, loaded)
    assert len(network.input_nodes) == 6
    assert network.activate([0.0] * 6) is not None


def test_overriding_the_output_width_also_rewrites_the_output_keys(tmp_path: Path) -> None:
    path = write_neat_config(tmp_path / "wide.txt", num_outputs=5)
    loaded = load_neat_config(path, observation_size=6, action_size=2)

    assert loaded.genome_config.num_outputs == 2
    assert loaded.genome_config.output_keys == [0, 1]


def test_an_override_is_logged_loudly(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Silently reshaping the network would make a stale config file undebuggable."""
    path = write_neat_config(tmp_path / "narrow.txt", num_inputs=3, num_outputs=7)
    with caplog.at_level(logging.WARNING, logger="neatcar.training"):
        load_neat_config(path, observation_size=6, action_size=2)

    assert "num_inputs=3" in caplog.text
    assert "num_outputs=7" in caplog.text
    assert "narrow.txt" in caplog.text  # names the file, so the fix is obvious


def test_a_worker_does_not_repeat_the_override_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Twelve workers each saying it turns one useful warning into noise."""
    path = write_neat_config(tmp_path / "narrow.txt", num_inputs=3)
    with caplog.at_level(logging.WARNING, logger="neatcar.training"):
        loaded = load_neat_config(path, observation_size=6, action_size=2, warn=False)

    assert loaded.genome_config.num_inputs == 6  # still reconciled
    assert caplog.text == ""


def test_a_changed_sensor_set_flows_through_to_the_network(tmp_path: Path) -> None:
    """The simulation is the single source of truth, which is the point of the override."""
    config = Config(sensors=SensorConfig(angles_deg=(-60.0, 0.0, 60.0), include_speed=False))
    loaded = load_neat_config(
        write_neat_config(tmp_path / "n.txt"),
        observation_size=config.observation_size,
        action_size=config.action_size,
        warn=False,
    )
    assert config.observation_size == 3
    assert loaded.genome_config.num_inputs == 3


# -- chunking and worker counts ---------------------------------------------------------------


def test_chunks_cover_everything_exactly_once() -> None:
    """Fitnesses are reassembled by concatenating chunk results, so a dropped or
    duplicated genome would attach someone else's score to it."""
    items = [(key, None) for key in range(10)]
    for count in range(1, 13):
        chunks = training._chunk(items, count)
        assert [item for chunk in chunks for item in chunk] == items
        assert len(chunks) <= max(count, 1)


def test_chunking_preserves_order() -> None:
    """``Executor.map`` returns in submission order, and the reassembly relies on it."""
    items = [(key, None) for key in range(7)]
    flattened = [item for chunk in training._chunk(items, 3) for item in chunk]
    assert flattened == items


@pytest.mark.parametrize("count", [0, 1])
def test_a_single_chunk_is_not_split(count: int) -> None:
    items = [(key, None) for key in range(5)]
    assert training._chunk(items, count) == [items]


def test_chunking_an_almost_empty_population_does_not_produce_empty_chunks() -> None:
    """An empty chunk would reach ``run_episode`` as a zero-car episode."""
    assert training._chunk([(0, None)], 8) == [[(0, None)]]
    for chunk in training._chunk([(k, None) for k in range(3)], 8):
        assert chunk


def test_auto_worker_count_is_capped_below_the_core_count() -> None:
    """Measured scaling peaks at four and degrades past it, so ``workers=0`` must not mean
    "every core" -- the table in ``training._AUTO_WORKER_CAP`` is the evidence."""
    resolved = training._resolve_worker_count(0)
    assert 1 <= resolved <= training._AUTO_WORKER_CAP
    assert resolved <= (os.cpu_count() or 1)


def test_an_explicit_worker_count_is_clamped_to_the_machine() -> None:
    assert training._resolve_worker_count(10_000) == (os.cpu_count() or 1)
    assert training._resolve_worker_count(1) == 1


# -- real runs --------------------------------------------------------------------------------


@pytest.mark.slow
def test_a_short_run_produces_every_artifact(small_config: Config) -> None:
    """Everything needed to interpret or resume the run lands in one directory."""
    result = train(small_config, generations=3, workers=1, seed=0, run_name="short")

    assert result.generations_run == 3
    assert result.best_genome is not None
    assert result.best_fitness > 0.0
    assert not result.interrupted

    run_dir = result.run_dir
    assert run_dir.name == "short"
    assert {"metrics.jsonl", "config.toml", "neat_config.txt", "best_genome.pkl"} <= {
        path.name for path in run_dir.iterdir()
    }
    # The config snapshot has to be loadable, or it is decoration rather than a record.
    assert Config.load(run_dir / "config.toml").observation_size == small_config.observation_size


@pytest.mark.slow
def test_one_metrics_row_lands_per_generation(small_config: Config) -> None:
    """A row per generation, numbered from 1, is what makes the JSONL plottable as-is."""
    result = train(small_config, generations=4, workers=1, seed=0, write_plots=False)
    rows = read_metrics(result.run_dir / "metrics.jsonl")

    assert [row["generation"] for row in rows] == [1, 2, 3, 4]
    assert all(row["population"] == 12 for row in rows)
    # best_fitness_ever is a running maximum, so a plot needs no post-processing.
    ever = [row["best_fitness_ever"] for row in rows]
    assert ever == sorted(ever)
    assert ever[-1] == pytest.approx(result.best_fitness, abs=0.01)
    assert sum(row["total_env_steps"] for row in rows) > 0
    assert all(row["retire_reasons"] for row in rows)


@pytest.mark.slow
def test_the_best_genome_is_on_disk_before_the_run_ends(small_config: Config) -> None:
    """The core of the defect-6 fix: waiting until the end is what lost the prototype's runs."""
    seen: list[bool] = []

    def check(record: Any) -> None:
        seen.append((small_config.resolve("runs") / "watched" / "best_genome.pkl").is_file())

    train(
        small_config,
        generations=3,
        workers=1,
        seed=0,
        run_name="watched",
        write_plots=False,
        on_generation=check,
    )
    assert seen[0] is True, "nothing was saved after the first generation"
    assert all(seen)


@pytest.mark.slow
def test_an_interrupted_run_keeps_everything_it_had(small_config: Config) -> None:
    """Prototype defect 6, end to end.

    ``Ctrl+C`` mid-run is the *normal* way to stop training, so it has to be a supported
    exit rather than an error: the partial result is returned, flagged, and the genome on
    disk is loadable.
    """

    def stop_at_two(record: Any) -> None:
        if record.generation == 2:
            raise KeyboardInterrupt

    result = train(
        small_config,
        generations=500,  # far more than it will get through
        workers=1,
        seed=0,
        run_name="irq",
        write_plots=False,
        on_generation=stop_at_two,
    )

    assert result.interrupted is True
    assert result.generations_run == 2
    assert result.best_genome is not None
    assert [row["generation"] for row in read_metrics(result.run_dir / "metrics.jsonl")] == [1, 2]

    payload = pickle.loads((result.run_dir / "best_genome.pkl").read_bytes())
    assert payload["genome"] is not None
    assert payload["neat_config"] is not None  # a genome alone cannot become a network


@pytest.mark.slow
def test_a_saved_genome_replays_at_the_fitness_it_was_saved_with(small_config: Config) -> None:
    """The whole point of the artifact: ``neatcar replay`` after ``neatcar train`` works.

    Scored headlessly, so this asserts on the number rather than on a window opening. The
    episode is deterministic and jitter is off, so the replay must reproduce the training
    fitness rather than merely land near it.
    """
    from neatcar.replay import load_genome, replay

    trained = train(
        small_config, generations=4, workers=1, seed=0, run_name="rt", write_plots=False
    )

    loaded = load_genome(small_config, trained.run_dir / "best_genome.pkl")
    assert loaded.num_inputs == small_config.observation_size

    scored = replay(small_config, genome_path=trained.run_dir / "best_genome.pkl", render=False)
    assert scored.best_fitness == pytest.approx(trained.best_fitness, rel=1e-9)


@pytest.mark.slow
def test_parallel_evaluation_agrees_with_serial_exactly(small_config: Config) -> None:
    """``-j 3`` splits the population into three independent episodes. That has to be
    equivalent to one episode of twelve, or the worker count silently changes the results.

    Bit-exact is the right bar because per-car fitness does not depend on fleet
    composition -- ``tests/test_simulation.py`` proves that separately -- so chunking may
    reorder the work but cannot change any genome's score. The one thing that *is*
    chunk-sensitive is spawn jitter, which is indexed per car within an episode; the
    fixture turns it off, and the note on :func:`neatcar.training.train` records that
    ``-j`` is not bit-reproducible while it is on.
    """
    serial = train(small_config, generations=4, workers=1, seed=0, run_name="s", write_plots=False)
    parallel = train(
        small_config, generations=4, workers=3, seed=0, run_name="p", write_plots=False
    )

    assert parallel.best_fitness == serial.best_fitness
    assert parallel.best_laps == serial.best_laps

    def curve(result: Any) -> list[tuple[float, float]]:
        return [
            (row["best_fitness"], row["mean_fitness"])
            for row in read_metrics(result.run_dir / "metrics.jsonl")
        ]

    assert curve(parallel) == curve(serial)


@pytest.mark.slow
def test_the_same_seed_gives_the_same_run(small_config: Config) -> None:
    """Reproducibility is why ``Population(config, seed=...)`` is a hard 2.0 floor."""
    first = train(small_config, generations=3, workers=1, seed=7, run_name="a", write_plots=False)
    again = train(small_config, generations=3, workers=1, seed=7, run_name="b", write_plots=False)
    other = train(small_config, generations=3, workers=1, seed=8, run_name="c", write_plots=False)

    assert again.best_fitness == first.best_fitness
    assert other.best_fitness != first.best_fitness


@pytest.mark.slow
def test_a_per_step_hook_forces_one_worker(
    small_config: Config, caplog: pytest.LogCaptureFixture
) -> None:
    """This is how the windowed trainer watches a generation without importing pygame here.

    The steps happen inside the worker, so the callback cannot cross the process boundary
    -- dropping to one worker is the only correct resolution, and it must be logged rather
    than silently ignoring ``-j``.
    """
    steps: list[int] = []

    with caplog.at_level(logging.INFO, logger="neatcar.training"):
        result = train(
            small_config,
            generations=2,
            workers=4,
            seed=0,
            run_name="hooked",
            write_plots=False,
            on_step=lambda sim: steps.append(sim.step_index) is None,
        )

    assert steps, "the per-step hook never fired"
    assert "evaluating in-process" in caplog.text
    assert result.generations_run == 2


@pytest.mark.slow
def test_plots_are_written_only_when_asked(small_config: Config) -> None:
    pytest.importorskip("matplotlib")
    off = train(small_config, generations=2, workers=1, seed=0, run_name="off", write_plots=False)
    assert not (off.run_dir / "fitness.png").exists()

    on = train(small_config, generations=2, workers=1, seed=0, run_name="on", write_plots=True)
    assert (on.run_dir / "fitness.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.slow
def test_checkpoints_land_where_replay_can_find_them(run_root: Path) -> None:
    """Checkpoints are the other half of interruption recovery: the genome answers "what
    was the best", a checkpoint answers "carry on from here"."""
    config = ring_config(run_root)
    config = replace(
        config,
        train=replace(config.train, checkpoint_interval=2),
        sim=replace(config.sim, max_steps=300, max_steps_per_car=300),
    )
    result = train(config, generations=4, workers=1, seed=0, run_name="ckpt", write_plots=False)

    checkpoints = sorted((result.run_dir / "checkpoints").glob("neat-checkpoint-*"))
    assert checkpoints, "no checkpoint was written"
    restored = neat.Checkpointer.restore_checkpoint(str(checkpoints[-1]))
    assert restored.population


@pytest.mark.slow
def test_checkpointing_can_be_switched_off(run_root: Path) -> None:
    config = ring_config(run_root)
    config = replace(
        config,
        train=replace(config.train, checkpoint_interval=0),
        sim=replace(config.sim, max_steps=300, max_steps_per_car=300),
    )
    result = train(config, generations=3, workers=1, seed=0, run_name="nockpt", write_plots=False)
    assert list((result.run_dir / "checkpoints").iterdir()) == []


@pytest.mark.slow
def test_the_population_actually_learns(run_root: Path) -> None:
    """The claim the whole project rests on, and the one no unit test can make.

    A population of thirty on the 466px ring reliably goes from crashing within a car's
    length to completing laps. Asserting the *final* fitness alone would pass for a
    fitness function that rewarded standing still; asserting the improvement is what
    distinguishes learning from a lucky first generation.
    """
    write_neat_config(run_root / "neat30.txt", pop_size=30)
    config = ring_config(run_root)
    config = replace(
        config,
        train=replace(config.train, neat_config="neat30.txt"),
        sim=replace(config.sim, start_jitter_px=0.0, start_jitter_deg=0.0),
    )

    result = train(config, generations=10, workers=1, seed=0, run_name="learn", write_plots=False)
    rows = read_metrics(result.run_dir / "metrics.jsonl")

    first, last = rows[0], rows[-1]
    assert last["best_fitness_ever"] > first["best_fitness"] * 10
    assert last["best_progress_laps"] > 1.0, "no genome completed a lap in ten generations"
    assert result.best_laps > 1.0

    # Learning shows up in the mean too, not just in one lucky outlier.
    assert last["mean_fitness"] > first["mean_fitness"]
    # And the cars stop dying instantly: episodes get longer as they get competent.
    assert last["mean_steps"] > first["mean_steps"]
