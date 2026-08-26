"""Tests for :mod:`neatcar.metrics`.

Prototype defect 6 is the one this module exists to fix: the best genome was pickled only
after ``p.run(..., 10000)`` returned, so ``Ctrl+C`` at generation 400 lost everything. The
tests that matter here are therefore about **durability under interruption** --

* :func:`test_a_row_is_on_disk_before_append_returns`
* :func:`test_a_half_written_genome_cannot_replace_a_good_one`
* :func:`test_a_truncated_final_row_is_skipped_not_fatal`

-- rather than about the numbers themselves. The rest of the module is plain bookkeeping.
"""

from __future__ import annotations

import json
import logging
import pickle
import re
from dataclasses import asdict, fields
from pathlib import Path

import pytest

from neatcar.config import Config
from neatcar.metrics import GenerationRecord, RunDirectory, read_metrics


def make_record(generation: int = 0, **overrides: object) -> GenerationRecord:
    values: dict[str, object] = {
        "generation": generation,
        "elapsed_s": 1.5,
        "best_fitness": 100.0 * (generation + 1),
        "mean_fitness": 40.0,
        "median_fitness": 30.0,
        "best_fitness_ever": 100.0 * (generation + 1),
        "best_progress_laps": 0.25 * generation,
        "max_laps": generation // 4,
        "population": 100,
        "species": 5,
        "mean_steps": 220.5,
        "total_env_steps": 22050,
        "retire_reasons": {"crashed": 90, "stagnated": 10},
    }
    values.update(overrides)
    return GenerationRecord(**values)  # type: ignore[arg-type]


@pytest.fixture
def run(tmp_path: Path) -> RunDirectory:
    return RunDirectory(tmp_path / "runs", name="20260101-000000")


# -- the record ------------------------------------------------------------------------------


def test_a_record_serialises_every_field() -> None:
    """A field added without a JSON representation would silently vanish from the log."""
    parsed = json.loads(make_record().to_json())
    assert set(parsed) == {f.name for f in fields(GenerationRecord)}
    assert parsed == asdict(make_record())


def test_a_record_is_one_line() -> None:
    """JSONL, so an embedded newline would split one generation across two rows."""
    assert "\n" not in make_record().to_json()


def test_the_row_schema_is_json_native() -> None:
    """No numpy scalars: ``json`` cannot serialise ``np.float64`` and the writer has no
    encoder hook, so a caller passing one straight from an ``EpisodeResult`` must convert."""
    row = json.loads(make_record().to_json())
    for key, value in row.items():
        assert isinstance(value, (int, float, str, dict)), key


# -- layout ----------------------------------------------------------------------------------


def test_the_directory_and_its_checkpoints_are_created(tmp_path: Path) -> None:
    run = RunDirectory(tmp_path / "deep" / "runs", name="r1")
    assert run.path.is_dir()
    assert run.checkpoints.is_dir()
    assert run.checkpoint_prefix.parent == run.checkpoints


def test_the_default_name_is_a_utc_timestamp(tmp_path: Path) -> None:
    """Sortable, and unique enough that two runs a second apart cannot collide."""
    run = RunDirectory(tmp_path)
    assert re.fullmatch(r"\d{8}-\d{6}", run.path.name)


def test_reopening_an_existing_run_directory_is_not_an_error(tmp_path: Path) -> None:
    """Resuming from a checkpoint reuses the directory it is resuming."""
    first = RunDirectory(tmp_path, name="same")
    second = RunDirectory(tmp_path, name="same")
    assert first.path == second.path


def test_named_files_are_not_hardcoded_by_callers(run: RunDirectory) -> None:
    assert run.metrics_path == run.path / RunDirectory.METRICS_NAME
    assert run.best_genome_path == run.path / RunDirectory.BEST_GENOME_NAME


# -- durability ------------------------------------------------------------------------------


def test_a_row_is_on_disk_before_append_returns(run: RunDirectory) -> None:
    """The fix for defect 6: a run killed at generation 3 keeps three usable rows.

    The file is opened and closed per row, so there is no buffered tail to lose -- reading
    it from the outside immediately after ``append`` has to show everything.
    """
    for generation in range(3):
        run.append(make_record(generation))
        rows = read_metrics(run.metrics_path)
        assert len(rows) == generation + 1
        assert rows[-1]["generation"] == generation


def test_appending_never_truncates_earlier_rows(run: RunDirectory) -> None:
    for generation in range(5):
        run.append(make_record(generation))
    rows = read_metrics(run.metrics_path)
    assert [r["generation"] for r in rows] == [0, 1, 2, 3, 4]


def test_records_are_kept_in_memory_for_plotting(run: RunDirectory) -> None:
    run.append(make_record(0))
    run.append(make_record(1))
    assert [r.generation for r in run.records] == [0, 1]


def test_the_records_list_is_a_copy(run: RunDirectory) -> None:
    """Otherwise a caller iterating it while training appends gets a mutation error."""
    run.append(make_record(0))
    snapshot = run.records
    snapshot.clear()
    assert len(run.records) == 1


def test_a_genome_round_trips_with_the_config_it_needs(run: RunDirectory) -> None:
    """A genome alone cannot be rebuilt into a network, so the config travels with it."""
    path = run.save_genome({"key": 7}, neat_config="pretend-neat-config")
    payload = pickle.loads(path.read_bytes())

    assert payload["genome"] == {"key": 7}
    assert payload["neat_config"] == "pretend-neat-config"


def test_saving_leaves_no_temporary_file_behind(run: RunDirectory) -> None:
    run.save_genome({"key": 1})
    assert [p.name for p in run.path.iterdir() if p.suffix == ".tmp"] == []


def test_a_later_save_replaces_the_earlier_one(run: RunDirectory) -> None:
    run.save_genome({"generation": 1})
    run.save_genome({"generation": 2})
    assert pickle.loads(run.best_genome_path.read_bytes())["genome"] == {"generation": 2}


def test_a_half_written_genome_cannot_replace_a_good_one(
    run: RunDirectory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Write-to-temp-then-rename, so the *previous* best survives a crash mid-pickle.

    Saving every generation is what makes the run interruptible; it also means the file is
    being rewritten constantly, which is exactly when a naive writer loses both copies.
    """
    good = run.save_genome({"generation": 1})

    def explode(obj: object, handle: object) -> None:
        handle.write(b"\x80\x05partial")  # type: ignore[attr-defined]
        raise OSError("disk full")

    monkeypatch.setattr("neatcar.metrics.pickle.dump", explode)
    with pytest.raises(OSError, match="disk full"):
        run.save_genome({"generation": 2})

    assert pickle.loads(good.read_bytes())["genome"] == {"generation": 1}


def test_the_config_snapshot_is_loadable(run: RunDirectory, tmp_path: Path) -> None:
    """Which settings produced this genome has to be answerable months later."""
    original = Config.default().with_root(str(tmp_path))
    run.snapshot_config(original.to_toml())

    snapshot = run.path / RunDirectory.CONFIG_NAME
    assert snapshot.is_file()
    assert Config.load(snapshot).with_root(str(tmp_path)) == original


def test_the_neat_config_is_copied_verbatim(run: RunDirectory, tmp_path: Path) -> None:
    """Summarising it would lose the mutation rates, which are the interesting part."""
    source = tmp_path / "neat_config.txt"
    source.write_text("[NEAT]\nfitness_criterion = max\n", encoding="utf-8")
    run.snapshot_config("# config", neat_config_path=source)

    copied = run.path / RunDirectory.NEAT_CONFIG_NAME
    assert copied.read_text(encoding="utf-8") == source.read_text(encoding="utf-8")


def test_a_missing_neat_config_warns_and_carries_on(
    run: RunDirectory, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Losing the snapshot is not worth failing a training run over."""
    with caplog.at_level(logging.WARNING, logger="neatcar.metrics"):
        run.snapshot_config("# config", neat_config_path=tmp_path / "absent.txt")

    assert "not found" in caplog.text
    assert (run.path / RunDirectory.CONFIG_NAME).is_file()
    assert not (run.path / RunDirectory.NEAT_CONFIG_NAME).exists()


# -- reading back ----------------------------------------------------------------------------


def test_reading_back_gives_the_values_that_were_written(run: RunDirectory) -> None:
    record = make_record(4, best_fitness=1234.5)
    run.append(record)
    assert read_metrics(run.metrics_path) == [asdict(record)]


def test_a_truncated_final_row_is_skipped_not_fatal(
    run: RunDirectory, caplog: pytest.LogCaptureFixture
) -> None:
    """The expected state of a file whose process was killed between write and newline."""
    run.append(make_record(0))
    run.append(make_record(1))
    with run.metrics_path.open("a", encoding="utf-8") as handle:
        handle.write('{"generation":2,"elapsed')

    with caplog.at_level(logging.WARNING, logger="neatcar.metrics"):
        rows = read_metrics(run.metrics_path)

    assert [r["generation"] for r in rows] == [0, 1]
    assert "row 3" in caplog.text


def test_a_bad_row_in_the_middle_does_not_cost_the_rows_after_it(
    run: RunDirectory, caplog: pytest.LogCaptureFixture
) -> None:
    """The warning names the line, because "final row" would be a lie here."""
    lines = [make_record(0).to_json(), "{oops", make_record(2).to_json()]
    run.metrics_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="neatcar.metrics"):
        rows = read_metrics(run.metrics_path)

    assert [r["generation"] for r in rows] == [0, 2]
    assert "row 2" in caplog.text


def test_blank_lines_are_ignored_silently(run: RunDirectory) -> None:
    run.metrics_path.write_text(make_record(0).to_json() + "\n\n\n", encoding="utf-8")
    assert len(read_metrics(run.metrics_path)) == 1


def test_reading_an_empty_file_gives_no_rows(run: RunDirectory) -> None:
    run.metrics_path.write_text("", encoding="utf-8")
    assert read_metrics(run.metrics_path) == []


# -- plots -----------------------------------------------------------------------------------


def test_no_records_means_no_plot(run: RunDirectory) -> None:
    assert run.write_plots() is None


def test_plotting_writes_a_png(run: RunDirectory) -> None:
    pytest.importorskip("matplotlib")
    for generation in range(6):
        run.append(make_record(generation))

    target = run.write_plots()
    assert target is not None
    assert target.name == "fitness.png"
    assert target.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_a_missing_matplotlib_skips_plots_instead_of_failing(
    run: RunDirectory, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A finished 40-generation run must not be reported as failed over a missing plot."""
    run.append(make_record(0))
    real_import = __import__  # resolved now, so it is the unpatched one

    def no_matplotlib(name: str, *args: object, **kwargs: object) -> object:
        if name.startswith("matplotlib"):
            raise ImportError("no matplotlib")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("builtins.__import__", no_matplotlib)
    with caplog.at_level(logging.WARNING, logger="neatcar.metrics"):
        assert run.write_plots() is None
    assert "matplotlib" in caplog.text
