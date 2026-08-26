"""Tests for :mod:`neatcar.cli`.

The CLI is the only layer allowed to print or to configure logging, so these tests are
about *wiring*: exit codes, defaults, and the fact that heavy imports stay inside the
command that needs them. ``build_parser`` is separate from ``main`` precisely so parsing
can be asserted without running a simulation.

Commands that need NEAT or pygame are exercised only on their error paths. The real
training run is :mod:`tests.test_training`, marked ``slow``.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

import pytest

from neatcar import cli
from neatcar.config import Config
from tests.conftest import RING_RADIUS, ring_config, ring_wall_mask, write_mask_png


@pytest.fixture(autouse=True)
def isolate_logging() -> Iterator[None]:
    """Undo ``configure_logging`` after each test.

    It sets ``propagate = False`` on the ``neatcar`` logger, which is right for a CLI --
    it stops the host application's handlers duplicating every line -- and fatal for
    ``caplog`` in every test that runs afterwards, because pytest captures at the root.

    It is also why the tests below assert on ``capsys.readouterr().err`` rather than
    ``caplog.text``: once ``main`` has configured logging, the package logger no longer
    reaches the root handler pytest captures. Reading the stream is the more faithful
    assertion anyway -- it is what the operator actually sees.
    """
    package_logger = logging.getLogger("neatcar")
    saved = (list(package_logger.handlers), package_logger.level, package_logger.propagate)
    try:
        yield
    finally:
        package_logger.handlers = saved[0]
        package_logger.setLevel(saved[1])
        package_logger.propagate = saved[2]


@pytest.fixture
def ring_toml(tmp_path: Path) -> Path:
    """A real config file on disk pointing at a ring border mask.

    ``main`` takes a path, not a :class:`Config`, so the file is the interface under test.
    """
    write_mask_png(ring_wall_mask(), tmp_path / "border.png")
    file = tmp_path / "neatcar.toml"
    file.write_text(ring_config(tmp_path).to_toml(), encoding="utf-8")
    return file


# -- parsing ---------------------------------------------------------------------------------


def test_a_command_is_required() -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.build_parser().parse_args([])
    assert exit_info.value.code == 2


def test_an_unknown_command_is_rejected() -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.build_parser().parse_args(["evolve"])
    assert exit_info.value.code == 2


def test_help_exits_cleanly() -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.build_parser().parse_args(["--help"])
    assert exit_info.value.code == 0


@pytest.mark.parametrize("command", ["train", "replay", "benchmark", "info", "track"])
def test_every_command_is_dispatchable(command: str) -> None:
    """A subparser with no entry in ``_COMMANDS`` would be a ``KeyError`` at runtime."""
    args = cli.build_parser().parse_args([command])
    assert args.command == command
    assert command in cli._COMMANDS


def test_train_flags_default_to_none_so_the_config_wins() -> None:
    """``None`` means "not specified": the config file's value must survive.

    A default of ``0`` or ``100`` here would silently override whatever the config said,
    which is the subtlest way for a CLI to make a config file useless.
    """
    args = cli.build_parser().parse_args(["train"])
    assert args.generations is None
    assert args.workers is None
    assert args.seed is None
    assert args.run_name is None
    assert args.headless is False
    assert args.no_plots is False


def test_train_flags_are_parsed() -> None:
    args = cli.build_parser().parse_args(
        ["train", "--headless", "-j", "8", "-g", "40", "--seed", "7", "--run-name", "x"]
    )
    assert (args.workers, args.generations, args.seed, args.run_name) == (8, 40, 7, "x")
    assert args.headless is True


def test_replay_takes_an_optional_genome_path() -> None:
    assert cli.build_parser().parse_args(["replay"]).genome is None
    assert cli.build_parser().parse_args(["replay", "g.pkl"]).genome == "g.pkl"
    assert cli.build_parser().parse_args(["replay", "-n", "3"]).loops == 3


def test_benchmark_has_usable_defaults() -> None:
    args = cli.build_parser().parse_args(["benchmark"])
    assert args.cars == 100
    assert args.steps == 1000


def test_track_writes_to_the_working_directory_by_default() -> None:
    args = cli.build_parser().parse_args(["track"])
    assert args.out == Path("track_debug.png")
    assert args.stats is False


def test_verbosity_counts_and_quiet_is_a_flag() -> None:
    assert cli.build_parser().parse_args(["-vv", "info"]).verbose == 2
    assert cli.build_parser().parse_args(["-q", "info"]).quiet is True


# -- configuration loading -------------------------------------------------------------------


def test_a_missing_config_file_exits_two(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exit 2 is "you asked for something impossible", not 1 ("it went wrong")."""
    assert cli.main(["-c", str(tmp_path / "absent.toml"), "info"]) == 2
    assert "could not load configuration" in capsys.readouterr().err


def test_a_malformed_config_file_exits_two(tmp_path: Path) -> None:
    file = tmp_path / "bad.toml"
    file.write_text("[car\n", encoding="utf-8")
    assert cli.main(["-c", str(file), "info"]) == 2


def test_an_unknown_config_key_exits_two(tmp_path: Path) -> None:
    """A typo in a config file must stop the run, not be quietly ignored."""
    file = tmp_path / "typo.toml"
    file.write_text("[car]\nmax_speed = 400.0\n", encoding="utf-8")
    assert cli.main(["-c", str(file), "info"]) == 2


# -- info ------------------------------------------------------------------------------------


def test_info_reports_the_resolved_config_and_track(
    ring_toml: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["-c", str(ring_toml), "info"]) == 0
    out = capsys.readouterr().out

    assert "[resolved configuration]" in out
    assert "observation_size    = 6" in out
    assert "lap length" in out
    assert "start heading" in out


def test_info_marks_a_missing_asset_without_failing(
    ring_toml: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The ring fixture has no surface image, and the track still derives from the mask."""
    assert cli.main(["-c", str(ring_toml), "info"]) == 0
    assert "MISSING" in capsys.readouterr().out


def test_info_round_trips_its_own_output(
    ring_toml: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The config it prints is TOML, so it can be pasted straight back into a file."""
    cli.main(["-c", str(ring_toml), "info"])
    printed = capsys.readouterr().out
    body = printed.split("[resolved configuration]\n", 1)[1].split("\n[derived]", 1)[0]

    reparsed = tmp = Path(ring_toml).with_name("reparsed.toml")
    tmp.write_text(body, encoding="utf-8")
    assert Config.load(reparsed).track.width == 240


def test_info_exits_one_when_the_track_cannot_be_derived(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing border mask is a real failure, and 1 distinguishes it from a bad flag."""
    file = tmp_path / "neatcar.toml"
    file.write_text(ring_config(tmp_path).to_toml(), encoding="utf-8")

    assert cli.main(["-c", str(file), "info"]) == 1
    assert "could not derive the track" in capsys.readouterr().err


# -- track -----------------------------------------------------------------------------------


def test_track_writes_a_png(
    ring_toml: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "nested" / "debug.png"
    assert cli.main(["-c", str(ring_toml), "track", "-o", str(out)]) == 0

    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert str(out) in capsys.readouterr().out


def test_track_stats_reports_the_curvature_of_the_ring(
    ring_toml: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """On a ring every corner is the same, so the numbers are checkable by hand.

    This is the check that distinguishes an unlappable track from a broken fitness
    function, which otherwise look identical from the training curve.

    The **median** is asserted tightly and the minimum only loosely, because a
    three-point circumradius is a badly conditioned estimator: the centreline is traced
    on a pixel grid, and over a 30px span the sagitta on a 75px arc is only ~1.5px, so
    half a pixel of tracing noise in the middle node moves that one estimate by tens of
    percent. Across 78 nodes the minimum is therefore a noise floor, not a corner --
    which is exactly why the report prints the 5th percentile and median beside it.
    """
    assert cli.main(["-c", str(ring_toml), "track", "-o", str(tmp_path / "d.png"), "--stats"]) == 0
    out = capsys.readouterr().out

    def stat(label: str) -> float:
        return float(out.split(f"{label:19s} = ")[1].split(" px")[0])

    assert "[centreline curvature]" in out
    assert stat("median") == pytest.approx(RING_RADIUS, rel=0.05)
    assert stat("5th percentile") == pytest.approx(RING_RADIUS, rel=0.2)
    assert RING_RADIUS * 0.5 < stat("tightest corner") <= stat("5th percentile")

    # Half the 30px road, less the half-pixel the rasterised annulus loses at its edges.
    assert stat("median clearance") == pytest.approx(15.0, abs=1.0)


# -- benchmark -------------------------------------------------------------------------------


def test_benchmark_reports_throughput(ring_toml: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["-c", str(ring_toml), "benchmark", "-n", "8", "-s", "20"]) == 0
    out = capsys.readouterr().out

    assert "car-steps/sec" in out
    assert "realtime" in out
    assert int(out.split("cars               ")[1].split()[0]) == 8


# -- train guards ----------------------------------------------------------------------------


def test_parallel_training_requires_headless(
    ring_toml: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One window cannot be driven from eight processes, and silently dropping to one
    worker would make ``-j 8`` a lie."""
    assert cli.main(["-c", str(ring_toml), "train", "-j", "8"]) == 2
    assert "needs --headless" in capsys.readouterr().err


def test_the_guard_does_not_import_neat(ring_toml: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The argument check is pure, so it must not pay for -- or require -- NEAT."""
    import builtins

    real_import = builtins.__import__

    def refuse_neat(name: str, *args: object, **kwargs: object) -> object:
        if name == "neat" or name.startswith("neat."):
            raise AssertionError(f"the -j guard imported {name}")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", refuse_neat)
    assert cli.main(["-c", str(ring_toml), "train", "-j", "2"]) == 2


def test_single_worker_windowed_training_is_allowed() -> None:
    """``-j 1`` is in-process, so it is compatible with a window."""
    args = cli.build_parser().parse_args(["train", "-j", "1"])
    assert args.workers == 1 and args.headless is False


# -- replay ----------------------------------------------------------------------------------


def test_replay_of_a_missing_genome_exits_one(
    ring_toml: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("neat")
    code = cli.main(["-c", str(ring_toml), "replay", str(tmp_path / "absent.pkl"), "--headless"])
    assert code == 1
    assert "absent.pkl" in capsys.readouterr().err


# -- top-level behaviour ---------------------------------------------------------------------


def test_an_interrupt_exits_one_hundred_and_thirty(
    ring_toml: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``Ctrl+C`` is the normal way to stop training, and 130 is its conventional code."""

    def interrupted(args: object, config: object) -> int:
        raise KeyboardInterrupt

    monkeypatch.setitem(cli._COMMANDS, "info", interrupted)
    assert cli.main(["-c", str(ring_toml), "info"]) == 130


def test_a_missing_file_inside_a_command_exits_one(
    ring_toml: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(args: object, config: object) -> int:
        raise FileNotFoundError("assets/car.png")

    monkeypatch.setitem(cli._COMMANDS, "info", missing)
    assert cli.main(["-c", str(ring_toml), "info"]) == 1


def test_logging_goes_to_stderr_not_stdout(
    ring_toml: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """So ``neatcar info > config.toml`` produces a clean file."""
    cli.main(["-c", str(ring_toml), "-v", "info"])
    captured = capsys.readouterr()

    assert "[resolved configuration]" in captured.out
    # `-v` guarantees the track derivation logged something, so this is a real comparison
    # and not two empty strings agreeing with each other.
    assert "neatcar.track" in captured.err
    for level in ("DEBUG", "INFO", "WARNING", "ERROR"):
        assert level not in captured.out


def test_quiet_suppresses_info_logging(ring_toml: Path) -> None:
    cli.main(["-c", str(ring_toml), "-q", "info"])
    assert logging.getLogger("neatcar").level == logging.WARNING


def test_verbose_enables_debug_logging(ring_toml: Path) -> None:
    cli.main(["-c", str(ring_toml), "-v", "info"])
    assert logging.getLogger("neatcar").level == logging.DEBUG
