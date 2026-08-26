"""Tests for :mod:`neatcar.config`.

Config is the layer most likely to fail silently, and it fails in two directions:

* A **typo in a key** that leaves the default in place. The prototype had no config at
  all -- constants were edited in place -- so this is new surface, and ``_build`` treats
  unknown keys as errors specifically so a mis-spelled tuning knob cannot be mistaken for
  one that does not work.
* A **wrong type** that coerces to something plausible. TOML's ``true`` is not 1 and
  ``2`` is not ``2.0`` for a field whose default is an int, and Python's
  ``bool``-is-an-``int`` inheritance makes both easy to get wrong.

:meth:`Config.to_toml` is hand-rolled because ``tomllib`` is read-only, so the
round-trip is a test rather than an assumption.
"""

from __future__ import annotations

import json
import tomllib
from dataclasses import fields
from pathlib import Path

import pytest

from neatcar.config import (
    CarConfig,
    Config,
    ConfigError,
    FitnessConfig,
    PathConfig,
    RenderConfig,
    SensorConfig,
    SimConfig,
    TrackConfig,
    TrainConfig,
)

SECTIONS = (
    PathConfig,
    TrackConfig,
    CarConfig,
    SensorConfig,
    FitnessConfig,
    SimConfig,
    TrainConfig,
    RenderConfig,
)


# -- defaults --------------------------------------------------------------------------------


def test_the_defaults_are_valid() -> None:
    """Every section validates itself in ``__post_init__``, so this exercises all of them."""
    assert Config.default() == Config()


def test_load_of_none_is_the_defaults() -> None:
    assert Config.load(None) == Config.default()


def test_config_is_frozen_so_workers_cannot_diverge(config: Config) -> None:
    """A resolved config is shared with ``ProcessPoolExecutor`` workers by pickle."""
    with pytest.raises(AttributeError):  # FrozenInstanceError is a subclass of AttributeError
        config.sim.dt = 0.5  # type: ignore[misc]


def test_observation_size_is_derived_not_stored() -> None:
    """The single source of truth, which ``training`` reconciles NEAT's ``num_inputs`` to."""
    five_rays = Config()
    assert five_rays.observation_size == 6  # 5 rays + speed
    assert five_rays.action_size == 2

    three = Config(sensors=SensorConfig(angles_deg=(-45.0, 0.0, 45.0), include_speed=False))
    assert three.observation_size == 3


def test_num_samples_covers_the_full_ray() -> None:
    """Off-by-one here silently shortens every sensor."""
    sensors = SensorConfig(max_range_px=200.0, step_px=2.0)
    assert sensors.num_samples == 101
    assert (sensors.num_samples - 1) * sensors.step_px == sensors.max_range_px


# -- loading ---------------------------------------------------------------------------------


def test_a_file_is_deep_merged_over_the_defaults(tmp_path: Path) -> None:
    """Setting one key must not reset its neighbours to nothing."""
    file = tmp_path / "neatcar.toml"
    file.write_text("[car]\nmax_speed_px_s = 500.0\n", encoding="utf-8")

    loaded = Config.load(file)
    assert loaded.car.max_speed_px_s == 500.0
    assert loaded.car.accel_px_s2 == CarConfig().accel_px_s2
    assert loaded.sim == SimConfig()


def test_root_defaults_to_the_config_files_own_directory(tmp_path: Path) -> None:
    """So a config next to the assets it names works from any working directory."""
    file = tmp_path / "neatcar.toml"
    file.write_text('[track]\nborder_image = "border.png"\n', encoding="utf-8")

    loaded = Config.load(file)
    assert loaded.resolve(loaded.track.border_image) == (tmp_path / "border.png").resolve()


def test_an_explicit_root_wins_over_the_files_directory(tmp_path: Path) -> None:
    file = tmp_path / "neatcar.toml"
    file.write_text(f'[paths]\nroot = "{tmp_path.as_posix()}/elsewhere"\n', encoding="utf-8")
    assert Config.load(file).paths.root.endswith("elsewhere")


def test_a_missing_file_is_an_error_not_a_fallback(tmp_path: Path) -> None:
    """Silently using defaults for a ``-c`` that does not exist would be worse."""
    with pytest.raises(ConfigError, match="config file not found"):
        Config.load(tmp_path / "absent.toml")


def test_malformed_toml_names_the_file(tmp_path: Path) -> None:
    file = tmp_path / "bad.toml"
    file.write_text("[car\nmax_speed_px_s = 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"bad\.toml"):
        Config.load(file)


def test_a_section_that_is_not_a_table_is_rejected(tmp_path: Path) -> None:
    file = tmp_path / "bad.toml"
    file.write_text("car = 12\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="expected a table"):
        Config.load(file)


# -- unknown keys ----------------------------------------------------------------------------


def test_an_unknown_section_lists_the_valid_ones() -> None:
    with pytest.raises(ConfigError, match=r"unknown key\(s\) \['physics'\]") as exc:
        Config.from_dict({"physics": {}})
    assert "'car'" in str(exc.value)


def test_a_mis_spelled_key_is_an_error_not_a_no_op() -> None:
    """The whole point: a typo must not look like a setting that does not work."""
    with pytest.raises(ConfigError, match=r"car: unknown key\(s\) \['max_speed'\]"):
        Config.from_dict({"car": {"max_speed": 400.0}})


def test_the_error_path_names_the_nested_section() -> None:
    with pytest.raises(ConfigError, match="sensors: unknown"):
        Config.from_dict({"sensors": {"rays": 5}})


# -- coercion --------------------------------------------------------------------------------


def test_an_integer_is_accepted_where_a_float_is_wanted() -> None:
    """TOML has no way to write ``1.0`` that survives a human editing it to ``1``."""
    loaded = Config.from_dict({"car": {"max_speed_px_s": 400}})
    assert isinstance(loaded.car.max_speed_px_s, float)
    assert loaded.car.max_speed_px_s == 400.0


def test_a_float_is_not_accepted_where_an_integer_is_wanted() -> None:
    """``width = 1200.5`` is a mistake, and truncating it silently hides it."""
    with pytest.raises(ConfigError, match=r"track\.width: expected an integer"):
        Config.from_dict({"track": {"width": 1200.5}})


def test_a_bool_is_not_a_number() -> None:
    """``bool`` subclasses ``int``, so this needs an explicit check in both directions."""
    with pytest.raises(ConfigError, match=r"track\.width: expected an integer"):
        Config.from_dict({"track": {"width": True}})
    with pytest.raises(ConfigError, match=r"car\.max_speed_px_s: expected a number"):
        Config.from_dict({"car": {"max_speed_px_s": True}})


def test_a_number_is_not_a_bool() -> None:
    with pytest.raises(ConfigError, match=r"track\.cache_enabled: expected true/false"):
        Config.from_dict({"track": {"cache_enabled": 1}})


def test_a_number_is_not_a_string() -> None:
    with pytest.raises(ConfigError, match=r"track\.border_image: expected a string"):
        Config.from_dict({"track": {"border_image": 4}})


def test_a_tuple_field_takes_a_list_of_numbers() -> None:
    loaded = Config.from_dict({"sensors": {"angles_deg": [-30, 0, 30]}})
    assert loaded.sensors.angles_deg == (-30.0, 0.0, 30.0)
    assert loaded.observation_size == 4


def test_a_scalar_where_a_list_is_wanted_is_rejected() -> None:
    with pytest.raises(ConfigError, match=r"sensors\.angles_deg: expected a list"):
        Config.from_dict({"sensors": {"angles_deg": 90.0}})


# -- validation ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("section", "kwargs", "message"),
    [
        (SensorConfig, {"angles_deg": ()}, "at least one angle"),
        (SensorConfig, {"max_range_px": 0.0}, "sensors.max_range_px"),
        (SensorConfig, {"step_px": 500.0}, "step_px <= max_range_px"),
        (CarConfig, {"length_px": 0.0}, "car.length_px"),
        (CarConfig, {"max_speed_px_s": -1.0}, "car.max_speed_px_s"),
        (CarConfig, {"min_speed_px_s": 400.0}, "< max_speed_px_s"),
        (CarConfig, {"drag_per_s": -0.1}, "car.drag_per_s"),
        (CarConfig, {"steer_speed_exponent": -1.0}, "car.steer_speed_exponent"),
        (CarConfig, {"collision_edge_samples": -1}, "car.collision_edge_samples"),
        (FitnessConfig, {"progress_weight": 0.0}, "fitness.progress_weight"),
        (FitnessConfig, {"crash_penalty": -1.0}, "fitness.crash_penalty"),
        (FitnessConfig, {"stagnation_window_s": 0.0}, "fitness.stagnation_window_s"),
        (TrackConfig, {"width": 0}, "track.width"),
        (TrackConfig, {"wall_threshold": 256}, "0..255"),
        (TrackConfig, {"centreline_spacing_px": 0.0}, "track.centreline_spacing_px"),
        (TrackConfig, {"centreline_bands": 8}, ">= 16"),
        (SimConfig, {"dt": 0.0}, "sim.dt"),
        (SimConfig, {"max_steps": 0}, "sim.max_steps"),
        (SimConfig, {"target_laps": 0.0}, "sim.target_laps"),
        (SimConfig, {"start_jitter_px": -1.0}, "sim.start_jitter_px"),
        (TrainConfig, {"generations": 0}, "train.generations"),
        (TrainConfig, {"workers": -1}, "train.workers"),
        (RenderConfig, {"fps": 0}, "render.fps"),
        (RenderConfig, {"max_cars_drawn": 0}, "render.max_cars_drawn"),
    ],
)
def test_out_of_range_values_are_rejected(
    section: type, kwargs: dict[str, object], message: str
) -> None:
    """Validation lives in ``__post_init__``, so it fires however the object is built."""
    with pytest.raises(ConfigError, match=message):
        section(**kwargs)


def test_the_error_message_shows_the_offending_value() -> None:
    with pytest.raises(ConfigError, match=r"sim.dt=-1.0 is invalid: expected > 0"):
        SimConfig(dt=-1.0)


def test_validation_also_fires_through_from_dict() -> None:
    with pytest.raises(ConfigError, match=r"sim\.max_steps"):
        Config.from_dict({"sim": {"max_steps": -5}})


# -- serialisation ---------------------------------------------------------------------------


def test_to_toml_round_trips_through_load(tmp_path: Path) -> None:
    """The run snapshot has to be loadable, or it is decoration rather than a record."""
    original = Config(
        car=CarConfig(max_speed_px_s=333.5),
        sensors=SensorConfig(angles_deg=(-60.0, 0.0, 60.0), include_speed=False),
        track=TrackConfig(cache_enabled=False),
        paths=PathConfig(root=str(tmp_path)),
    )
    file = tmp_path / "snapshot.toml"
    file.write_text(original.to_toml(), encoding="utf-8")

    assert Config.load(file) == original


def test_to_toml_round_trips_the_defaults(tmp_path: Path) -> None:
    file = tmp_path / "defaults.toml"
    file.write_text(Config.default().to_toml(), encoding="utf-8")
    # `load` stamps paths.root from the file's directory, so compare on everything else.
    loaded = Config.load(file)
    assert loaded.with_root(".") == Config.default()


def test_to_toml_emits_every_section_and_field() -> None:
    """A field added without a serialiser would otherwise vanish from the snapshot."""
    parsed = tomllib.loads(Config.default().to_toml())

    assert set(parsed) == {f.name for f in fields(Config)}
    for name, section in parsed.items():
        expected = {f.name for f in fields(getattr(Config.default(), name))}
        assert set(section) == expected, name


def test_to_toml_writes_bools_as_toml_bools() -> None:
    """``True`` is not valid TOML, and ``bool`` before ``int`` is the only thing stopping it."""
    text = Config.default().to_toml()
    assert "cache_enabled = true" in text
    assert "True" not in text


def test_to_toml_escapes_windows_paths(tmp_path: Path) -> None:
    r"""A bare ``C:\Users`` in a TOML string is a ``\U`` escape and fails to parse."""
    config = Config(paths=PathConfig(root=r"C:\Users\test\ai-car"))
    parsed = tomllib.loads(config.to_toml())
    assert parsed["paths"]["root"] == r"C:\Users\test\ai-car"


def test_to_dict_survives_a_json_round_trip() -> None:
    """The run directory snapshots the config as JSON, so this is its contract.

    ``asdict`` leaves tuples as tuples; ``json`` writes them as arrays and reads them back
    as lists, which :meth:`Config.from_dict` coerces back to tuples. The round trip has to
    close, or a resumed run is configured differently from the one it resumes.
    """
    data = Config.default().to_dict()
    assert isinstance(data, dict)
    assert Config.from_dict(json.loads(json.dumps(data))) == Config.default()


# -- paths -----------------------------------------------------------------------------------


def test_relative_paths_resolve_against_root(tmp_path: Path) -> None:
    config = Config(paths=PathConfig(root=str(tmp_path)))
    assert config.resolve("assets/car.png") == (tmp_path / "assets/car.png").resolve()


def test_absolute_paths_are_left_alone(tmp_path: Path) -> None:
    absolute = (tmp_path / "elsewhere" / "car.png").resolve()
    config = Config(paths=PathConfig(root="/somewhere/else"))
    assert config.resolve(str(absolute)) == absolute


def test_with_root_rebases_without_touching_anything_else(config: Config) -> None:
    moved = config.with_root("/new/root")
    assert moved.paths.root == "/new/root"
    assert moved.track == config.track
    assert moved.car == config.car


def test_every_section_is_reachable_from_the_root_config() -> None:
    """Guards against a section that exists but was never wired into ``Config``."""
    types = {type(getattr(Config.default(), f.name)) for f in fields(Config)}
    assert types == set(SECTIONS)
