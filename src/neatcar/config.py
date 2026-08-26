"""Typed configuration for the simulation, training and rendering layers.

Everything is a frozen dataclass so a resolved :class:`Config` can be shared with
``ProcessPoolExecutor`` workers without anyone mutating it underneath us.

Physics values are expressed in **per-second** units (px/s, px/s^2, deg/s) and are
multiplied by ``dt`` at the point of use. The prototype used per-frame constants,
which meant behaviour silently changed with frame rate.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, TypeVar

__all__ = [
    "CarConfig",
    "Config",
    "ConfigError",
    "FitnessConfig",
    "PathConfig",
    "RenderConfig",
    "SensorConfig",
    "SimConfig",
    "TrackConfig",
    "TrainConfig",
]


class ConfigError(ValueError):
    """Raised when a configuration value is missing, unknown or out of range."""


def _require(cond: bool, key: str, value: object, expected: str) -> None:
    if not cond:
        raise ConfigError(f"{key}={value!r} is invalid: expected {expected}")


def _toml_value(value: object) -> str:
    """Render one scalar or numeric sequence as TOML. Supports only our own schema."""
    # bool before int: bool is a subclass of int, and `True` is not valid TOML for 1.
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, (str, Path)):
        return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    raise ConfigError(f"cannot serialise {type(value).__name__} to TOML: {value!r}")


@dataclass(frozen=True, slots=True)
class SensorConfig:
    """Ray-cast distance sensors, the network's only view of the world."""

    #: Ray directions in degrees relative to the car's heading. Positive is to the
    #: car's left (headings are counter-clockwise math angles).
    angles_deg: tuple[float, ...] = (-90.0, -45.0, 0.0, 45.0, 90.0)
    #: Maximum ray length in pixels. Readings are normalised by this.
    max_range_px: float = 200.0
    #: Sampling interval along each ray. Smaller is more accurate and slower.
    step_px: float = 2.0
    #: Append the car's speed (normalised by ``CarConfig.max_speed_px_s``) to the
    #: observation. Without it the network steers blind to how fast it is going.
    include_speed: bool = True

    def __post_init__(self) -> None:
        _require(
            len(self.angles_deg) > 0, "sensors.angles_deg", self.angles_deg, "at least one angle"
        )
        _require(self.max_range_px > 0, "sensors.max_range_px", self.max_range_px, "> 0")
        _require(
            0 < self.step_px <= self.max_range_px,
            "sensors.step_px",
            self.step_px,
            "0 < step_px <= max_range_px",
        )

    @property
    def num_samples(self) -> int:
        """Number of samples taken along each ray."""
        return int(self.max_range_px / self.step_px) + 1

    @property
    def observation_size(self) -> int:
        """Length of the vector handed to the policy each step."""
        return len(self.angles_deg) + (1 if self.include_speed else 0)


@dataclass(frozen=True, slots=True)
class CarConfig:
    """Kinematic bicycle-ish car model. All rates are per second."""

    length_px: float = 24.0
    width_px: float = 12.0
    max_speed_px_s: float = 300.0
    min_speed_px_s: float = 0.0
    #: Forward acceleration at full throttle.
    accel_px_s2: float = 600.0
    #: Deceleration at full reverse throttle (braking).
    brake_px_s2: float = 840.0
    #: Passive drag applied every step, as a fraction of current speed per second.
    #:
    #: Drag and acceleration together fix the steady-state speed for a given throttle:
    #: ``v_eq = throttle * accel_px_s2 / drag_per_s``. Keep that product close to
    #: :attr:`max_speed_px_s` so throttle spans the speed range roughly linearly. The
    #: prototype's ratio was 480/0.35 = 1371 against a 420 px/s cap, so *any* throttle
    #: above 0.31 settled at top speed and 70% of the control range did nothing.
    drag_per_s: float = 2.0
    #: Yaw rate at full steering lock and full speed.
    max_yaw_rate_deg_s: float = 240.0
    #: Steering authority scales with ``(speed / max_speed) ** steer_speed_exponent``.
    #: A stationary car cannot turn, which is what stops cars pirouetting on the spot.
    #:
    #: With the default exponent of 0.5 the achievable turn radius works out to
    #: ``sqrt(speed * max_speed) / yaw_rate_rad_s``, so it *shrinks* as the car slows.
    #: Cornering therefore requires braking, which is what gives the speed observation
    #: something to do. Check it against the track: ``neatcar track --stats`` reports the
    #: centreline's tightest radius, and if the car cannot match it at any speed the
    #: track is unlappable and training will plateau for reasons that look like a bug in
    #: the fitness function.
    steer_speed_exponent: float = 0.5
    #: Extra collision probe points along each edge of the car's footprint, on top of
    #: the four corners and the centre.
    collision_edge_samples: int = 2

    def __post_init__(self) -> None:
        _require(self.length_px > 0, "car.length_px", self.length_px, "> 0")
        _require(self.width_px > 0, "car.width_px", self.width_px, "> 0")
        _require(self.max_speed_px_s > 0, "car.max_speed_px_s", self.max_speed_px_s, "> 0")
        _require(
            self.min_speed_px_s < self.max_speed_px_s,
            "car.min_speed_px_s",
            self.min_speed_px_s,
            "< max_speed_px_s",
        )
        _require(self.accel_px_s2 > 0, "car.accel_px_s2", self.accel_px_s2, "> 0")
        _require(self.brake_px_s2 > 0, "car.brake_px_s2", self.brake_px_s2, "> 0")
        _require(self.drag_per_s >= 0, "car.drag_per_s", self.drag_per_s, ">= 0")
        _require(
            self.max_yaw_rate_deg_s > 0, "car.max_yaw_rate_deg_s", self.max_yaw_rate_deg_s, "> 0"
        )
        _require(
            self.steer_speed_exponent >= 0,
            "car.steer_speed_exponent",
            self.steer_speed_exponent,
            ">= 0",
        )
        _require(
            self.collision_edge_samples >= 0,
            "car.collision_edge_samples",
            self.collision_edge_samples,
            ">= 0",
        )


@dataclass(frozen=True, slots=True)
class FitnessConfig:
    """Reward shaping.

    The contract, enforced by ``tests/test_fitness.py``: driving backwards,
    oscillating and spinning in place must all score approximately zero. Only the
    *forward* high-water mark of centreline progress earns the primary reward, so
    there is nothing to gain from retreading ground.
    """

    #: Reward for one full lap of forward progress.
    progress_weight: float = 1000.0
    #: One-off bonus each time the start gate is crossed in the correct direction.
    lap_bonus: float = 500.0
    #: Small reward for average speed, scaled by progress so that a fast car which
    #: goes nowhere still scores nothing. Breaks ties between equal-progress cars.
    #:
    #: This is the *only* term left to optimise once a policy reliably completes
    #: :attr:`SimConfig.target_laps`, since progress is capped by the finish condition.
    #: Set it to zero and training visibly plateaus the generation a car first finishes;
    #: it needs to be big enough to be worth chasing but small enough that a fast
    #: half-lap never beats a slow full lap.
    speed_weight: float = 250.0
    #: Deducted once if the car ends its episode against a wall.
    crash_penalty: float = 25.0
    #: A car must gain this much fractional lap progress within
    #: ``stagnation_window_s`` or it is retired to free up compute.
    stagnation_window_s: float = 2.0
    min_progress_per_window: float = 0.005

    def __post_init__(self) -> None:
        _require(self.progress_weight > 0, "fitness.progress_weight", self.progress_weight, "> 0")
        _require(self.lap_bonus >= 0, "fitness.lap_bonus", self.lap_bonus, ">= 0")
        _require(self.speed_weight >= 0, "fitness.speed_weight", self.speed_weight, ">= 0")
        _require(self.crash_penalty >= 0, "fitness.crash_penalty", self.crash_penalty, ">= 0")
        _require(
            self.stagnation_window_s > 0,
            "fitness.stagnation_window_s",
            self.stagnation_window_s,
            "> 0",
        )
        _require(
            self.min_progress_per_window >= 0,
            "fitness.min_progress_per_window",
            self.min_progress_per_window,
            ">= 0",
        )


@dataclass(frozen=True, slots=True)
class TrackConfig:
    """Track assets and the parameters of the derived-geometry pipeline."""

    #: Visual background image, also the source of start/finish line detection.
    surface_image: str = "assets/track1.png"
    #: Collision mask. Bright pixels are wall, dark pixels are road.
    border_image: str = "assets/track1_border.png"
    #: Simulation resolution. The mask is thresholded first, then nearest-neighbour
    #: resampled, so no grey half-wall pixels are ever created.
    width: int = 1200
    height: int = 800
    #: Luminance above which a border pixel counts as wall.
    wall_threshold: int = 128
    #: Spacing of the resampled centreline polyline.
    centreline_spacing_px: float = 6.0
    #: Number of geodesic bands used to seed centreline nodes before resampling.
    #: More bands give a finer initial trace at the cost of derivation time.
    centreline_bands: int = 600
    #: Laplacian smoothing passes applied before and after resampling.
    smoothing_passes: int = 8
    resmoothing_passes: int = 4
    #: Cache the derived geometry next to the border image. Keyed by a hash of the
    #: mask bytes plus these parameters, so it invalidates itself correctly.
    cache_enabled: bool = True
    cache_dir: str = ".neatcar_cache"

    def __post_init__(self) -> None:
        _require(self.width > 0, "track.width", self.width, "> 0")
        _require(self.height > 0, "track.height", self.height, "> 0")
        _require(
            0 <= self.wall_threshold <= 255,
            "track.wall_threshold",
            self.wall_threshold,
            "0..255",
        )
        _require(
            self.centreline_spacing_px > 0,
            "track.centreline_spacing_px",
            self.centreline_spacing_px,
            "> 0",
        )
        _require(
            self.centreline_bands >= 16, "track.centreline_bands", self.centreline_bands, ">= 16"
        )
        _require(
            self.smoothing_passes >= 0, "track.smoothing_passes", self.smoothing_passes, ">= 0"
        )
        _require(
            self.resmoothing_passes >= 0,
            "track.resmoothing_passes",
            self.resmoothing_passes,
            ">= 0",
        )


@dataclass(frozen=True, slots=True)
class SimConfig:
    """Episode limits and integration step."""

    #: Fixed integration step. Physics is deterministic and frame-rate independent.
    dt: float = 1.0 / 60.0
    #: Hard cap on episode length, in steps, for the whole generation. 4000 steps is 67
    #: simulated seconds, comfortably more than a competent policy needs for
    #: :attr:`target_laps` on the bundled track (a near-optimal reference line does three
    #: laps in about 2600). Raise it if you lengthen the track or slow the car down.
    max_steps: int = 4000
    #: Hard cap per car. Retires a survivor that is going nowhere slowly.
    max_steps_per_car: int = 4000
    #: Stop the episode once a car has completed this many laps.
    target_laps: float = 3.0
    #: Population is spawned with headings jittered by up to this many degrees, which
    #: stops generation 1 from being a single degenerate trajectory.
    start_jitter_deg: float = 0.0
    start_jitter_px: float = 0.0
    seed: int = 0

    def __post_init__(self) -> None:
        _require(self.dt > 0, "sim.dt", self.dt, "> 0")
        _require(self.max_steps > 0, "sim.max_steps", self.max_steps, "> 0")
        _require(self.max_steps_per_car > 0, "sim.max_steps_per_car", self.max_steps_per_car, "> 0")
        _require(self.target_laps > 0, "sim.target_laps", self.target_laps, "> 0")
        _require(self.start_jitter_deg >= 0, "sim.start_jitter_deg", self.start_jitter_deg, ">= 0")
        _require(self.start_jitter_px >= 0, "sim.start_jitter_px", self.start_jitter_px, ">= 0")


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """NEAT driver settings. Consumed only by :mod:`neatcar.training`."""

    neat_config: str = "neat_config.txt"
    generations: int = 100
    #: Worker processes for headless evaluation. ``1`` is in-process; ``0`` means "pick a
    #: sensible number", which is deliberately *not* every core -- see
    #: ``neatcar.training._AUTO_WORKER_CAP`` for the measured scaling curve.
    workers: int = 0
    #: Write a NEAT checkpoint every N generations. ``0`` disables checkpointing.
    checkpoint_interval: int = 10
    #: Root directory for run artifacts.
    runs_dir: str = "runs"
    #: Also mirror the best genome to this path for the convenience of ``replay``.
    best_genome_path: str = "saves/best_genome.pkl"
    #: Write fitness/species plots at the end of the run (needs matplotlib).
    write_plots: bool = True

    def __post_init__(self) -> None:
        _require(self.generations > 0, "train.generations", self.generations, "> 0")
        _require(self.workers >= 0, "train.workers", self.workers, ">= 0")
        _require(
            self.checkpoint_interval >= 0,
            "train.checkpoint_interval",
            self.checkpoint_interval,
            ">= 0",
        )


@dataclass(frozen=True, slots=True)
class RenderConfig:
    """Viewer settings. Consumed only by :mod:`neatcar.render`."""

    car_image: str = "assets/car.png"
    #: The sprite art points up; headings treat 0 as +x. Rotating the source by this
    #: many degrees once at load time reconciles the two.
    sprite_forward_offset_deg: float = -90.0
    fps: int = 60
    show_sensors: bool = False
    show_centreline: bool = False
    hud_font_size: int = 20
    #: Cap on how many cars are drawn per frame. Drawing 100 sprites is fine; this
    #: exists so very large populations stay watchable.
    max_cars_drawn: int = 200

    def __post_init__(self) -> None:
        _require(self.fps > 0, "render.fps", self.fps, "> 0")
        _require(self.hud_font_size > 0, "render.hud_font_size", self.hud_font_size, "> 0")
        _require(self.max_cars_drawn > 0, "render.max_cars_drawn", self.max_cars_drawn, "> 0")


@dataclass(frozen=True, slots=True)
class PathConfig:
    """Filesystem anchor.

    ``root`` is prepended to every relative path in the other sections, so a config
    is portable between the repository checkout and an installed package.
    """

    root: str = "."

    def resolve(self, relative: str) -> Path:
        """Resolve *relative* against :attr:`root`, leaving absolute paths alone."""
        candidate = Path(relative)
        if candidate.is_absolute():
            return candidate
        return (Path(self.root) / candidate).resolve()


@dataclass(frozen=True, slots=True)
class Config:
    """Root configuration object."""

    paths: PathConfig = field(default_factory=PathConfig)
    track: TrackConfig = field(default_factory=TrackConfig)
    car: CarConfig = field(default_factory=CarConfig)
    sensors: SensorConfig = field(default_factory=SensorConfig)
    fitness: FitnessConfig = field(default_factory=FitnessConfig)
    sim: SimConfig = field(default_factory=SimConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    render: RenderConfig = field(default_factory=RenderConfig)

    # -- construction -----------------------------------------------------------

    @classmethod
    def default(cls) -> Config:
        """The built-in defaults, with no file involved."""
        return cls()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Config:
        """Build a config from a nested mapping, validating unknown keys."""
        return _build(cls, data, path="")

    @classmethod
    def load(cls, path: str | Path | None) -> Config:
        """Load a TOML config, deep-merged over the defaults.

        ``None`` returns the defaults. Relative paths inside the file are
        interpreted against ``paths.root``, which itself defaults to the directory
        containing the config file.
        """
        if path is None:
            return cls.default()
        file = Path(path)
        if not file.is_file():
            raise ConfigError(f"config file not found: {file}")
        try:
            data = dict(tomllib.loads(file.read_text(encoding="utf-8")))
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"{file}: {exc}") from exc
        data.setdefault("paths", {}).setdefault("root", str(file.parent))
        return cls.from_dict(data)

    def with_root(self, root: str | Path) -> Config:
        """Return a copy anchored at a different filesystem root."""
        return replace(self, paths=replace(self.paths, root=str(root)))

    # -- accessors --------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Plain nested dict, suitable for JSON/TOML serialisation."""
        return asdict(self)

    def to_toml(self) -> str:
        """Serialise to TOML, for the per-run config snapshot.

        Hand-rolled because ``tomllib`` is read-only and a write-capable TOML library
        would be a dependency bought for one function. The schema here is fully known --
        two levels of tables holding scalars and numeric tuples -- so the general case
        never arises. :meth:`load` round-trips the output.
        """
        lines = ["# Generated by neatcar. Values shown are the ones this run used."]
        for section, values in self.to_dict().items():
            lines.append("")
            lines.append(f"[{section}]")
            for key, value in values.items():
                lines.append(f"{key} = {_toml_value(value)}")
        return "\n".join(lines) + "\n"

    def resolve(self, relative: str) -> Path:
        """Shorthand for ``config.paths.resolve(relative)``."""
        return self.paths.resolve(relative)

    @property
    def observation_size(self) -> int:
        """Length of the observation vector. The single source of truth.

        :mod:`neatcar.training` reconciles the NEAT config's ``num_inputs`` against
        this rather than trusting the two to be edited in lockstep.
        """
        return self.sensors.observation_size

    @property
    def action_size(self) -> int:
        """Steering and throttle."""
        return 2


# -- nested construction --------------------------------------------------------

_T = TypeVar("_T")

#: Field name -> nested dataclass. ``from __future__ import annotations`` turns every
#: field annotation into a string, so introspecting ``field.type`` would mean parsing
#: source text. This table is the honest version of that lookup.
_NESTED: dict[str, type] = {
    "paths": PathConfig,
    "track": TrackConfig,
    "car": CarConfig,
    "sensors": SensorConfig,
    "fitness": FitnessConfig,
    "sim": SimConfig,
    "train": TrainConfig,
    "render": RenderConfig,
}


def _build(cls: type[_T], data: Mapping[str, Any], path: str) -> _T:
    """Recursively instantiate a nested dataclass tree from a mapping.

    Unknown keys are an error rather than a silent no-op: a typo in a config file
    should not leave you wondering why your change had no effect.
    """
    if not isinstance(data, Mapping):
        raise ConfigError(f"{path or 'config'}: expected a table, got {type(data).__name__}")

    known = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    unknown = set(data) - known
    if unknown:
        where = path or "config"
        raise ConfigError(
            f"{where}: unknown key(s) {sorted(unknown)}; valid keys are {sorted(known)}"
        )

    defaults = {f.name: f.default for f in fields(cls)}  # type: ignore[arg-type]
    kwargs: dict[str, Any] = {}
    for name, value in data.items():
        child = f"{path}.{name}" if path else name
        nested = _NESTED.get(name)
        if nested is not None and cls is Config:
            kwargs[name] = _build(nested, value, child)
        else:
            kwargs[name] = _coerce(defaults[name], value, child)
    return cls(**kwargs)


def _coerce(default: Any, value: Any, path: str) -> Any:
    """Coerce a TOML scalar to the type of the field's default value.

    Defaults are always concrete literals here, so their runtime type is a more
    reliable guide than the stringified annotation.
    """
    if isinstance(default, tuple):
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{path}: expected a list, got {type(value).__name__}")
        return tuple(float(v) for v in value)
    # bool is a subclass of int, so it has to be tested first in both directions.
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise ConfigError(f"{path}: expected true/false, got {type(value).__name__}")
        return value
    if isinstance(default, int):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{path}: expected an integer, got {type(value).__name__}")
        return int(value)
    if isinstance(default, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{path}: expected a number, got {type(value).__name__}")
        return float(value)
    if isinstance(default, str):
        if not isinstance(value, str):
            raise ConfigError(f"{path}: expected a string, got {type(value).__name__}")
        return value
    return value
