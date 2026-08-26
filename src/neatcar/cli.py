"""Command-line entry point: ``neatcar <command>``.

This is the only place that configures logging and the only place allowed to write to
stdout, and it is where the pieces are wired together. Nothing here contains simulation
logic, so a broken flag cannot change how a car drives.

Commands:

``train``      evolve a population, windowed or headless
``replay``     watch a saved genome drive
``benchmark``  simulation throughput, no evolution
``info``       resolved configuration and track statistics
``track``      dump a debug PNG of the derived geometry
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from neatcar.config import Config, ConfigError
from neatcar.logging_setup import configure_logging

__all__ = ["build_parser", "main"]

logger = logging.getLogger(__name__)


# -- parser --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser.

    Separate from :func:`main` so tests can assert on parsing without running anything.
    """
    parser = argparse.ArgumentParser(
        prog="neatcar",
        description="NEAT self-driving car simulation.",
    )
    parser.add_argument("-c", "--config", type=Path, default=None, help="path to a TOML config")
    parser.add_argument(
        "-v", "--verbose", action="count", default=0, help="repeat for debug logging"
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="warnings and errors only")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="evolve a population")
    train.add_argument("-g", "--generations", type=int, default=None)
    train.add_argument(
        "-j",
        "--workers",
        type=int,
        default=None,
        help="worker processes; 1 is in-process, 0 picks a default (headless only)",
    )
    train.add_argument("--headless", action="store_true", help="no window (required for -j > 1)")
    train.add_argument("--seed", type=int, default=None, help="seed NEAT for a reproducible run")
    train.add_argument("--run-name", default=None, help="subdirectory under runs/")
    train.add_argument("--no-plots", action="store_true")

    replay = subparsers.add_parser("replay", help="watch a saved genome")
    replay.add_argument("genome", nargs="?", default=None, help="path to a .pkl genome")
    replay.add_argument("--headless", action="store_true", help="score it without a window")
    replay.add_argument(
        "-n", "--loops", type=int, default=0, help="episodes to run; 0 loops until closed"
    )

    benchmark = subparsers.add_parser("benchmark", help="simulation throughput")
    benchmark.add_argument("-n", "--cars", type=int, default=100)
    benchmark.add_argument("-s", "--steps", type=int, default=1000)

    subparsers.add_parser("info", help="resolved config and track statistics")

    track = subparsers.add_parser("track", help="dump a debug image of derived geometry")
    track.add_argument("-o", "--out", type=Path, default=Path("track_debug.png"))
    track.add_argument("--stats", action="store_true", help="also print curvature statistics")

    return parser


# -- commands ------------------------------------------------------------------------


def _cmd_train(args: argparse.Namespace, config: Config) -> int:
    workers = args.workers
    if not args.headless:
        if workers is not None and workers > 1:
            logger.error("-j %d needs --headless; rendering is single-process", workers)
            return 2
        workers = 1

    # Imported after the argument check so a bad flag combination is reported without
    # paying for NEAT's import, and without needing it installed.
    from neatcar.training import train

    if args.headless:
        result = train(
            config,
            generations=args.generations,
            workers=workers,
            seed=args.seed,
            run_name=args.run_name,
            write_plots=False if args.no_plots else None,
        )
    else:
        result = _train_windowed(args, config)

    print(f"best fitness {result.best_fitness:.1f} over {result.best_laps:.3f} laps")
    print(f"artifacts: {result.run_dir}")
    return 130 if result.interrupted else 0


def _train_windowed(args: argparse.Namespace, config: Config) -> Any:
    """Train with a live window showing the current generation.

    The renderer attaches through ``train(on_step=...)``, which is exactly the seam
    :mod:`neatcar.evaluators` exists to provide: training draws the fleet without ever
    importing pygame, and the window cannot influence the physics because ``on_step``
    runs after the step and only reads.
    """
    from neatcar.render import Renderer
    from neatcar.track import Track
    from neatcar.training import train

    # Rendering is the one case that wants the artwork; training alone does not.
    track = Track.from_config(config, load_surface=True)
    state = {"generation": 0, "stop": False}

    with Renderer(config) as renderer:
        renderer.open(track)

        def on_step(simulation: Any) -> bool:
            command = renderer.pump()
            if command.quit:
                state["stop"] = True
                return False
            if command.restart:
                return False
            status = {"gen": state["generation"]}
            # Keep drawing while paused: a window that stops presenting is reported as
            # unresponsive by the window manager.
            while renderer.paused and not state["stop"]:
                if renderer.pump().quit:
                    state["stop"] = True
                    return False
                renderer.draw(simulation, status)
            renderer.draw(simulation, status)
            return True

        def on_generation(_record: Any) -> None:
            state["generation"] += 1
            if state["stop"]:
                # Cooperatively unwinding neat-python's run loop; train() catches this
                # and still flushes the artifacts.
                raise KeyboardInterrupt

        return train(
            config,
            generations=args.generations,
            workers=1,
            seed=args.seed,
            run_name=args.run_name,
            write_plots=False if args.no_plots else None,
            on_generation=on_generation,
            on_step=on_step,
            track=track,
        )


def _cmd_replay(args: argparse.Namespace, config: Config) -> int:
    from neatcar.replay import ReplayError, replay

    try:
        result = replay(
            config,
            genome_path=args.genome,
            render=not args.headless,
            loops=args.loops,
        )
    except ReplayError as error:
        logger.error("%s", error)
        return 1
    print(f"fitness {result.best_fitness:.1f} over {result.best_progress:.3f} laps")
    return 0


def _cmd_benchmark(args: argparse.Namespace, config: Config) -> int:
    from neatcar.simulation import Simulation
    from neatcar.track import Track

    started = time.perf_counter()
    track = Track.from_config(config)
    derive_s = time.perf_counter() - started

    simulation = Simulation.create(config, track)
    simulation.reset(args.cars)
    active = simulation.active_indices
    rng = np.random.default_rng(0)
    actions = rng.uniform(-1.0, 1.0, size=(args.cars, 2))

    # Measure the simulation, not a policy: fixed actions and no network evaluation, and
    # collisions are deliberately not checked so the live car count stays at args.cars for
    # the whole run. Episode length would otherwise depend on how long one lucky car
    # survives, which makes the number unrepeatable.
    started = time.perf_counter()
    for _ in range(args.steps):
        simulation.observations(active)
        simulation.state.advance(  # type: ignore[union-attr]
            actions[:, 0], actions[:, 1], config.car, config.sim.dt, active=active
        )
    elapsed = time.perf_counter() - started

    car_steps = args.cars * args.steps
    print(f"track derivation   {derive_s * 1000:9.1f} ms")
    print(f"cars               {args.cars:9d}")
    print(f"steps              {args.steps:9d}")
    print(f"wall time          {elapsed:9.3f} s")
    print(f"per step           {elapsed / args.steps * 1000:9.3f} ms")
    print(f"car-steps/sec      {car_steps / elapsed:9,.0f}")
    print(f"sim seconds/sec    {args.steps * config.sim.dt / elapsed:9.1f}x realtime")
    return 0


def _cmd_info(_args: argparse.Namespace, config: Config) -> int:
    from neatcar.track import Track

    print("[resolved configuration]")
    print(config.to_toml().strip())
    print()
    print("[derived]")
    print(f"observation_size    = {config.observation_size}")
    print(f"action_size         = {config.action_size}")
    for name in ("surface_image", "border_image"):
        path = config.resolve(getattr(config.track, name))
        print(f"{name:19s} = {path} ({'found' if path.is_file() else 'MISSING'})")

    try:
        track = Track.from_config(config)
    except Exception as error:
        logger.error("could not derive the track: %s", error)
        return 1

    road = int((~track.wall).sum())
    print()
    print("[track]")
    print(f"size                = {track.width} x {track.height}")
    print(f"road pixels         = {road:,} ({road / track.wall.size:.1%})")
    print(f"lap length          = {track.lap_length_px:.1f} px")
    print(f"centreline nodes    = {track.num_nodes}")
    print(f"start               = ({track.start.x:.1f}, {track.start.y:.1f})")
    print(f"start heading       = {math.degrees(track.start.heading):.1f} deg")
    print(f"start node          = {track.start.node}")
    return 0


def _cmd_track(args: argparse.Namespace, config: Config) -> int:
    from PIL import Image

    from neatcar.track import Track

    track = Track.from_config(config)
    height, width = track.wall.shape
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[track.wall] = (24, 84, 48)
    rgb[~track.wall] = (36, 38, 42)

    # Shade the road by clearance so the derived distance field is visible at a glance.
    road = ~track.wall
    clearance = track.clearance[road]
    if clearance.size:
        shade = np.clip(clearance / max(clearance.max(), 1.0), 0.0, 1.0)
        rgb[road] = np.stack(
            [(40 + shade * 60), (42 + shade * 62), (48 + shade * 78)], axis=-1
        ).astype(np.uint8)

    ys = np.clip(np.rint(track.centreline[:, 1]).astype(int), 0, height - 1)
    xs = np.clip(np.rint(track.centreline[:, 0]).astype(int), 0, width - 1)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            rgb[np.clip(ys + dy, 0, height - 1), np.clip(xs + dx, 0, width - 1)] = (70, 150, 220)

    # Start pose: a marker plus a stub showing the heading the cars will spawn with.
    sx, sy = int(track.start.x), int(track.start.y)
    for step in range(30):
        px = int(sx + math.cos(track.start.heading) * step)
        py = int(sy - math.sin(track.start.heading) * step)
        if 0 <= px < width and 0 <= py < height:
            rgb[py, px] = (255, 200, 60)
    rgb[max(sy - 4, 0) : sy + 5, max(sx - 4, 0) : sx + 5] = (255, 80, 80)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(out)
    print(f"wrote {out}")

    if args.stats:
        _cmd_track_stats(track)
    return 0


def _cmd_track_stats(track: Any) -> None:
    """Report the tightest corner against the car's achievable turn radius.

    This is the check that catches an unlappable track before it looks like a broken
    fitness function -- the failure mode reads identically from the fitness curve alone.
    """
    points = track.centreline
    # Three points five nodes apart: the circumscribed-circle radius through them is the
    # local curvature radius. One node apart is dominated by resampling noise.
    span = 5
    before = np.roll(points, span, axis=0)
    after = np.roll(points, -span, axis=0)
    a = np.linalg.norm(points - before, axis=1)
    b = np.linalg.norm(after - points, axis=1)
    c = np.linalg.norm(after - before, axis=1)
    cross = np.abs(
        (points[:, 0] - before[:, 0]) * (after[:, 1] - before[:, 1])
        - (points[:, 1] - before[:, 1]) * (after[:, 0] - before[:, 0])
    )
    radius = np.where(cross > 1e-9, a * b * c / (2.0 * cross + 1e-12), np.inf)
    finite = radius[np.isfinite(radius)]
    clearance = track.clearance_at(points[:, 0], points[:, 1])
    print()
    print("[centreline curvature]")
    print(f"tightest corner     = {radius.min():.1f} px radius")
    print(f"5th percentile      = {np.percentile(finite, 5):.1f} px")
    print(f"median              = {np.median(finite):.1f} px")
    print(f"min clearance       = {clearance.min():.1f} px")
    print(f"median clearance    = {np.median(clearance):.1f} px")


# -- entry point ---------------------------------------------------------------------

_COMMANDS = {
    "train": _cmd_train,
    "replay": _cmd_replay,
    "benchmark": _cmd_benchmark,
    "info": _cmd_info,
    "track": _cmd_track,
}


def main(argv: list[str] | None = None) -> int:
    """Parse *argv* and dispatch. Returns a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.verbose, quiet=args.quiet)

    try:
        config = Config.load(args.config)
    except (ConfigError, OSError) as error:
        logger.error("could not load configuration: %s", error)
        return 2

    handler = _COMMANDS[args.command]
    try:
        return handler(args, config)
    except KeyboardInterrupt:
        logger.warning("interrupted")
        return 130
    except FileNotFoundError as error:
        logger.error("%s", error)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
