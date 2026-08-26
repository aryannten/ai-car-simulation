# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this project is

A 2D top-down self-driving car simulation. A population of cars learns to drive a
race track using NEAT (NeuroEvolution of Augmenting Topologies) from
`neat-python`. Each car reads distance sensors and outputs steering + throttle.
Over generations the population evolves from crashing instantly into completing
laps.

## Current state: rebuild complete

The repo has been fully restructured from the flat prototype into a production
`src/neatcar/` package. All 16 modules are implemented, 455 tests pass at 93%
coverage, ruff and mypy are clean.

The old flat modules (`car.py`, `track.py`, `main.py`, `replay.py`) are now thin
compatibility shims that delegate to the package. They still work (`python main.py`,
`python replay.py`) and must not be deleted — they exist for backward compatibility.

## Architecture rule (most important thing in this file)

**The simulation core must depend only on NumPy and Pillow.**

```
neatcar.config       pure stdlib + numpy
neatcar.assets       Pillow (PNG decode) + numpy
neatcar.track        numpy only
neatcar.car          numpy only
neatcar.simulation   numpy only
neatcar.evaluators   numpy only  (takes plain callables, not NEAT objects)
neatcar.metrics      stdlib; matplotlib imported lazily, optional
neatcar.training     ^ + neat-python   <- only place NEAT is imported
neatcar.replay       ^ + neat-python
neatcar.render       ^ + pygame        <- only place pygame is imported, lazily
neatcar.cli          wires it together
```

Why this matters:

- Headless training works on a server with no display, no SDL, no GPU.
- The core is testable without a video device, which is what makes CI possible.
- `ProcessPoolExecutor` workers stay cheap — no SDL init per process.

So: **never** `import pygame` at module scope outside `render.py`, and **never**
`import neat` inside `simulation.py`, `car.py`, `track.py` or `evaluators.py`.
The evaluator interface takes `Callable[[Sequence[float]], Sequence[float]]`,
which means tests can pass a lambda instead of an evolved network.

## Commands

```bash
pip install -e ".[dev,all]"     # dev install with pygame + matplotlib

neatcar train                    # windowed training
neatcar train --headless -j 8    # parallel headless, 8 workers
neatcar replay                   # replay best genome
neatcar benchmark                # sim steps/sec, no evolution
neatcar info                     # resolved config + track stats

pytest                           # full suite
pytest -m "not slow"             # skip the training smoke test
ruff check . && ruff format --check .
mypy
```

`python main.py` and `python replay.py` must keep working — they are shims that
delegate to the CLI.

## Conventions

- Python 3.11+. `tomllib` from stdlib, so no `tomli` dependency.
- Type annotations on all public functions; `disallow_untyped_defs` is on.
- Line length 100, ruff-formatted.
- No `print()` in library code — use `logging.getLogger(__name__)`.
  `print()` is fine in `scripts/`.
- Physics constants are in **per-second** units (px/s, px/s², deg/s) and are
  multiplied by `dt`. Never write per-frame constants — the original code did and
  behaviour changed with frame rate.
- Arrays are indexed `[y, x]`. Screen coordinates have y pointing **down**;
  headings are standard math angles (counter-clockwise, 0 = +x), so vertical
  motion is `y -= sin(theta) * speed`. This sign flip caused bugs in the
  prototype — keep it in one place (`car.py`) and test it.
- Nothing mutable at module scope. The prototype called `pygame.init()`,
  `set_mode()` and built a `Track` at import time, so importing it opened a
  window. Everything is constructed inside functions now.
- All per-car state is declared in `__init__` / dataclass fields. The prototype
  created `_last_checked_progress`, `prev_track_angle` and `angular_progress`
  lazily via `hasattr` checks; don't do that.

## Gotchas specific to this codebase

**Mask polarity.** In `assets/track1_border.png`, **black pixels are road, white
pixels are wall/grass**. The prototype's `track.py` had two contradictory
comments about this; the code (`brightness > 128` means wall) was correct and the
README was correct. Verified: 64.4% of that image is bright, consistent with a
thin road ribbon on a large grass field.

**Scale the boolean grid, not the image.** The prototype ran `smoothscale` on the
border PNG, which anti-aliases and produces grey pixels that then need
thresholding. Threshold first, then nearest-neighbour resample the boolean array
with numpy index arithmetic. Deterministic, and no half-wall pixels.

**Don't use `surfarray.pixels3d`.** It locks the surface and the prototype
unlocked it with bare `del` statements. Irrelevant now that assets load through
Pillow, but don't reintroduce it.

**Fitness is the thing that breaks silently.** The prototype scored
`abs(angular_progress) * 1000`, which rewards driving the wrong way round the
track, and measured angle about the image centre, which only works for a ring
track centred in frame. Replacement is centreline arc-length progress with a
high-water mark and a locked direction — plan §4.6. If you change the fitness
function, the anti-cheat tests in `tests/test_fitness.py` are the contract:
driving backwards, oscillating, and spinning in place must all score ~0.

**Save early, save often.** The prototype pickled the best genome only after
`p.run(..., 10000)` returned, so Ctrl+C lost the entire run. Best genome is
written every generation, plus NEAT checkpoints, plus a `KeyboardInterrupt`
handler that flushes artifacts.

## Verification status

All dependencies are installed and verified on Python 3.14.7 / Windows:

- `pytest`: 455 tests passing, 93% coverage
- `ruff check src tests`: clean (0 errors)
- `mypy src`: clean (0 errors)
- `neatcar train --headless -g 2`: produces a genome that completes 3 laps
- `neatcar benchmark`: ~67k car-steps/sec (~22.5x real-time)

`training.py` and `render.py` (previously the least-verified modules) now have
full test suites — `test_training.py` runs real multi-worker evolution loops and
`test_render.py` runs 40 pixel-level assertions under `SDL_VIDEODRIVER=dummy`.
