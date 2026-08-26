# NEAT Self-Driving Car Simulation

A 2D top-down self-driving car simulation where a population of cars learns to navigate a race track using [NEAT](https://neat-python.readthedocs.io/) (NeuroEvolution of Augmenting Topologies). Each car is controlled by its own evolved neural network — taking distance sensor readings as input and producing steering and throttle decisions as output. Over generations, the population evolves from crashing immediately into walls to smoothly completing laps.

![Track](assets/track1.png)

## How It Works

Each car is equipped with **5 distance sensors** (raycasts at -90°, -45°, 0°, +45°, +90° relative to heading) plus its **normalised speed** (6 inputs total). These are fed into a small neural network evolved by NEAT, which outputs two continuous values:

- **Steering** (-1 to 1) — mapped to angular velocity, scaled by current speed
- **Throttle** (-1 to 1) — mapped to acceleration / braking

A generation runs until all cars crash, stagnate, or a step budget is reached. Fitness is based on **centreline arc-length progress** around the track — cars that drive further along the road score higher, with lap bonuses and speed incentives. NEAT then evolves the next generation from the fittest survivors.

```
Sensors (5 floats) + Speed (1 float)  →  NEAT Neural Network  →  Steering + Throttle (2 floats)
                                          (evolved topology)
```

The network starts with zero hidden nodes. NEAT adds nodes and connections through mutation as needed — the topology itself is part of what evolves.

## Architecture

The simulation core depends **only on NumPy and Pillow**, so headless training works on machines with no display, no SDL, and no GPU. Rendering (`pygame-ce`) and evolution (`neat-python`) are cleanly separated:

```
neatcar.config       pure stdlib + numpy
neatcar.assets       Pillow (PNG decode) + numpy
neatcar.track        numpy only
neatcar.car          numpy only
neatcar.simulation   numpy only
neatcar.evaluators   numpy only
neatcar.fitness      numpy only
neatcar.metrics      stdlib; matplotlib optional
neatcar.training     ^ + neat-python
neatcar.replay       ^ + neat-python
neatcar.render       ^ + pygame-ce (lazily imported)
neatcar.cli          wires it all together
```

## Project Structure

```
├── src/neatcar/             # The main package
│   ├── car.py               # Batched car physics (CarState, vectorised fleet)
│   ├── track.py             # Track loading, wall masks, centreline, geodesic progress
│   ├── simulation.py        # Episode runner, collision, stagnation
│   ├── fitness.py           # Arc-length fitness with anti-cheat (high-water, lap tracking)
│   ├── evaluators.py        # Policy evaluation interface (Callable, not NEAT-specific)
│   ├── training.py          # NEAT integration, multi-worker training loop
│   ├── replay.py            # Load & drive a saved genome
│   ├── render.py            # Pygame-ce renderer, HUD, sensor visualisation
│   ├── config.py            # Typed, frozen dataclass configuration (TOML)
│   ├── geometry.py          # Raycasting, distance transforms, centreline math
│   ├── assets.py            # PNG loading via Pillow
│   ├── metrics.py           # Fitness/species plots
│   ├── cli.py               # CLI entry point (neatcar train/replay/benchmark/info/track)
│   └── logging_setup.py     # Structured logging
├── tests/                   # 455 tests (93% coverage)
├── main.py                  # Compatibility shim → neatcar train
├── replay.py                # Compatibility shim → neatcar replay
├── car.py                   # Compatibility shim → neatcar.car
├── track.py                 # Compatibility shim → neatcar.track
├── neat_config.txt          # NEAT hyperparameters
├── pyproject.toml           # Build config, extras, tool settings
├── assets/
│   ├── track1.png           # Track background image
│   ├── track1_border.png    # Binary collision mask (black = road, white = wall)
│   └── car.png              # Car sprite
├── saves/
│   └── best_genome.pkl      # Best evolved genome
├── runs/                    # Training run artifacts (per-generation logs, plots)
├── scripts/
│   ├── generate_assets.py   # Procedural asset generation (Pillow, no display needed)
│   └── process_assets.py    # Convert third-party art into neatcar assets
└── requirements.txt
```

## Getting Started

### Prerequisites

- Python 3.11+
- pip

### Installation

```bash
git clone https://github.com/aryannten/ai-car-simulation.git
cd ai-car-simulation

# Full install (rendering + plots + dev tools)
pip install -e ".[dev,all]"

# Or minimal (headless training only — no pygame, no matplotlib)
pip install -e .
```

### Run Training (Windowed)

```bash
neatcar train
# or the legacy way:
python main.py
```

Opens a pygame window showing all cars driving simultaneously. Press `F` to fast-forward, `R` to toggle sensor rays, `ESC` to quit.

### Run Training (Headless, Multi-Worker)

```bash
neatcar train --headless -j 8 -g 100 --seed 42
```

No window, 8 parallel workers, 100 generations, reproducible seed. Ideal for servers and overnight runs.

### Replay Best Genome

```bash
neatcar replay
neatcar replay saves/best_genome.pkl
# or:
python replay.py
```

### Other Commands

```bash
neatcar benchmark          # simulation throughput (car-steps/sec)
neatcar info               # resolved config + track statistics
neatcar track --stats      # dump debug PNG of derived geometry + curvature stats
```

## Controls

| Key   | Action                                  |
|-------|-----------------------------------------|
| `R`   | Toggle sensor ray visualisation         |
| `F`   | Toggle fast-forward (skip rendering)    |
| `ESC` | Quit                                    |

## Configuration

All simulation parameters can be customised via a TOML config file:

```bash
neatcar train -c my_config.toml
```

See the defaults with `neatcar info`. Key settings:

| Section     | Parameter               | Default | Notes                                      |
|-------------|-------------------------|---------|--------------------------------------------|
| `[train]`   | `neat_config`           | `neat_config.txt` | Path to NEAT hyperparameters  |
| `[train]`   | `generations`           | 100     | Training generations                       |
| `[sim]`     | `max_steps`             | 4000    | Step budget per generation                 |
| `[car]`     | `max_speed_px_s`        | 300.0   | Top speed in px/s                          |
| `[sensors]` | `angles_deg`            | [-90, -45, 0, 45, 90] | Sensor ray directions    |
| `[sensors]` | `include_speed`         | true    | Feed normalised speed as extra input       |
| `[fitness]` | `progress_weight`       | 1000.0  | Reward per unit of track progress          |
| `[fitness]` | `lap_bonus`             | 500.0   | Bonus per completed lap                    |
| `[render]`  | `fps`                   | 60      | Target frame rate                          |

NEAT-specific parameters (population size, mutation rates) are in [`neat_config.txt`](neat_config.txt).

## Fitness Function

Fitness is computed as centreline arc-length progress with anti-cheat mechanisms:

```
fitness = progress_weight × high_water_progress
        + lap_bonus × laps_completed
        + speed_weight × mean_speed
        - crash_penalty × crashed
```

- **Centreline progress** — measured along the derived track centreline, not raw distance or angle. Uses a monotonic high-water mark so reversing never earns credit.
- **Lap bonus** — big discrete jump for completing a full loop.
- **Speed incentive** — breaks ties between policies that complete laps equally.
- **Stagnation detection** — cars that fail to make minimum progress within a time window are retired early.

## Adding a New Track

1. Create a track background image (any resolution — it will be scaled to 1200×800).
2. Create a corresponding binary border mask: **black pixels = road**, **white pixels = wall/grass**. Name it `<track>_border.png`.
3. Place both in `assets/`.
4. Update the paths in a TOML config or pass them via `[track]` section:
   ```toml
   [track]
   surface_image = "assets/my_track.png"
   border_image = "assets/my_track_border.png"
   ```

The start position is auto-detected from the checkered start/finish pattern on the track image. If your track doesn't have one, the fallback logic picks the road pixel with the highest clearance from walls.

## Development

```bash
# Run tests
pytest

# Run tests (skip slow training smoke tests)
pytest -m "not slow"

# Lint and format
ruff check src tests && ruff format --check src tests

# Type check
mypy

# Benchmark simulation throughput
neatcar benchmark -n 100 -s 1000
```

## Tech Stack

- **[NumPy](https://numpy.org/)** — batched physics, sensor raycasting, distance transforms
- **[Pillow](https://python-pillow.org/)** — PNG loading without a display
- **[neat-python](https://neat-python.readthedocs.io/)** — NEAT algorithm implementation
- **[pygame-ce](https://pyga.me/)** — interactive rendering (optional)
- **[matplotlib](https://matplotlib.org/)** — fitness/species plots (optional)

## License

MIT
