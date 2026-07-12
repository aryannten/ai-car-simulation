# NEAT Self-Driving Car Simulation

A 2D top-down self-driving car simulation where a population of cars learns to navigate a race track using [NEAT](https://neat-python.readthedocs.io/) (NeuroEvolution of Augmenting Topologies). Each car is controlled by its own evolved neural network — taking distance sensor readings as input and producing steering and throttle decisions as output. Over generations, the population evolves from crashing immediately into walls to smoothly completing laps.

![Track](assets/track1.png)

## How It Works

Each car is equipped with **5 distance sensors** (raycasts at -90°, -45°, 0°, +45°, +90° relative to heading) that measure distance to the nearest wall. These normalized distances are fed into a small neural network evolved by NEAT, which outputs two continuous values:

- **Steering** (-1 to 1) — mapped to angular velocity, scaled by current speed
- **Throttle** (-1 to 1) — mapped to acceleration

A generation runs until all cars crash or a frame cap is reached. Fitness is based on angular progress around the track center — cars that drive further around the loop score higher. NEAT then evolves the next generation from the fittest survivors.

### Architecture

```
Sensors (5 floats)  →  NEAT Neural Network  →  Steering + Throttle (2 floats)
                         (evolved topology)
```

The network starts with zero hidden nodes. NEAT adds nodes and connections through mutation as needed — the topology itself is part of what evolves.

## Project Structure

```
├── main.py              # Entry point — runs the NEAT training loop
├── car.py               # Car class: physics, sensors, collision, fitness
├── track.py             # Track class: loads map + border mask, finds start position
├── replay.py            # Replays a saved genome on the track
├── neat_config.txt      # NEAT hyperparameters (population size, mutation rates, etc.)
├── assets/
│   ├── track1.png       # Track background image
│   ├── track1_border.png  # Binary collision mask (black = road, white = wall)
│   └── car.png          # Car sprite
├── saves/
│   └── best_genome.pkl  # Best evolved genome (saved after training)
├── scripts/
│   ├── generate_assets.py
│   └── process_assets.py
└── requirements.txt
```

## Getting Started

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
git clone https://github.com/aryannten/ai-car-simulation.git
cd ai-car-simulation
pip install -r requirements.txt
```

### Run Training

```bash
python main.py
```

This opens a pygame window showing all cars driving simultaneously. Training runs for up to 10,000 generations (or until you stop it). The best genome is saved to `saves/best_genome.pkl` on completion.

### Replay Best Genome

```bash
python replay.py
```

Loads the saved genome and runs a single car on the track, with sensor visualization enabled by default.

## Controls

| Key   | Action                                  |
|-------|-----------------------------------------|
| `R`   | Toggle sensor ray visualization         |
| `F`   | Toggle fast-forward (skip rendering)    |
| `ESC` | Quit                                    |

Fast-forward mode skips all rendering, so generations evolve as fast as your CPU allows. Useful for overnight training runs.

## Configuration

All NEAT parameters live in [`neat_config.txt`](neat_config.txt). Key settings:

| Parameter         | Default | Notes                                      |
|-------------------|---------|--------------------------------------------|
| `pop_size`        | 100     | Cars per generation                        |
| `num_inputs`      | 5       | Must match sensor count in `car.py`        |
| `num_outputs`     | 2       | Steering + throttle                        |
| `activation_default` | tanh | Output range -1 to 1                       |
| `conn_add_prob`   | 0.5     | Probability of adding a new connection     |
| `node_add_prob`   | 0.2     | Probability of adding a new hidden node    |

Car physics constants are in `car.py` — max speed, steering sensitivity, and sensor range can be tuned there.

## Fitness Function

Fitness is computed as a combination of:

- **Angular progress** — how many radians the car has swept around the track center (multiplied by 1000). This rewards forward progress along the loop without requiring hand-placed checkpoints.
- **Distance traveled** — a small linear bonus (`distance * 0.1`) to break ties between cars with similar angular progress.
- **Stagnation penalty** — cars that fail to make angular progress over 100-frame windows are killed early to free up compute for the rest of the population.

## Adding a New Track

1. Create a track background image (any resolution — it will be scaled to 1200×800).
2. Create a corresponding binary border mask: **black pixels = road**, **white pixels = wall/grass**. Name it `<track>_border.png`.
3. Place both in `assets/`.
4. Update the filenames in `track.py` (`__init__` method).

The start position is auto-detected from the checkered start/finish pattern on the track image. If your track doesn't have one, the fallback logic searches for a road pixel near the bottom center.

## Tech Stack

- **[pygame-ce](https://pyga.me/)** — rendering, game loop, collision detection via pixel masks
- **[neat-python](https://neat-python.readthedocs.io/)** — NEAT algorithm implementation
- **[NumPy](https://numpy.org/)** — array ops for mask construction and start position detection

## License

MIT
