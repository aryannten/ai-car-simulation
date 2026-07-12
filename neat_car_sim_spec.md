# NEAT Self-Driving Car Simulation — Project Spec

## 1. Overview
Build a 2D top-down self-driving car simulation in Python where a population of cars learns to drive a custom track using the NEAT (NeuroEvolution of Augmenting Topologies) algorithm. Each car is controlled by its own evolved neural network, which takes simulated distance-sensor readings as input and outputs steering/throttle decisions. Across generations, the population should visibly improve at staying on track, taking corners, and surviving longer.

## 2. Goal
A working, watchable simulation: on launch, ~30-50 cars spawn at the start line and attempt to drive the track. When all cars crash or time out, NEAT evolves the next generation from the fittest survivors. Over many generations, cars should evolve from "drives into the wall immediately" to "completes the lap smoothly."

## 3. Tech Stack
- **Python 3.10+**
- **pygame** — rendering, game loop, input, collision detection
- **neat-python** — NEAT algorithm implementation (genomes, species, evolution)
- **numpy** — vector math for sensor raycasting
- **pickle** — saving/loading the best genome

## 4. Core Architecture

### 4.1 Track System
- A track defined as a closed-loop road on a background image or drawn with polygons (simple oval/figure-8 to start, more complex track as a stretch goal).
- Track boundaries represented as collision masks (pygame mask collision against a track-border image is simplest, since pixel-perfect collision avoids manual polygon math).
- A checkpoint system: invisible gates placed at intervals around the track, used to measure progress (prevents cars from "cheating" by driving in tiny circles for high fitness).
- Start position and starting angle defined per track.

### 4.2 Car Agent
- Represented as a rotated sprite (simple car PNG or a drawn rectangle/triangle if no asset).
- State: `x, y, angle, speed, alive`.
- Movement model: simple kinematic model — `speed` changes based on throttle output, `angle` changes based on steering output, position updates via `x += cos(angle) * speed`, `y += sin(angle) * speed`.
- Collision check each frame against track border mask — if collision, mark car as `alive = False` and freeze it.
- Each car owns one NEAT genome/network instance.

### 4.3 Sensors (the car's "vision")
- 5–7 raycasts fired from the car at fixed angles relative to its heading (e.g., -90°, -45°, 0°, 45°, 90°, optionally ±60° for finer cornering awareness).
- Each ray steps outward from the car until it hits the track border (or a max distance), returning a normalized distance value (0 = wall touching car, 1 = max range with no wall).
- These distances are the **inputs** to the neural network.
- Draw rays as thin lines in debug/visualization mode so it's visually obvious what the car "sees."

### 4.4 NEAT Neural Network Controller
- **Inputs:** N sensor distances (normalized 0–1) + optionally current speed (normalized).
- **Outputs:** 2 values:
  - Steering: continuous value mapped to turn left/right (e.g., output range -1 to 1 → angle delta).
  - Throttle: continuous value mapped to accelerate/brake (e.g., 0 to 1 → speed delta), OR split into 2 separate outputs (accelerate, brake) if you want discrete-style control.
- Each car's network is queried every frame: `outputs = net.activate(sensor_readings)`.

### 4.5 Fitness Function
This is the most important tuning lever — get this wrong and cars evolve weird/cheaty behavior. Suggested formula:
```
fitness = (distance_traveled_along_track) + (checkpoints_passed * checkpoint_bonus) - (time_penalty_if_stuck)
```
- Reward forward progress along the track centerline (use checkpoint index + interpolated progress between checkpoints), not raw distance traveled (raw distance rewards spinning in place or driving backward).
- Small penalty for very low speed sustained over time (discourages cars that just sit still to avoid crashing).
- Optional: bonus for completing a full lap, big fitness jump to strongly favor finishers.

### 4.6 Population & Generation Management
- Use `neat-python`'s `Population` class with a config file (`neat_config.txt`) defining:
  - `pop_size` (start with 30–50)
  - Input/output node counts matching sensor count and action count
  - Activation function (tanh is typical)
  - Mutation rates, species thresholds — use NEAT defaults first, tune later
- Each generation: spawn all genomes as cars simultaneously on the same track, run simulation until all cars are dead or a max-time cutoff is hit, report fitness back to NEAT, evolve next generation.
- Run for a configurable number of generations or indefinitely until manually stopped.

### 4.7 Visualization Layer
- Real-time pygame window showing all cars driving simultaneously, color-coded or with the leading car highlighted.
- HUD overlay: current generation number, number of cars alive, best fitness this generation, all-time best fitness, elapsed time.
- Sensor ray visualization toggle (key press to show/hide rays for the leading car, since showing rays for 50 cars at once is visual noise).
- Speed control: ability to fast-forward simulation (skip rendering frames) so generations evolve faster than real-time when you don't need to watch.

### 4.8 Persistence
- Save the best genome of each generation (or just the all-time best) to a `.pkl` file via `pickle`.
- A separate "replay mode" script that loads a saved genome and drives a single car on the track, so you can show off the final trained agent without re-running evolution.

## 5. Project Structure
```
ai-car-simulator/
├── main.py                 # entry point, runs the NEAT training loop
├── car.py                  # Car class: physics, sensors, collision
├── track.py                # Track class: border mask, checkpoints, start pos
├── neat_config.txt         # NEAT hyperparameters
├── replay.py               # loads best_genome.pkl and runs a single car
├── assets/
│   ├── track1.png          # track background/border image
│   └── car.png             # car sprite
├── saves/
│   └── best_genome.pkl
└── requirements.txt
```

## 6. NEAT Config Parameters (starting point)
```ini
[NEAT]
fitness_criterion     = max
fitness_threshold      = 100000
pop_size               = 40
reset_on_extinction    = True

[DefaultGenome]
num_inputs              = 5
num_outputs             = 2
num_hidden              = 0
activation_default      = tanh
activation_mutate_rate  = 0.0
aggregation_default     = sum
```
(Tune `num_inputs` to match your actual sensor count.)

## 7. Controls (debug/dev mode)
- `SPACE` — pause/resume simulation
- `R` — toggle sensor ray visualization
- `F` — toggle fast-forward (skip-frame mode)
- `ESC` — quit and save current best genome

## 8. Stretch Goals (in rough order of effort)
1. Multiple selectable tracks, generalization test (train on track A, test on track B).
2. Discrete vs continuous control comparison (does discrete steering evolve faster than continuous?).
3. Live matplotlib/plot of fitness-over-generations graph rendered alongside the sim.
4. Export a short video/GIF of generation 1 vs generation 50 for content (good Reel material).
5. Swap NEAT for a basic DQN agent on the same track as a comparison project.

## 9. Definition of Done
- Cars visibly improve in driving ability across generations (qualitative — should be obvious watching gen 1 vs gen 20+).
- At least one genome successfully completes a full lap without crashing.
- Best genome is saved and can be replayed independently of the training loop.
- HUD clearly displays generation count and fitness stats in real time.
