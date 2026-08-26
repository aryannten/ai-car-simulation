# Project Progress & Status Report: NEAT Self-Driving Car Simulation

**Date**: August 27, 2026  
**Repository**: `ai-car-simulation` (`neatcar`)  
**Environment**: Python 3.14.7 on Windows (x86_64)  
**Overall Status**: **Core Rebuild Complete & Fully Verified (Production Ready)**; Documentation & Repository Cleanup Pending

---

## 1. Executive Summary

The project has transitioned from an initial flat, display-bound prototype into a modular, high-performance, and fully tested production package named **`neatcar`**. 

The simulation engine has been decoupled from graphical dependencies (`pygame`), achieving pure **NumPy and Pillow** execution in the simulation core. This enables headless training on server environments, robust unit testing, and parallel multi-worker evolution.

### Key Milestones Achieved
- **Decoupled Architecture**: Simulation core (`neatcar.car`, `neatcar.track`, `neatcar.simulation`, `neatcar.fitness`) depends strictly on NumPy and Pillow. `pygame-ce` is isolated in `neatcar.render` (lazy-loaded on demand), and `neat-python` is isolated in `neatcar.training` / `neatcar.replay`.
- **High-Performance Batched Physics**: Replaced scalar, single-car Python objects with vectorized fleet states (`CarState`), achieving **67,450+ car-steps/second (~22.5x real-time)** in benchmarks.
- **Geodesic Track Geometry & Distance Transforms**: Replaced naive circular angle tracking with exact Euclidean distance transforms (wall clearance), wavefront Dijkstra geodesic progress fields, and smoothed centreline spline tracking.
- **Anti-Cheat Fitness Engine**: Implemented monotonic centreline arc-length progress with high-water marks, lap bonuses, speed incentives, and stagnation timeouts—eliminating circular spinning and backward-driving exploits.
- **Test Suite & Coverage**: **455 unit, integration, anti-cheat, and architectural tests passing** with **93% statement coverage** across the package.
- **Backward Compatibility**: Fully functional legacy shims (`main.py`, `car.py`, `track.py`, `replay.py`) maintaining backward compatibility with prototype CLI usage.

---

## 2. Progress Audit & Component Breakdown

| Subsystem / Area | Status | Implementation Details |
| :--- | :---: | :--- |
| **Packaging & Layout** | **Complete** | Modern `src/` layout with `pyproject.toml` (setuptools build backend), dependencies separated into core, `render`, `plots`, and `dev` extras. |
| **Physics & Kinematics** | **Complete** | Time-based kinematics ($\Delta t$ physics in px/s, px/s², deg/s) independent of rendering frame rate. Batched array operations across active fleet. |
| **Collision Detection** | **Complete** | Corner and edge bounding-box sampling against boolean wall masks derived with sub-pixel Euclidean distance transforms. |
| **Vision / Sensors** | **Complete** | 5 raycasts (default: -90°, -45°, 0°, +45°, +90°) + optional speed input (6 inputs total). Vectorized ray marching with max range clipping. |
| **Track Analysis & Cache** | **Complete** | Automatic start pose & tangent heading extraction; derived geometry cached in `.neatcar_cache/*.npz` (<45ms load time). |
| **Fitness Function** | **Complete** | Monotonic high-water arc progress along track centreline. Anti-cheat verified against reverse driving, wall-rubbing, and idling. |
| **Evolution Engine** | **Complete** | Multi-process worker evaluation via `ProcessPoolExecutor`, generation logging, checkpointing, and graceful interrupt (`SIGINT`) handling. |
| **Interactive Rendering** | **Complete** | `pygame-ce` renderer with HUD telemetry overlay, leading-car highlight, sensor ray toggle (`R`), and fast-forward mode (`F`). |
| **Asset Pipeline** | **Complete** | Procedural asset generation (`scripts/generate_assets.py`) and robust flood-fill background removal (`scripts/process_assets.py`). |
| **CLI & Tools** | **Complete** | Unified entrypoint: `neatcar train`, `neatcar replay`, `neatcar benchmark`, `neatcar info`, `neatcar track`. |
| **Test Suite** | **Complete** | 455 passing tests covering architecture rules, physics, collision edge cases, anti-cheating, config parsing, rendering, and training. |

---

## 3. Verified Performance & Test Metrics

### Test Suite Execution
```text
============================= test session starts =============================
platform win32 -- Python 3.14.7, pytest-9.1.1, pluggy-1.6.0
rootdir: C:\Users\aryan\OneDrive\Desktop\ai-car-simulation
configfile: pyproject.toml
testpaths: tests
plugins: cov-7.1.0
collected 455 items

tests\test_architecture.py ............................................. [  9%]
tests\test_assets.py ...................                                 [ 21%]
tests\test_car.py ...........................................            [ 30%]
tests\test_cli.py .................................                      [ 38%]
tests\test_config.py ................................................... [ 49%]
tests\test_fitness.py ...........................                        [ 56%]
tests\test_geometry.py ....................................              [ 64%]
tests\test_metrics.py ..........................                         [ 70%]
tests\test_render.py ........................................            [ 78%]
tests\test_simulation.py ..............................                  [ 85%]
tests\test_track.py ........................................             [ 94%]
tests\test_training.py ..........................                        [100%]

============================ 455 passed in 22.11s =============================
```

### Code Coverage Breakdown (`pytest-cov`)
```text
Name                           Stmts   Miss  Cover   Missing
------------------------------------------------------------
src\neatcar\__init__.py            3      0   100%
src\neatcar\assets.py             51      1    98%   59
src\neatcar\car.py               118      0   100%
src\neatcar\cli.py               211     37    82%   98-118, 129-165, 191-192
src\neatcar\config.py            236      2    99%   53, 535
src\neatcar\evaluators.py         36      0   100%
src\neatcar\fitness.py            55      0   100%
src\neatcar\geometry.py          149      0   100%
src\neatcar\logging_setup.py      35      9    74%   34-42, 47, 67, 74
src\neatcar\metrics.py           117      1    99%   87
src\neatcar\replay.py            100     49    51%   59-70, 89, 92-93, 101, 143-187
src\neatcar\simulation.py        124      2    98%   227, 232
src\neatcar\track.py             265     11    96%   333, 354, 369, 428, 432, 449, 466, 479, 488, 522-523
src\neatcar\training.py          185     13    93%   136-144, 154-158, 364, 460-463, 516
------------------------------------------------------------
TOTAL                           1685    125    93%
```
*(Note: `render.py` is excluded from coverage by policy in `pyproject.toml`, but verified by 40 pixel-level tests in `test_render.py` using SDL dummy video driver).*

### Simulation Throughput Benchmark
- **Track Derivation (Cached)**: 43.6 ms
- **Cars**: 50
- **Steps**: 500
- **Throughput**: **67,458 car-steps/sec**
- **Simulation Speedup**: **22.5x real-time**

---

## 4. Current Deficiencies & Technical Debt

Despite the complete functional implementation, the following issues remain to be resolved:

1. **Linter & Formatter Diagnostics (Ruff)**:
   - `src/` has **21 warnings/errors** (e.g. line lengths $> 100$ in `simulation.py`, unused import `pygame` in typing block in `render.py`, unsorted `__all__`, redundant `int` casts in `track.py`, and `os.replace` instead of `Path.replace`).
   - `tests/` has **65 warnings/errors** (mostly unused lambda arguments `ARG005`, unformatted import blocks `I001`, and long lines `E501`).
2. **Type Checker Diagnostics (Mypy)**:
   - In `src/neatcar/config.py:505`, an unused `# type: ignore[call-arg]` comment causes a mypy failure when `warn_unused_ignores = true`.
   - In `pyproject.toml`, `tool.mypy.python_version = "3.11"` fails to parse Python 3.14 NumPy type alias syntax (`Type statement is only supported in Python 3.12 and greater`). Setting target version to `3.12` or removing the pin resolves this.
3. **Outdated Documentation**:
   - `README.md` still describes the obsolete prototype (flat structure, scalar `Car` class, 5-input network, `abs(angular_progress)` fitness, and old invocation commands). It needs to be rewritten to document `neatcar` commands, TOML configuration, and new architecture.
   - `CLAUDE.md` states "Current state: mid-rebuild" and references a non-existent `docs/REBUILD_PLAN.md`.
4. **Git Repository Hygiene**:
   - `src/`, `tests/`, `pyproject.toml`, `LICENSE`, and `CLAUDE.md` remain untracked in Git.
   - Core root files (`car.py`, `main.py`, `track.py`, `replay.py`, `requirements.txt`, `.gitignore`) are modified but unstaged.
5. **Stale Best Genome**:
   - `saves/best_genome.pkl` contains a placeholder/prototype genome with 0 fitness that crashes at step 28. A fully evolved, multi-lap genome should be placed here so out-of-the-box replay works seamlessly.

---

## 5. Remaining Work (Action Plan & Next Steps)

The remaining work is divided into four focused phases:

```mermaid
flowchart TD
    A[Phase 1: Code Quality & Typing] --> B[Phase 2: Git Hygiene & Staging]
    B --> C[Phase 3: Documentation Updates]
    C --> D[Phase 4: Reference Genome & CI Setup]
```

### Phase 1: Code Quality, Linting & Type Checking
- [ ] **Run Ruff auto-fixes**:
  ```bash
  python -m ruff check src tests --fix
  python -m ruff format src tests
  ```
- [ ] **Fix remaining manual lint issues**:
  - Break long lines in `src/neatcar/simulation.py` and `tests/test_simulation.py`.
  - Fix exception chaining (`raise RenderError(...) from error`) in `src/neatcar/render.py`.
  - Replace `os.replace` with `Path.replace` in `src/neatcar/track.py`.
- [ ] **Fix Mypy configuration & type annotations**:
  - Update `python_version = "3.12"` under `[tool.mypy]` in `pyproject.toml`.
  - Remove unused `# type: ignore[call-arg]` on line 505 of `src/neatcar/config.py`.
  - Ensure `mypy` passes cleanly with zero errors.

### Phase 2: Git Repository Hygiene
- [ ] Stage and commit the deleted `__pycache__/*.pyc` files.
- [ ] Track and stage new files: `src/`, `tests/`, `pyproject.toml`, `LICENSE`.
- [ ] Commit the modern rebuild under an informative commit message (e.g., `feat: overhaul simulation into modular neatcar package with batched physics and test suite`).

### Phase 3: Documentation Refresh
- [ ] **Update `README.md`**:
  - Replace outdated prototype description with `neatcar` documentation.
  - Document installation via `pip install -e ".[all]"`.
  - Document CLI commands (`neatcar train`, `neatcar replay`, `neatcar info`, `neatcar benchmark`, `neatcar track`).
  - Document the 6 inputs (5 rays + normalized speed) and 2 continuous outputs (steer, throttle).
  - Clarify the role of compatibility shims (`main.py`, `replay.py`).
- [ ] **Update `CLAUDE.md`**:
  - Change status from "mid-rebuild" to "rebuild complete".
  - Remove references to non-existent `docs/REBUILD_PLAN.md`.

### Phase 4: Reference Model & Continuous Integration
- [ ] **Train a high-performance reference genome**:
  - Run a 30–50 generation training session (`neatcar train --headless -g 50 -j 4`).
  - Save the resulting multi-lap winner into `saves/best_genome.pkl`.
- [ ] **Establish GitHub Actions CI workflow**:
  - Create `.github/workflows/ci.yml` running on Ubuntu/Windows.
  - Execute `ruff check`, `ruff format --check`, `mypy`, and `pytest` on push and PR.
- [ ] **(Optional / Future Expansion)**:
  - Add multi-track procedural generation or custom track SVG/PNG loaders.
  - Add in-window real-time neural network activation visualizer.

---

## 6. Summary Checklist

- [x] Vectorized physics engine & batched `CarState`
- [x] Pure NumPy/Pillow headless core simulation
- [x] Geodesic progress field & Euclidean wall clearance
- [x] Anti-cheat arc-length fitness tracking
- [x] NEAT multi-process training loop & replay module
- [x] Pygame-ce HUD and renderer
- [x] Unified `neatcar` CLI & legacy shims
- [x] Comprehensive test suite (455 tests, 93% coverage)
- [ ] Ruff lint clean-up (21 in src, 65 in tests)
- [ ] Mypy type validation clean-up (1 unused ignore + Python version target)
- [ ] Comprehensive `README.md` & `CLAUDE.md` documentation rewrite
- [ ] Commit rebuild to Git version control
- [ ] Train & save production reference genome (`saves/best_genome.pkl`)
- [ ] CI pipeline (`.github/workflows/ci.yml`)
