# DL-SimShapeOptimizer (CFD Project Optimizer)

An end-to-end Python/C++ framework for **Zero-Shot Inverse Aerodynamic Design via Deep Neuroevolution**.

Instead of running a shape-optimization loop per target geometry, this system uses Covariance Matrix Adaptation Evolution Strategy (CMA-ES) to evolve the **weight tensors of a Neural Generator (GNN/MLP)**. Once trained, the frozen GNN predicts optimal aerodynamic fairing control parameters in milliseconds for unseen payload and constraint polygons while strictly enforcing spatial bounds.

---

## Key Features

* **Zero-Shot Inference:** Predicts optimal aerodynamic shapes under physical constraints in milliseconds.
* **Strict Packaging Constraints:** [geometry_engine.py](src/aerodynamic_optimizer/geometry_engine/geometry_engine.py) uses boolean operations (`OR` / `AND`) to guarantee full payload enclosure and clip splines within constraint boundaries.
* **Solver-Agnostic CFD Orchestration:** [simulation_engine.py](src/aerodynamic_optimizer/simulation_engine/simulation_engine.py) supports both **Fluidchen** (`external/fluidchen_cpp`) and **SU2** (`SU2Solver`) via `BaseSimulationSolver`.
* **Transient Drag Evaluation:** [physics_coefficient_engine.py](src/aerodynamic_optimizer/physics_coefficient_engine/physics_coefficient_engine.py) evaluates steady-state $C_d$ from Fluidchen VTK series (`CustomASCIIParser`) or SU2 `history.csv` (`SU2HistoryParser`).
* **Terminal User Interface (TUI) & Interactive Viewer:** Includes a live `rich` TUI dashboard, Matplotlib geometry editor, and standalone HTML/JS CFD flow viewer.

Architecture diagrams (Class, State, and Sequence in Mermaid) live in [docs/architecture/UMLdiagrams/](docs/architecture/UMLdiagrams/class_diagram.md).

---

## Requirements & Installation

1. **Submodules & Python Environment (Python 3.10+):**
   ```bash
   git submodule update --init --recursive
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e ".[dev]"
   ```

2. **C++ CFD Solver (Fluidchen):**
   Located in `external/fluidchen_cpp` (auto-compiled on first run by `FluidchenSolver`). To build manually:
   ```bash
   mkdir -p external/fluidchen_cpp/build
   cd external/fluidchen_cpp/build
   cmake -DCMAKE_BUILD_TYPE=RELEASE ..
   make -j
   cd ../../..
   ```

---

## CLI Usage Commands

Run all commands from the repository root with `.venv` active (or via `.venv/bin/python`).

All execution commands should be run from the repository root with `.venv` active (or via `.venv/bin/python`).

### Quickstart Example (Hardcoded End-to-End Script)
```bash
# Run hardcoded 2-case training + zero-shot inference example (add --mock for dry-run)
python scripts/examples/quickstart.py
```

### 1. Initialize & Train a Weight Study
```bash
# Initialize study folder under studies/weight_study_1
python scripts/train.py weight_study_1 --create-standard

# Train or auto-resume from weights/best_weights.pt
python scripts/train.py weight_study_1 --generations 50 --popsize 16
```

### 2. Zero-Shot Inference & Interactive Geometry Editor
```bash
# Interactive Matplotlib geometry editor + zero-shot inference + HTML viewer
python scripts/infer.py weight_study_1 --interactive

# Single case ID, JSON file path, or batch JSON
python scripts/infer.py weight_study_1 1
python scripts/infer.py weight_study_1 data/cases/inference_benchmark.json
```

### 3. Hyperparameter Scale Studies & Utilities
```bash
# Run single-case hyperparameter scale study (variable or constant reference area)
python scripts/studies/run_scale_study.py --epsilon 5 --multiplier 1 --control-points 6 --evaluator constant_area

# Launch parallel scale studies in tmux
bash scripts/studies/launch_tmux.sh --mode standard

# Geometry editor/visualizer & timelapse tools
python scripts/tools/inputcase_generator.py --mode visualize --json-path data/cases/inference_benchmark.json
python scripts/tools/generate_timelapses.py
```

---

## Testing & Validation

```bash
# Run all fast unit & mocked integration tests
python -m pytest -m "not cfd" -v

# Run full real-CFD pipeline tests (requires built Fluidchen binary)
python -m pytest -m cfd -v
```
