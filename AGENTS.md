# AGENTS.md — Repository Guide for AI Agents

> **Language:** This repository is in **English**. Write all code, docstrings, comments, tests, documentation, and commit messages in English.

## 1. Project Overview

**DL-SimShapeOptimizer** (CFD Project Optimizer) is an end-to-end Python/C++ framework for **Zero-Shot Inverse Aerodynamic Design via Deep Neuroevolution**.

Instead of running a shape-optimization loop per target geometry, the pipeline uses **CMA-ES** (Covariance Matrix Adaptation Evolution Strategy) to evolve the flattened weight vector ($\theta$) of a **PyTorch Geometric GNN + MLP**. Once trained, the frozen neural generator predicts optimal 2D aerodynamic fairing control parameters in milliseconds for unseen payload and constraint polygons while strictly enforcing packaging and spatial bounds.

The system runs in two phases:
1. **Phase A — Off-line GNN Training (`OptimizationOrchestrator.train`)**: CMA-ES proposes candidate weight vectors; for each candidate, the GNN predicts fairing parameters across $M$ training cases, `GeometryEngine` builds valid obstacle masks, `SimulationEngine` runs CFD cases in parallel (`FluidchenSolver` or `SU2Solver`), and `PhysicsCoefficientEngine` computes mean drag ($C_d$) as fitness.
2. **Phase B — Zero-Shot Inference (`OptimizationOrchestrator.infer`)**: A frozen (`mode="execution"`) predictor generates fairing parameters for an unseen case, `GeometryEngine` constructs the fairing, and an optional CFD validation run computes $C_d$.

---

## 2. Repository Layout

```text
DL-SimShapeOptimizer/
├── README.md                          # Project overview and quickstart CLI commands
├── AGENTS.md                          # Tracked repository guide for AI agents
├── pyproject.toml                     # PEP 621 packaging (src/ layout), pytest, ruff (88 cols)
├── requirements.txt                   # Legacy pinned dependency snapshot
├── external/                          # External CFD solvers & binaries
│   ├── fluidchen_cpp/                 # Git submodule (branch: ws2) — C++ Fluidchen solver
│   └── su2_bin/                       # Gitignored local SU2 binaries target
├── src/
│   └── aerodynamic_optimizer/         # Installable Python package (`pip install -e ".[dev]"`)
│       ├── contracts.py               # Pure dataclass contracts (DomainBounds, DesignCase, GeometryResult, FlowFrame, SimulationOutput, TrainingSnapshot)
│       ├── paths.py                   # Canonical repository, external, and data paths
│       ├── orchestrator/
│       │   ├── orchestrator.py        # OptimizationOrchestrator
│       │   ├── tui.py                 # RichTUIMonitor (BaseTrainingMonitor) + NullWriter
│       │   ├── plotting.py            # Training geometry & KPI evolution plots
│       │   └── history_logger.py      # geometries.json persistence
│       ├── control_parameters_predictor/
│       │   ├── predictor.py           # ControlParametersPredictor
│       │   ├── correction_factor_predictor.py # CorrectionFactorToRadiusRangePredictor (delegates ray-casting to GeometryEngine)
│       │   └── config.yaml
│       ├── geometry_engine/
│       │   └── geometry_engine.py     # Stateless/legacy GeometryEngine (compute_radial_bounds, build_fairing)
│       ├── simulation_engine/
│       │   ├── simulation_engine.py   # SimulationEngine + get_solver_for_study()
│       │   ├── interfaces.py          # BaseSimulationSolver, BaseWorkspaceManager, BaseTrainingMonitor
│       │   ├── workspace.py           # LocalWorkspaceManager (SHA-256 sync delegating to solver.has_valid_output)
│       │   ├── printers.py            # ConsoleMonitor (BaseTrainingMonitor)
│       │   └── solvers/
│       │       ├── fluidchen_solver.py# FluidchenSolver (CMake build + .dat/.pgm + VTK read_results -> SimulationOutput)
│       │       └── su2_solver.py      # SU2Solver (SU2_CFD lookup/download + .su2/.cfg + CSV read_results -> SimulationOutput)
│       ├── physics_coefficient_engine/
│       │   └── physics_coefficient_engine.py # Solver-agnostic PhysicsCoefficientEngine (compute_cd on SimulationOutput) + factory
│       ├── weights_optimizer/
│       │   └── cmaes_loop.py          # Pure-NumPy CMAESOptimizer (decoupled from PyTorch)
│       └── visualization/
│           ├── geometry_editor.py     # Interactive Matplotlib GeometryEditor & GeometryVisualizer
│           ├── inference_plots.py     # ASCII, VTK flow PNG, physical PNG, interactive HTML viewer
│           └── inference_runner.py    # run_single_inference, parse_input_value, extract_boundary_coords
├── scripts/
│   ├── train.py                       # Primary CLI: init (--create-standard), train, and resume studies
│   ├── infer.py                       # Unified inference CLI (--interactive GUI or case ID / JSON batch)
│   ├── studies/
│   │   ├── run_scale_study.py         # Unified scale study (--predictor, --evaluator)
│   │   └── launch_tmux.sh             # Unified tmux launcher (--mode standard|constant_area, --resume)
│   ├── examples/
│   │   └── quickstart.py              # Hardcoded end-to-end training & inference example (--mock supported)
│   └── tools/
│       ├── generate_timelapses.py     # Batch ffmpeg MP4/GIF/grid timelapse builder
│       ├── inputcase_generator.py     # Thin CLI wrapper over visualization.geometry_editor
│       └── generate_architecture_diagrams.py # Generates CorrectionFactor conceptual plots/GIF
├── notebooks/                         # Tutorial Jupyter notebooks
├── tests/
│   ├── control_parameters_predictor/test_predictor.py
│   ├── geometry_engine/test_geometry_engine.py
│   ├── orchestrator/
│   │   ├── test_orchestrator.py
│   │   └── test_orchestrator_integration.py
│   ├── physics_coefficient_engine/
│   │   ├── references/                # Gold-standard Fluidchen benchmarks (C1, C2)
│   │   └── test_physics_coefficient_engine.py
│   ├── pipelines/test_pipeline.py     # Marked @pytest.mark.cfd
│   ├── simulation_engine/test_simulation_engine.py
│   └── weights_optimizer/test_weights_optimizer.py
├── studies/                           # Training study outputs: weights, plots, configs (gitignored except .gitkeep)
├── data/
│   ├── Fluidchen/Example/             # Reference cases (ChannelWithObstacle_C1, C2)
│   └── cases/
│       ├── training_default.json      # Standard 4-case training geometry inputs
│       └── inference_benchmark.json   # 10-case zero-shot inference benchmark inputs
└── docs/
    ├── architecture/
    │   ├── UMLdiagrams/               # Mermaid class_diagram.md, sequence_diagram.md
    │   ├── control_parameters_predictor/
    │   ├── geometry_engine/
    │   ├── physics_coefficient_engine/
    │   ├── simulation_engine/
    │   ├── weights_optimizer/
    │   └── orchestrator.md
    ├── coding_rules/                  # Python, Git, and Testing rules (authoritative guidelines)
    └── project_planning/              # Design plans
```

---

## 3. Architecture & Core Module Contracts

The pipeline follows **Dependency Injection (DI)**: `OptimizationOrchestrator` receives pre-built `predictor`, `simulation_engine`, `physics_engine`, and `optimizer` instances. `SimulationEngine` likewise receives `solver`, `workspace_manager`, and `progress_printer` strategies.

### 3.1. Orchestrator (`src/aerodynamic_optimizer/orchestrator/`)
* **`OptimizationOrchestrator`** (`orchestrator.py`):
  * Enforces reproducibility on init and `train()` (`random`, `numpy`, `torch`, `torch.cuda` seeded with `self.seed`).
  * Discovers the simulation template (`*.cfg` or `*.dat`) in `study_dir/simulation/`, then `study_dir/`, then `workspace_base/`, and parses `self.domain_bounds` (`DomainBounds`).
  * Holds a single injected stateless `self.geometry_engine` (`GeometryEngine`) and `self.monitor` (`BaseTrainingMonitor`), pushing read-only `TrainingSnapshot` updates unidirectionally.
  * Sole owner of `predictor.set_weights_vector(best_weights)` and `predictor.save_weights()` checkpointing at the end of each generation.
  * **`PENALTY_SCORE = 100.0`**: Applied on simulation failure or $C_d$ extraction failure. Keep aligned with `CMAESOptimizer.penalty_score` and `PhysicsCoefficientEngine.penalty_score`.
  * **Workspace reuse**: Training reuses fixed directories `workspace_base/run_0 .. run_{M-1}`. Inference runs in `workspace_base/inference/run_0`.
* **`RichTUIMonitor`** (`tui.py`, alias `RichTUIPrinter`): Implements `BaseTrainingMonitor` without holding any reference to `OptimizationOrchestrator`; renders live Rich panels solely from pushed `TrainingSnapshot` updates.

### 3.2. Control Parameters Predictor (`src/aerodynamic_optimizer/control_parameters_predictor/`)
* **`ControlParametersPredictor(torch.nn.Module)`** (`predictor.py`):
  * Configurable GNN + MLP loaded from `study_dir/config.yaml` (or `DEFAULT_CONFIG`).
  * `mode="learning"` allows weight updates/checkpoints; `mode="execution"` freezes parameters (`eval()`, `requires_grad=False`) and raises `PermissionError` on weight mutation or saving.
  * **Graph encoding (`prepare_graph_input`)**: Scales `(payload_coords, constraint_coords, boundary_coords)` by tunnel height and constructs a 12-node, 40-directed-edge PyG graph.
  * **Alias**: `predictedValues()` wraps `predicted_values()` and accepts `geometry_id` or `geometryID`.
* **`CorrectionFactorToRadiusRangePredictor`** (`correction_factor_predictor.py`):
  * Replaces trailing `ReLU` with `Sigmoid` and delegates ray-cast bounds $[r_{\min,i}, r_{\max,i}]$ to `GeometryEngine.compute_radial_bounds()`.

### 3.3. Geometry Engine (`src/aerodynamic_optimizer/geometry_engine/geometry_engine.py`)
* Operates in **stateless service mode** (`GeometryEngine(num_nodes=..., domain_bounds=...)` with `compute_radial_bounds()` and `build_fairing() -> GeometryResult`) as well as legacy per-case `.pgm`/array mode (`generate_geometry()`).
* Enforces payload centroid inside `domain_mask`, ray-cast `r_max` with `0.8`-cell margin, Cardinal spline + `2x2` dilation, Boolean `OR` with `payload_mask`, and Boolean `AND` with `domain_mask`.

### 3.4. Simulation Engine & Solvers (`src/aerodynamic_optimizer/simulation_engine/`)
* **`BaseSimulationSolver`** (`interfaces.py`): Declares `build_solver`, `run_simulation`, `parse_domain_bounds`, `prepare_case`, `get_progress`, `get_output_dir`, `get_case_file_pattern`, `has_valid_output`, `get_input_patterns`, and `read_results(...) -> SimulationOutput`.
* **`SimulationEngine`** (`simulation_engine.py`): Uses `solver.get_case_file_pattern()` (`*.dat` or `*.cfg`), `BaseWorkspaceManager`, `BaseTrainingMonitor`, and `ProcessPoolExecutor` (solvers must remain module-level picklable). `get_solver_for_study(study_dir)` selects `SU2Solver` or `FluidchenSolver`.
* **`LocalWorkspaceManager`** (`workspace.py`, implements `BaseWorkspaceManager`): Verifies SHA-256 hash of `input_patterns` and delegates output validation to `solver.has_valid_output(workspace_dir, case_file)`.
* **`FluidchenSolver`** (`solvers/fluidchen_solver.py`): Defaults to `FLUIDCHEN_BUILD_DIR` / `FLUIDCHEN_SOURCE_DIR` under `external/fluidchen_cpp`; parses steady-state VTK snapshots into `SimulationOutput(flow_frames=...)`.
* **`SU2Solver`** (`solvers/su2_solver.py`): Defaults local download target to `external/su2_bin`; parses `history.csv` steady-state tail into `SimulationOutput(cd_series=...)`.

### 3.5. Physics Coefficient Engine (`src/aerodynamic_optimizer/physics_coefficient_engine/physics_coefficient_engine.py`)
* **`PhysicsCoefficientEngine`**: Solver-agnostic drag calculator consuming `SimulationOutput` via `compute_cd()` (supports both `cd_series` and `flow_frames` with dynamic projected area or constant `ref_area`).
* **`get_physics_engine_for_study(study_dir, evaluator_type, ref_area)`**: Auto-selects `SU2Solver` or `FluidchenSolver` and configures `ref_area`.

### 3.6. Weights Optimizer (`src/aerodynamic_optimizer/weights_optimizer/cmaes_loop.py`)
* **`CMAESOptimizer`**: Pure-NumPy Ask-Evaluate-Tell loop over 1D `x0` vectors with `NaN`/`Inf` penalty trapping, completely decoupled from PyTorch (checkpointing owned by caller via `generation_callback`).

---

## 4. Setup, Build & CLI Commands

Run all CLI commands from the **repository root**.

```bash
# 1. Submodule & local Python 3.12 virtual environment
git submodule update --init --recursive
# Create .venv (Python 3.10–3.12) and install editable package + dev tools:
.venv/bin/pip install -e ".[dev]"

# 2. Primary CLI workflows
.venv/bin/python scripts/train.py weight_study_1 --create-standard
.venv/bin/python scripts/train.py weight_study_1 --generations 50 --popsize 16
.venv/bin/python scripts/infer.py weight_study_1 --interactive
.venv/bin/python scripts/infer.py weight_study_1 1
.venv/bin/python scripts/studies/run_scale_study.py --epsilon 5 --multiplier 1 --control-points 6
.venv/bin/python scripts/tools/inputcase_generator.py --mode visualize --json-path data/cases/inference_benchmark.json
.venv/bin/python scripts/tools/generate_timelapses.py
```

---

## 5. Testing & Validation

```bash
# Fast unit & mocked integration tests (default)
.venv/bin/python -m pytest -m "not cfd" -v

# Full real-CFD pipeline tests (requires Fluidchen build)
.venv/bin/python -m pytest -m cfd -v
```

* Tests live exclusively under `tests/`, import `aerodynamic_optimizer.*` via `pyproject.toml` (`pythonpath = ["src"]`), and isolate temporary files via `tempfile` / `tmp_path` without clobbering `tmp/run_workspaces/`.
* Tutorial notebooks live under `notebooks/`.

---

## 6. Coding, Git & Submodule Rules

* **Style**: PEP 8, 88-character line length (`ruff` configured in `pyproject.toml`), NumPy-style docstrings, explicit type hints.
* **Commits**: Conventional Commits (`<type>(<scope>): <description>`).
* **Submodule Hygiene**: `external/fluidchen_cpp` tracks `ws2`. Never edit or commit solver source changes inside `external/fluidchen_cpp` from the parent repository.
* **Gitignored paths**: `studies/*`, `tmp/*`, `external/su2_bin/`, `external/fluidchen_cpp/build/`, `simulation_results/`, `inference/`, `tests/orchestrator/test_results/`, `venv/`, `.venv/`, `custom_geometries.json`.
