#!/usr/bin/env python
"""Self-contained quickstart example for DL-SimShapeOptimizer.

Demonstrates how to wire the full Dependency Injection pipeline in Python:
    1. Define hardcoded 2-case training polygons and 1 unseen inference case.
    2. Initialize a study folder (``studies/example_quickstart``).
    3. Assemble Predictor, CMA-ES Optimizer, SimulationEngine, and PhysicsEngine.
    4. Run Phase A (off-line GNN neuroevolution training).
    5. Run Phase B (zero-shot inference + CFD validation).

Usage:
    # Full run using the real C++ Fluidchen solver:
    python scripts/examples/quickstart.py

    # Fast dry-run with mocked CFD solver (no C++ build required):
    python scripts/examples/quickstart.py --mock
"""

import argparse
import os
import shutil
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from aerodynamic_optimizer.control_parameters_predictor import (
    CorrectionFactorToRadiusRangePredictor,
)
from aerodynamic_optimizer.orchestrator import OptimizationOrchestrator
from aerodynamic_optimizer.paths import (
    DEFAULT_DAT_TEMPLATE,
    FLUIDCHEN_BUILD_DIR,
    FLUIDCHEN_SOURCE_DIR,
    PROJECT_ROOT,
    STUDIES_DIR,
)
from aerodynamic_optimizer.physics_coefficient_engine import PhysicsCoefficientEngine
from aerodynamic_optimizer.simulation_engine import (
    ConsoleMonitor,
    FluidchenSolver,
    LocalWorkspaceManager,
    SimulationEngine,
)
from aerodynamic_optimizer.weights_optimizer import CMAESOptimizer

# ---------------------------------------------------------------------------
# 1. Hardcoded Geometry Inputs (physical units in metres)
# ---------------------------------------------------------------------------
# Vertex convention for all 4-point polygons:
#   [[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]]
#   (counter-clockwise: bottom-left, bottom-right, top-right, top-left).
#
# Wind-tunnel outer domain boundary: [0, 10]m x [0, 2]m
BOUNDARY_COORDS = np.array(
    [[0.0, 0.0], [10.0, 0.0], [10.0, 2.0], [0.0, 2.0]],
    dtype=float,
)

# Phase A: Two hardcoded training cases.
# Each tuple is (payload_coords, constraint_coords, boundary_coords):
#   1st array -> Solid payload polygon (must be 100% enclosed by the fairing via OR).
#   2nd array -> Packaging constraint box (hard outer bound clipped via AND).
#   3rd array -> Wind-tunnel boundary (used by the GNN for dimensionless scaling).
TRAINING_DATASET = [
    (
        # Case 1 - 1st square (Payload): 0.4m x 0.4m centered at (x=3.0, y=1.0)
        np.array([[2.8, 0.8], [3.2, 0.8], [3.2, 1.2], [2.8, 1.2]], dtype=float),
        # Case 1 - 2nd rectangle (Constraint box): 4.0m x 1.4m around the payload
        np.array([[1.5, 0.3], [5.5, 0.3], [5.5, 1.7], [1.5, 1.7]], dtype=float),
        # Case 1 - 3rd polygon (Tunnel boundary)
        BOUNDARY_COORDS,
    ),
    (
        # Case 2 - 1st rectangle (Payload): 0.4m x 0.2m centered at (x=5.0, y=1.0)
        np.array([[4.8, 0.9], [5.2, 0.9], [5.2, 1.1], [4.8, 1.1]], dtype=float),
        # Case 2 - 2nd rectangle (Constraint box): 3.0m x 1.2m around the payload
        np.array([[3.5, 0.4], [6.5, 0.4], [6.5, 1.6], [3.5, 1.6]], dtype=float),
        # Case 2 - 3rd polygon (Tunnel boundary)
        BOUNDARY_COORDS,
    ),
]

# Phase B: One unseen geometry for zero-shot inference
# 1st rectangle (Unseen payload): 0.6m x 0.3m centered at (x=4.0, y=1.0)
UNSEEN_PAYLOAD = np.array(
    [[3.7, 0.85], [4.3, 0.85], [4.3, 1.15], [3.7, 1.15]],
    dtype=float,
)
# 2nd rectangle (Unseen constraint box): 4.0m x 1.3m around the unseen payload
UNSEEN_CONSTRAINT = np.array(
    [[2.5, 0.35], [6.5, 0.35], [6.5, 1.65], [2.5, 1.65]],
    dtype=float,
)

NUM_CONTROL_NODES = 6


def prepare_example_study(study_dir: Path) -> None:
    """Create a clean study directory with config.yaml and Fluidchen .dat template."""
    if study_dir.exists():
        shutil.rmtree(study_dir)
    (study_dir / "simulation").mkdir(parents=True, exist_ok=True)
    (study_dir / "geometry").mkdir(parents=True, exist_ok=True)
    (study_dir / "weights").mkdir(parents=True, exist_ok=True)

    shutil.copy2(
        DEFAULT_DAT_TEMPLATE,
        study_dir / "simulation" / "ChannelWithObstacle.dat",
    )

    gnn_config = {
        "architecture": {
            "gnn": {
                "conv_type": "GCNConv",
                "input_features": 3,
                "hidden_channels": [16, 32],
                "dropout": 0.0,
                "pooling": "global_mean_pool",
            },
            "mlp": {
                "hidden_channels": [16],
                "activation": "ReLU",
                "output_features": NUM_CONTROL_NODES,
            },
        }
    }
    with open(study_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(gnn_config, f)


def run_quickstart(use_mock: bool = False) -> None:
    """Build all DI components, run 2-generation training, and run inference."""
    study_dir = STUDIES_DIR / "example_quickstart"
    workspace_dir = PROJECT_ROOT / "tmp" / "example_quickstart"
    output_pgm = study_dir / "plots" / "inference" / "predicted_fairing.pgm"

    if workspace_dir.exists():
        shutil.rmtree(workspace_dir)
    workspace_dir.mkdir(parents=True, exist_ok=True)

    prepare_example_study(study_dir)

    # 2. Instantiate GNN Predictor (in learning mode)
    predictor = CorrectionFactorToRadiusRangePredictor(
        weights_path=str(study_dir),
        mode="learning",
    )

    # 3. Instantiate CMA-ES Weights Optimizer (pure NumPy, decoupled from PyTorch)
    optimizer = CMAESOptimizer(
        x0=predictor.get_weights_vector(),
        sigma0=0.2,
        popsize=4,
        penalty_score=100.0,
        seed=42,
    )

    # 4. Instantiate Simulation Engine (Fluidchen CFD solver)
    solver = FluidchenSolver(
        build_path=FLUIDCHEN_BUILD_DIR,
        source_path=FLUIDCHEN_SOURCE_DIR,
    )
    monitor = ConsoleMonitor()
    simulation_engine = SimulationEngine(
        solver=solver,
        workspace_manager=LocalWorkspaceManager(
            sync_filename="sync_status.json",
            input_patterns=solver.get_input_patterns(),
        ),
        monitor=monitor,
        base_path=workspace_dir,
        max_workers=os.cpu_count() or 2,
    )

    # 5. Instantiate Physics Coefficient Engine (VTK pressure drag integration)
    physics_engine = PhysicsCoefficientEngine(solver=solver)

    # 6. Assemble Orchestrator via Dependency Injection
    orchestrator = OptimizationOrchestrator(
        study_dir=str(study_dir),
        training_dataset=TRAINING_DATASET,
        predictor=predictor,
        simulation_engine=simulation_engine,
        physics_engine=physics_engine,
        optimizer=optimizer,
        num_nodes=NUM_CONTROL_NODES,
        seed=42,
    )

    with ExitStack() as stack:
        if use_mock:
            print("[QUICKSTART] --mock enabled: mocking CFD solver and Cd evaluation.")
            inference_run_dir = str((workspace_dir / "inference" / "run_0").resolve())

            def fake_run_all_simulations():
                statuses = {str(d): "success" for d in sorted(workspace_dir.glob("run_*"))}
                statuses[inference_run_dir] = "success"
                return statuses

            stack.enter_context(
                patch.object(
                    SimulationEngine,
                    "run_all_simulations",
                    side_effect=fake_run_all_simulations,
                )
            )
            stack.enter_context(
                patch.object(physics_engine, "calculate_coefficient", return_value=0.35)
            )

        # Phase A: Off-line Training
        print("\n=== Phase A: Training (2 generations, popsize=4) ===")
        orchestrator.train(max_generations=2, popsize=4, sigma0=0.2)

        # Phase B: Zero-Shot Inference
        print("\n=== Phase B: Zero-Shot Inference ===")
        result = orchestrator.infer(
            unseen_payload_coords=UNSEEN_PAYLOAD,
            unseen_constraint_coords=UNSEEN_CONSTRAINT,
            unseen_boundary_coords=BOUNDARY_COORDS,
            output_pgm_path=str(output_pgm),
        )

    print("\n=== Quickstart Complete ===")
    print(f"Predicted radii : {np.round(result['radii'], 3).tolist()}")
    print(f"Validation Cd   : {result['drag_coefficient']:.6f}")
    print(f"Saved fairing   : {result['pgm_path']}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hardcoded quickstart example for GNN training and zero-shot inference."
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Mock CFD execution and Cd evaluation for a fast dry-run.",
    )
    args = parser.parse_args()
    run_quickstart(use_mock=args.mock)


if __name__ == "__main__":
    main()
