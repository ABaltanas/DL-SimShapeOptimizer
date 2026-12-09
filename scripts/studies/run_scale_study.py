#!/usr/bin/env python
"""Unified hyperparameter scale study runner for sigma0, popsize, and control nodes."""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

from aerodynamic_optimizer.control_parameters_predictor import (
    ControlParametersPredictor,
    CorrectionFactorToRadiusRangePredictor,
)
from aerodynamic_optimizer.orchestrator import OptimizationOrchestrator, RichTUIMonitor
from aerodynamic_optimizer.paths import (
    DEFAULT_DAT_TEMPLATE,
    DEFAULT_WORKSPACE_DIR,
    STUDIES_DIR,
)
from aerodynamic_optimizer.physics_coefficient_engine import get_physics_engine_for_study
from aerodynamic_optimizer.simulation_engine import (
    LocalWorkspaceManager,
    SimulationEngine,
    get_solver_for_study,
)
from aerodynamic_optimizer.weights_optimizer import CMAESOptimizer


def initialize_study_directory(
    study_path: Path,
    num_nodes: int = 6,
    resume: bool = False,
) -> None:
    """Initialize a single-case scale study directory with template and config."""
    print(f"[INIT] Initializing training study structure at: {study_path}")
    study_path.mkdir(parents=True, exist_ok=True)
    (study_path / "simulation").mkdir(parents=True, exist_ok=True)
    (study_path / "geometry").mkdir(parents=True, exist_ok=True)

    weights_path = study_path / "weights"
    if not resume and weights_path.exists():
        shutil.rmtree(weights_path)
    weights_path.mkdir(parents=True, exist_ok=True)

    plots_path = study_path / "plots"
    if not resume and plots_path.exists():
        shutil.rmtree(plots_path)
    plots_path.mkdir(parents=True, exist_ok=True)
    (plots_path / "geometry").mkdir(parents=True, exist_ok=True)

    if not DEFAULT_DAT_TEMPLATE.exists():
        print(f"Error: Source template .dat file not found at {DEFAULT_DAT_TEMPLATE}")
        sys.exit(1)
    shutil.copy2(
        DEFAULT_DAT_TEMPLATE,
        study_path / "simulation" / "ChannelWithObstacle.dat",
    )
    print("  -> Copied dat template to simulation/ChannelWithObstacle.dat")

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
                "output_features": num_nodes,
            },
        }
    }
    with open(study_path / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(gnn_config, f)
    print(f"  -> Created config.yaml with {num_nodes} output features")

    default_geom_data = [
        {
            "id": 1,
            "input": {
                "payload_coords": [[4.8, 0.9], [5.2, 0.9], [5.2, 1.1], [4.8, 1.1]],
                "constraint_coords": [[3.5, 0.4], [6.5, 0.4], [6.5, 1.6], [3.5, 1.6]],
                "boundary_coords": [[0.0, 0.0], [10.0, 0.0], [10.0, 2.0], [0.0, 2.0]],
            },
        }
    ]
    with open(study_path / "geometry" / "geometries.json", "w", encoding="utf-8") as f:
        json.dump(default_geom_data, f, indent=4)
    print("  -> Created geometry/geometries.json containing 1 training case")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run hyperparameter scale study on sigma0, popsize, and control nodes."
    )
    parser.add_argument(
        "--predictor",
        type=str,
        default="correction_factor",
        choices=["control_parameters", "correction_factor"],
        help="Predictor architecture (default: 'correction_factor')",
    )
    parser.add_argument(
        "--evaluator",
        type=str,
        default="variable_area",
        choices=["variable_area", "constant_area"],
        help="Drag coefficient evaluator strategy (default: 'variable_area')",
    )
    parser.add_argument(
        "--epsilon",
        type=int,
        default=5,
        help="Epsilon parameter (sigma0 = 0.1 * epsilon, default: 5)",
    )
    parser.add_argument(
        "--multiplier",
        type=int,
        default=1,
        help="Candidate multiplier for population size (default: 1)",
    )
    parser.add_argument(
        "--control-points",
        type=int,
        default=6,
        help="Number of control points / GNN output nodes (default: 6)",
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=30,
        help="Maximum CMA-ES generations (default: 30)",
    )
    parser.add_argument(
        "--workspace-dir",
        type=str,
        default=str(DEFAULT_WORKSPACE_DIR),
        help="Base directory for simulation workspaces (default: tmp/run_workspaces)",
    )
    parser.add_argument(
        "--study-name",
        type=str,
        default=None,
        help="Custom study directory name under studies/",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume optimization from existing best_weights.pt",
    )
    args = parser.parse_args()

    workspace_base_dir = Path(args.workspace_dir).resolve()
    workspace_base_dir.mkdir(parents=True, exist_ok=True)

    prefix = "constantArea_" if args.evaluator == "constant_area" else ""
    study_name = args.study_name or (
        f"{prefix}epsilonParam{args.epsilon}"
        f"_candidateMultiplayer{args.multiplier}"
        f"_controlPointsNumber{args.control_points}"
    )

    study_path = STUDIES_DIR / study_name
    sigma = round(0.1 * args.epsilon, 1)

    print(f"=== Launching Scale Study: {study_name} ===")
    print(f"Predictor: {args.predictor} | Evaluator: {args.evaluator}")
    print(f"Workspace directory: {workspace_base_dir}")
    print(f"Sigma0: {sigma} | Multiplier: {args.multiplier} | Nodes: {args.control_points}")
    print(f"Resume: {args.resume}")
    print("==============================================")

    initialize_study_directory(
        study_path, num_nodes=args.control_points, resume=args.resume
    )

    with open(study_path / "config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    num_nodes = config["architecture"]["mlp"]["output_features"]

    with open(study_path / "geometry" / "geometries.json", "r", encoding="utf-8") as f:
        geometries_data = json.load(f)

    ref_area: Optional[float] = None
    if args.evaluator == "constant_area":
        first_geom = geometries_data[0]["input"]
        payload_y = np.array([pt[1] for pt in first_geom["payload_coords"]])
        boundary_y = np.array([pt[1] for pt in first_geom["boundary_coords"]])
        payload_height = np.max(payload_y) - np.min(payload_y)
        domain_height = np.max(boundary_y) - np.min(boundary_y)
        ref_area = float(payload_height / domain_height)
        print(f"[STUDY] Calculated constant reference area: {ref_area:.4f}")

    training_dataset = [
        (
            np.array(entry["input"]["payload_coords"]),
            np.array(entry["input"]["constraint_coords"]),
            np.array(entry["input"]["boundary_coords"]),
        )
        for entry in geometries_data
    ]

    if args.predictor == "correction_factor":
        predictor = CorrectionFactorToRadiusRangePredictor(
            weights_path=str(study_path),
            mode="learning",
        )
    else:
        predictor = ControlParametersPredictor(
            weights_path=str(study_path),
            mode="learning",
        )

    n_weights = len(predictor.get_weights_vector())
    popsize = int(4 + np.floor(3 * np.log(n_weights))) * args.multiplier
    print(f"[STUDY] GNN weights dimension N: {n_weights} -> popsize: {popsize}")

    optimizer = CMAESOptimizer(
        x0=predictor.get_weights_vector(),
        sigma0=sigma,
        popsize=popsize,
        penalty_score=100.0,
        seed=42,
    )

    solver = get_solver_for_study(study_path)
    workspace_mgr = LocalWorkspaceManager(
        sync_filename="sync_status.json",
        input_patterns=solver.get_input_patterns(),
    )
    monitor = RichTUIMonitor()
    simulation_engine = SimulationEngine(
        solver=solver,
        workspace_manager=workspace_mgr,
        monitor=monitor,
        base_path=workspace_base_dir,
        max_workers=os.cpu_count() or 16,
    )

    physics_engine = get_physics_engine_for_study(
        study_path,
        evaluator_type=args.evaluator,
        ref_area=ref_area,
    )

    orchestrator = OptimizationOrchestrator(
        study_dir=str(study_path),
        training_dataset=training_dataset,
        predictor=predictor,
        simulation_engine=simulation_engine,
        physics_engine=physics_engine,
        optimizer=optimizer,
        num_nodes=num_nodes,
        seed=42,
        monitor=monitor,
    )

    print(
        f"[STUDY] Training {study_name} for {args.generations} generations "
        f"with sigma0={sigma}..."
    )
    orchestrator.train(
        max_generations=args.generations,
        popsize=popsize,
        sigma0=sigma,
    )
    print(f"[SUCCESS] Completed training for {study_name}!")


if __name__ == "__main__":
    main()
