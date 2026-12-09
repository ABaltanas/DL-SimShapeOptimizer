#!/usr/bin/env python
"""Primary CLI for initializing, training, and resuming GNN neuroevolution studies."""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

from aerodynamic_optimizer.control_parameters_predictor import (
    ControlParametersPredictor,
    CorrectionFactorToRadiusRangePredictor,
)
from aerodynamic_optimizer.geometry_engine import GeometryEngine
from aerodynamic_optimizer.orchestrator import OptimizationOrchestrator, RichTUIMonitor
from aerodynamic_optimizer.paths import (
    DEFAULT_DAT_TEMPLATE,
    DEFAULT_TRAINING_CASES_PATH,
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


def create_standard_study(study_path: Path) -> None:
    """Initialize a standard 12-node, 4-case weight study directory."""
    print(f"[INIT] Creating standard training weight study structure at: {study_path}")
    study_path.mkdir(parents=True, exist_ok=True)
    (study_path / "simulation").mkdir(parents=True, exist_ok=True)
    (study_path / "geometry").mkdir(parents=True, exist_ok=True)
    (study_path / "weights").mkdir(parents=True, exist_ok=True)
    (study_path / "plots").mkdir(parents=True, exist_ok=True)

    geom_plots_path = study_path / "plots" / "geometry"
    if geom_plots_path.exists():
        shutil.rmtree(geom_plots_path)
    geom_plots_path.mkdir(parents=True, exist_ok=True)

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
                "output_features": 12,
            },
        }
    }
    with open(study_path / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(gnn_config, f)
    print("  -> Created config.yaml with 12 output features")

    if not DEFAULT_TRAINING_CASES_PATH.exists():
        print(f"Error: Default training cases not found at {DEFAULT_TRAINING_CASES_PATH}")
        sys.exit(1)
    shutil.copy2(
        DEFAULT_TRAINING_CASES_PATH,
        study_path / "geometry" / "geometries.json",
    )
    print(f"  -> Copied training cases to geometry/geometries.json")
    print(
        "[SUCCESS] Study folder initialized successfully. "
        "Run without --create-standard to start training."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run GNN neuroevolution training from a weight study folder."
    )
    parser.add_argument(
        "study_folder",
        type=str,
        help="Study folder name under studies/ or explicit directory path.",
    )
    parser.add_argument(
        "--create-standard",
        action="store_true",
        help=(
            "Initialize the weight study directory with standard GNN config, "
            ".dat template, and 4 input geometry cases."
        ),
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=50,
        help="Maximum CMA-ES generations (default: 50)",
    )
    parser.add_argument(
        "--popsize",
        type=int,
        default=16,
        help="Population size per generation (default: 16)",
    )
    parser.add_argument(
        "--workspace-dir",
        type=str,
        default=str(DEFAULT_WORKSPACE_DIR),
        help="Base directory for simulation workspaces (default: tmp/run_workspaces)",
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
    args = parser.parse_args()

    study_path = Path(args.study_folder)
    if not study_path.exists():
        study_path = STUDIES_DIR / args.study_folder

    if args.create_standard:
        create_standard_study(study_path)
        sys.exit(0)

    if not study_path.exists() or not study_path.is_dir():
        print(f"Error: Weight study directory not found: {args.study_folder}")
        print("Use --create-standard flag to initialize a new study directory.")
        sys.exit(1)

    study_path = study_path.resolve()
    print(f"Using weight study directory: {study_path}")

    config_yaml_path = study_path / "config.yaml"
    if not config_yaml_path.exists():
        print(f"Error: config.yaml not found at {config_yaml_path}")
        sys.exit(1)
    with open(config_yaml_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    try:
        num_nodes = config["architecture"]["mlp"]["output_features"]
    except KeyError:
        print(
            "Error: Could not extract output_features from config.yaml "
            "architecture mlp section."
        )
        sys.exit(1)

    simulation_dir = study_path / "simulation"
    template_files = list(simulation_dir.glob("*.cfg")) + list(
        simulation_dir.glob("*.dat")
    )
    if not template_files:
        print(f"Error: No template file (.cfg or .dat) found in {simulation_dir}")
        sys.exit(1)
    template_file = template_files[0]
    print(f"Using simulation template: {template_file}")

    solver = get_solver_for_study(study_path)
    try:
        domain_bounds = solver.parse_domain_bounds(template_file)
    except Exception as exc:
        print(f"Error parsing domain bounds from template: {exc}")
        sys.exit(1)
    print(f"Parsed domain bounds: {domain_bounds}")

    geometries_json_path = study_path / "geometry" / "geometries.json"
    if not geometries_json_path.exists():
        print(f"Error: geometries.json not found at {geometries_json_path}")
        sys.exit(1)
    try:
        with open(geometries_json_path, "r", encoding="utf-8") as f:
            geometries_data = json.load(f)
    except Exception as exc:
        print(f"Error reading geometries.json: {exc}")
        sys.exit(1)

    training_dataset = []
    for entry in geometries_data:
        try:
            payload = np.array(entry["input"]["payload_coords"])
            constraint = np.array(entry["input"]["constraint_coords"])
            boundary = np.array(entry["input"]["boundary_coords"])
            training_dataset.append((payload, constraint, boundary))
        except KeyError as exc:
            print(
                f"Warning: Skipping invalid geometry entry in JSON: missing key {exc}"
            )

    if not training_dataset:
        print("Error: No training geometries successfully parsed from geometries.json.")
        sys.exit(1)
    print(f"Loaded {len(training_dataset)} training geometry case(s).")

    workspace_base_dir = Path(args.workspace_dir).resolve()
    print(f"Using workspace directory: {workspace_base_dir}")

    geometry_engine = GeometryEngine(
        num_nodes=num_nodes,
        domain_bounds=domain_bounds,
    )

    if args.predictor == "correction_factor":
        print(
            "[INIT] Using CorrectionFactorToRadiusRangePredictor "
            "(CorrectionFactor2RadiusRange)..."
        )
        predictor = CorrectionFactorToRadiusRangePredictor(
            weights_path=str(study_path),
            mode="learning",
            geometry_engine=geometry_engine,
        )
    else:
        print("[INIT] Using ControlParametersPredictor (Standard)...")
        predictor = ControlParametersPredictor(
            weights_path=str(study_path),
            mode="learning",
        )

    optimizer = CMAESOptimizer(
        x0=predictor.get_weights_vector(),
        sigma0=0.1,
        popsize=args.popsize,
        penalty_score=100.0,
        seed=42,
    )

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

    ref_area = None
    if args.evaluator == "constant_area":
        first_input = geometries_data[0]["input"]
        payload_y = [pt[1] for pt in first_input["payload_coords"]]
        boundary_y = [pt[1] for pt in first_input["boundary_coords"]]
        ref_area = float((max(payload_y) - min(payload_y)) / (max(boundary_y) - min(boundary_y)))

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
        geometry_engine=geometry_engine,
        monitor=monitor,
    )

    print(
        f"Starting GNN Neuroevolution training "
        f"(Generations: {args.generations}, Popsize: {args.popsize})..."
    )
    orchestrator.train(max_generations=args.generations, popsize=args.popsize)
    print("\n=== Training Completed ===")
    print(f"Optimized GNN weights saved to: {study_path / 'weights'}")


if __name__ == "__main__":
    main()
