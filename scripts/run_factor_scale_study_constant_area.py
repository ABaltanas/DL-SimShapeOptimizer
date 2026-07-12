#!/usr/bin/env python
import os
import sys
import json
import shutil
import numpy as np
import yaml
from pathlib import Path

# Ensure project root is in path
sys.path.insert(0, os.getcwd())

from src.aerodynamic_optimizer.orchestrator import OptimizationOrchestrator, RichTUIPrinter
from src.aerodynamic_optimizer.control_parameters_predictor.CorrectionFactorToRadiusRangePredictor import CorrectionFactorToRadiusRangePredictor
from src.aerodynamic_optimizer.simulation_engine.SimulationEngine import (
    LocalWorkspaceManager,
    SimulationEngine,
    get_solver_for_study,
)
from src.aerodynamic_optimizer.physics_coefficient_engine.PhysicsCoefficientEngine import (
    PhysicsCoefficientEngine,
    CustomASCIIParser,
    ConstantAreaDragCoefficientEvaluator,
)
from src.aerodynamic_optimizer.weights_optimizer.cmaes_loop import CMAESOptimizer

def parse_domain_bounds(dat_path):
    bounds = {}
    with open(dat_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                key = parts[0].strip().replace(":", "")
                val = parts[1].strip()
                if key in {"xlength", "ylength"}:
                    bounds[key] = float(val)
                elif key in {"imax", "jmax"}:
                    bounds[key] = int(val)
    required = {"xlength", "ylength", "imax", "jmax"}
    missing = required - set(bounds.keys())
    if missing:
        raise ValueError(f"Template .dat file {dat_path} is missing required parameters: {missing}")
    return bounds

def initialize_study_directory(study_path: Path, num_nodes: int = 6, resume: bool = False):
    """Replicates the --create-standard behavior but with exactly one input case."""
    print(f"[INIT] Initializing training study structure at: {study_path}")
    study_path.mkdir(parents=True, exist_ok=True)
    (study_path / "simulation").mkdir(parents=True, exist_ok=True)
    (study_path / "geometry").mkdir(parents=True, exist_ok=True)
    
    # Clean old weights and plots to ensure a fresh, clean start (unless resuming)
    weights_path = study_path / "weights"
    if not resume:
        if weights_path.exists():
            shutil.rmtree(weights_path)
        weights_path.mkdir(parents=True, exist_ok=True)
    else:
        weights_path.mkdir(parents=True, exist_ok=True)

    plots_path = study_path / "plots"
    if not resume:
        if plots_path.exists():
            shutil.rmtree(plots_path)
        plots_path.mkdir(parents=True, exist_ok=True)
        geom_plots_path = plots_path / "geometry"
        geom_plots_path.mkdir(parents=True, exist_ok=True)
    else:
        plots_path.mkdir(parents=True, exist_ok=True)

    # 1. Copy ChannelWithObstacle.dat template
    source_dat = Path("data/Fluidchen/Example/ChannelWithObstacle_C1/input/ChannelWithObstacle.dat")
    if not source_dat.exists():
        print(f"Error: Source template .dat file not found at {source_dat}")
        sys.exit(1)
    shutil.copy2(source_dat, study_path / "simulation" / "ChannelWithObstacle.dat")
    print(f"  -> Copied dat template to simulation/ChannelWithObstacle.dat")

    # 2. Write config.yaml (GNN brain architecture)
    gnn_config = {
        "architecture": {
            "gnn": {
                "conv_type": "GCNConv",
                "input_features": 3,
                "hidden_channels": [16, 32],
                "dropout": 0.0,
                "pooling": "global_mean_pool"
            },
            "mlp": {
                "hidden_channels": [16],
                "activation": "ReLU",
                "output_features": num_nodes  # control points (fixed angles)
            }
        }
    }
    with open(study_path / "config.yaml", "w") as f:
        yaml.safe_dump(gnn_config, f)
    print(f"  -> Created config.yaml with {num_nodes} output features")

    # 3. Create geometries.json with exactly 1 training case
    default_geom_data = [
        {
            "id": 1,
            "input": {
                "payload_coords": [[4.8, 0.9], [5.2, 0.9], [5.2, 1.1], [4.8, 1.1]],
                "constraint_coords": [[3.5, 0.4], [6.5, 0.4], [6.5, 1.6], [3.5, 1.6]],
                "boundary_coords": [[0.0, 0.0], [10.0, 0.0], [10.0, 2.0], [0.0, 2.0]]
            }
        }
    ]
    with open(study_path / "geometry" / "geometries.json", "w", encoding="utf-8") as f:
        json.dump(default_geom_data, f, indent=4)
    print("  -> Created geometry/geometries.json containing 1 training case")

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run Factor-Based Scale Study on sigma0 (Constant Area Version)")
    parser.add_argument("--epsilon", type=int, default=5, help="Epsilon parameter (factor for sigma0)")
    parser.add_argument("--multiplier", type=int, default=1, help="Candidate multiplier for population size")
    parser.add_argument("--control-points", type=int, default=6, help="Number of control points (GNN output nodes)")
    parser.add_argument("--workspace-dir", type=str, default="tmp/run_workspaces", help="Base directory for simulation workspaces")
    parser.add_argument("--study-name", type=str, default=None, help="Name of the study directory")
    parser.add_argument("--resume", action="store_true", help="Resume optimization from existing best_weights.pt")
    args = parser.parse_args()

    epsilon = args.epsilon
    multiplier = args.multiplier
    control_points = args.control_points
    
    workspace_base_dir = Path(args.workspace_dir).resolve()
    os.makedirs(workspace_base_dir, exist_ok=True)
    
    study_name = args.study_name
    if not study_name:
        study_name = f"constantArea_epsilonParam{epsilon}_candidateMultiplayer{multiplier}_controlPointsNumber{control_points}"
        
    study_path = Path("data/DeepLearning") / study_name
    sigma = round(0.1 * epsilon, 1)
    
    print(f"=== Launching Study (Constant Area): {study_name} ===")
    print(f"Workspace directory: {workspace_base_dir}")
    print(f"Sigma0: {sigma}")
    print(f"Candidate Multiplier: {multiplier}")
    print(f"Control Points: {control_points}")
    print(f"Resume: {args.resume}")
    print(f"==============================================")
    
    # Replicate --create-standard but with 1 case
    initialize_study_directory(study_path, num_nodes=control_points, resume=args.resume)
    
    # Parse configurations
    config_yaml_path = study_path / "config.yaml"
    with open(config_yaml_path, "r") as f:
        config = yaml.safe_load(f)
    num_nodes = config["architecture"]["mlp"]["output_features"]
    
    simulation_dir = study_path / "simulation"
    template_files = list(simulation_dir.glob("*.cfg")) + list(simulation_dir.glob("*.dat"))
    template_dat = template_files[0]
    
    solver = get_solver_for_study(study_path)
    domain_bounds = solver.parse_domain_bounds(template_dat)
    
    geometries_json_path = study_path / "geometry" / "geometries.json"
    with open(geometries_json_path, "r", encoding="utf-8") as f:
        geometries_data = json.load(f)
    
    # Calculate ref_area dynamically from the first geometry entry (payload height scaled by domain height)
    first_geom = geometries_data[0]["input"]
    payload_y = np.array([pt[1] for pt in first_geom["payload_coords"]])
    boundary_y = np.array([pt[1] for pt in first_geom["boundary_coords"]])
    payload_height = np.max(payload_y) - np.min(payload_y)
    domain_height = np.max(boundary_y) - np.min(boundary_y)
    ref_area = float(payload_height / domain_height)
    print(f"[STUDY] Calculated constant reference area: {ref_area:.4f} "
          f"(payload height: {payload_height:.2f}, domain height: {domain_height:.2f})")
    
    training_dataset = []
    for entry in geometries_data:
        payload = np.array(entry["input"]["payload_coords"])
        constraint = np.array(entry["input"]["constraint_coords"])
        boundary = np.array(entry["input"]["boundary_coords"])
        training_dataset.append((payload, constraint, boundary))
        
    # Instantiate GNN Brain (using the CorrectionFactorToRadiusRangePredictor subclass)
    print(f"[STUDY] Instantiating CorrectionFactorToRadiusRangePredictor for {study_name}...")
    predictor = CorrectionFactorToRadiusRangePredictor(
        weights_path=str(study_path),
        mode="learning",
    )
    
    # Calculate dynamic popsize: 4 + floor(3 * ln(N))
    N_weights = len(predictor.get_weights_vector())
    popsize = int(4 + np.floor(3 * np.log(N_weights))) * multiplier
    print(f"[STUDY] GNN weights dimension N: {N_weights} -> Calculated popsize: {popsize}")
    
    # Initialize Optimizer
    optimizer = CMAESOptimizer(
        predictor_model=predictor,
        sigma0=sigma,
        popsize=popsize,
        penalty_score=100.0,
        seed=42,
    )
    
    # Initialize Runner (Simulation Engine)
    workspace_mgr = LocalWorkspaceManager(
        sync_filename="sync_status.json",
        input_patterns=solver.get_input_patterns()
    )
    progress_printer = RichTUIPrinter(None)
    
    simulation_engine = SimulationEngine(
        solver=solver, 
        workspace_manager=workspace_mgr,
        progress_printer=progress_printer,
        base_path=workspace_base_dir,
        max_workers=os.cpu_count() or 16
    )
    
    # Initialize Grader (Physics Coefficient Engine with Constant Area Evaluator)
    parser = CustomASCIIParser()
    evaluator = ConstantAreaDragCoefficientEvaluator(ref_area=ref_area)
    physics_engine = PhysicsCoefficientEngine(parser, evaluator)
 
    # Instantiate Orchestrator using Instance Injection
    print(f"[STUDY] Instantiating Orchestrator for {study_name}...")
    orchestrator = OptimizationOrchestrator(
        study_dir=str(study_path),
        training_dataset=training_dataset,
        predictor=predictor,
        simulation_engine=simulation_engine,
        physics_engine=physics_engine,
        optimizer=optimizer,
        num_nodes=num_nodes,
        seed=42,
    )
    
    # Train for a few generations for the scale study
    epochs = 30
    print(f"[STUDY] Training {study_name} for {epochs} generations with sigma0={sigma}...")
    orchestrator.train(
        max_generations=epochs,
        popsize=popsize,
        sigma0=sigma
    )
    print(f"[SUCCESS] Completed training for {study_name}!")

if __name__ == "__main__":
    main()
