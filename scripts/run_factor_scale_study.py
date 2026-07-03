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
    FluidchenSolver,
    LocalWorkspaceManager,
    SimulationEngine,
)
from src.aerodynamic_optimizer.physics_coefficient_engine.PhysicsCoefficientEngine import (
    PhysicsCoefficientEngine,
    CustomASCIIParser,
    DragCoefficientEvaluator,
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

def initialize_study_directory(study_path: Path):
    """Replicates the --create-standard behavior but with exactly one input case."""
    print(f"[INIT] Initializing training study structure at: {study_path}")
    study_path.mkdir(parents=True, exist_ok=True)
    (study_path / "simulation").mkdir(parents=True, exist_ok=True)
    (study_path / "geometry").mkdir(parents=True, exist_ok=True)
    (study_path / "weights").mkdir(parents=True, exist_ok=True)
    (study_path / "plots").mkdir(parents=True, exist_ok=True)
    
    geom_plots_path = study_path / "plots" / "geometry"
    if geom_plots_path.exists():
        shutil.rmtree(geom_plots_path)
    geom_plots_path.mkdir(parents=True, exist_ok=True)

    # 1. Copy ChannelWithObstacle.dat template
    source_dat = Path("data/Fluidchen/Example/ChannelWithObstacle_C1/input/ChannelWithObstacle.dat")
    if not source_dat.exists():
        print(f"Error: Source template .dat file not found at {source_dat}")
        sys.exit(1)
    shutil.copy2(source_dat, study_path / "simulation" / "ChannelWithObstacle.dat")
    print(f"  -> Copied dat template to simulation/ChannelWithObstacle.dat")

    # 2. Write config.yaml (6-node GNN brain architecture)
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
                "output_features": 6  # 6 control points (fixed angles)
            }
        }
    }
    with open(study_path / "config.yaml", "w") as f:
        yaml.safe_dump(gnn_config, f)
    print("  -> Created config.yaml with 6 output features")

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
    print("=== Launching Factor-Based Scale Study on sigma0 ===")
    
    workspace_base_dir = Path("tmp/run_workspaces").resolve()
    os.makedirs(workspace_base_dir, exist_ok=True)
    
    for i in [5]:
        study_name = f"weight_study_factor_sigma0{i}"
        sigma = round(0.1 * i, 1)
        study_path = Path("data/DeepLearning") / study_name
        
        print(f"\n==============================================")
        print(f"[STUDY] Setting up {study_name}...")
        
        # Replicate --create-standard but with 1 case
        initialize_study_directory(study_path)
        
        # Parse configurations
        config_yaml_path = study_path / "config.yaml"
        with open(config_yaml_path, "r") as f:
            config = yaml.safe_load(f)
        num_nodes = config["architecture"]["mlp"]["output_features"]
        
        simulation_dir = study_path / "simulation"
        template_dat = list(simulation_dir.glob("*.dat"))[0]
        domain_bounds = parse_domain_bounds(template_dat)
        
        geometries_json_path = study_path / "geometry" / "geometries.json"
        with open(geometries_json_path, "r", encoding="utf-8") as f:
            geometries_data = json.load(f)
        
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
        popsize = int(4 + np.floor(3 * np.log(N_weights)))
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
        solver = FluidchenSolver(
            build_path=Path("src/fluidchen_cpp/build"), 
            source_path=Path("src/fluidchen_cpp")
        )
        workspace_mgr = LocalWorkspaceManager(sync_filename="sync_status.json")
        progress_printer = RichTUIPrinter(None)
        
        simulation_engine = SimulationEngine(
            solver=solver, 
            workspace_manager=workspace_mgr,
            progress_printer=progress_printer,
            base_path=workspace_base_dir,
            max_workers=os.cpu_count() or 16
        )
        
        # Initialize Grader (Physics Coefficient Engine)
        parser = CustomASCIIParser()
        evaluator = DragCoefficientEvaluator()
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
        epochs = 5
        print(f"[STUDY] Training {study_name} for {epochs} generations with sigma0={sigma}...")
        orchestrator.train(
            max_generations=epochs,
            popsize=popsize,
            sigma0=sigma
        )
        print(f"[SUCCESS] Completed training for {study_name}!")

if __name__ == "__main__":
    main()
