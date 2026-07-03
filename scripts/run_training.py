#!/usr/bin/env python
import os
import sys
import numpy as np
import yaml
import shutil
from pathlib import Path

# Ensure project root is in path
sys.path.insert(0, os.getcwd())

from src.aerodynamic_optimizer.control_parameters_predictor.ControlParametersPredictor import ControlParametersPredictor
from src.aerodynamic_optimizer.simulation_engine.SimulationEngine import (
    FluidchenSolver,
    LocalWorkspaceManager,
    SimulationEngine,
)
from src.aerodynamic_optimizer.orchestrator import OptimizationOrchestrator, RichTUIPrinter
from src.aerodynamic_optimizer.physics_coefficient_engine.PhysicsCoefficientEngine import (
    PhysicsCoefficientEngine,
    CustomASCIIParser,
    DragCoefficientEvaluator,
)
from src.aerodynamic_optimizer.weights_optimizer.cmaes_loop import CMAESOptimizer

def main():
    print("=== Launching GNN Training Loop ===")
    
    # Common domain bounds and tunnel boundary coordinates
    domain_bounds = {"xlength": 10.0, "ylength": 2.0, "imax": 100, "jmax": 20}
    boundary_coords = np.array([
        [0.0, 0.0],
        [10.0, 0.0],
        [10.0, 2.0],
        [0.0, 2.0],
    ])

    # Case 1: Payload centered at x=3.0
    payload_coords_1 = np.array([
        [2.8, 0.8],
        [3.2, 0.8],
        [3.2, 1.2],
        [2.8, 1.2],
    ])
    constraint_coords_1 = np.array([
        [1.5, 0.3],
        [5.5, 0.3],
        [5.5, 1.7],
        [1.5, 1.7],
    ])

    # Case 2: Payload centered at x=5.0 (Shifted downstream)
    payload_coords_2 = np.array([
        [4.8, 0.9],
        [5.2, 0.9],
        [5.2, 1.1],
        [4.8, 1.1],
    ])
    constraint_coords_2 = np.array([
        [3.5, 0.4],
        [6.5, 0.4],
        [6.5, 1.6],
        [3.5, 1.6],
    ])

    training_dataset = [
        (payload_coords_1, constraint_coords_1, boundary_coords),
        (payload_coords_2, constraint_coords_2, boundary_coords)
    ]

    workspace_base_dir = "tmp/run_workspaces"
    study_dir = "data/DeepLearning/weight_study_1"

    os.makedirs(workspace_base_dir, exist_ok=True)
    os.makedirs(study_dir, exist_ok=True)

    # Write a config.yaml for a 12-node GNN brain architecture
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
                "output_features": 12
            }
        }
    }
    
    config_path = os.path.join(study_dir, "config.yaml")
    with open(config_path, "w") as f:
        yaml.safe_dump(gnn_config, f)

    template_dat = "data/Fluidchen/Example/ChannelWithObstacle_C1/input/ChannelWithObstacle.dat"
    
    # Ensure template dat is copied to study directory's simulation folder so it can be auto-located
    simulation_dir = os.path.join(study_dir, "simulation")
    os.makedirs(simulation_dir, exist_ok=True)
    shutil.copy(template_dat, os.path.join(simulation_dir, os.path.basename(template_dat)))

    # 1. Instantiate the Brain (GNN)
    predictor = ControlParametersPredictor(
        weights_path=study_dir,
        mode="learning",
    )
    
    # 2. Initialize the Optimizer
    optimizer = CMAESOptimizer(
        predictor_model=predictor,
        sigma0=0.1,
        popsize=4,
        penalty_score=100.0,
        seed=42,
    )
    
    # 3. Initialize the Runner (Simulation Engine)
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
        base_path=Path(workspace_base_dir),
        max_workers=2
    )
    
    # 4. Initialize the Grader (Physics Coefficient Engine)
    parser = CustomASCIIParser()
    evaluator = DragCoefficientEvaluator()
    physics_engine = PhysicsCoefficientEngine(parser, evaluator)

    # Initialize Orchestrator using Instance Injection
    orchestrator = OptimizationOrchestrator(
        study_dir=study_dir,
        training_dataset=training_dataset,
        predictor=predictor,
        simulation_engine=simulation_engine,
        physics_engine=physics_engine,
        optimizer=optimizer,
        num_nodes=12,
        seed=42,
    )

    orchestrator.predictor.save_weights()

    print("\nStarting optimization train run...")
    # Train for 5 generations, population size 4
    best_weights = orchestrator.train(max_generations=5, popsize=4)
    print("\n=== Training Completed ===")
    print(f"Best weights: {best_weights[:5]}... (Total length: {len(best_weights)})")

if __name__ == "__main__":
    main()
