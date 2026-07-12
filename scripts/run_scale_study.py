#!/usr/bin/env python
import os
import sys
import json
import subprocess
import numpy as np
import yaml
from pathlib import Path

# Ensure project root is in path
sys.path.insert(0, os.getcwd())

from src.aerodynamic_optimizer.orchestrator import OptimizationOrchestrator, RichTUIPrinter
from src.aerodynamic_optimizer.control_parameters_predictor.ControlParametersPredictor import ControlParametersPredictor
from src.aerodynamic_optimizer.simulation_engine.SimulationEngine import (
    LocalWorkspaceManager,
    SimulationEngine,
    get_solver_for_study,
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

def main():
    print("=== Launching Scale Study on sigma0 ===")
    
    workspace_base_dir = Path("tmp/run_workspaces").resolve()
    os.makedirs(workspace_base_dir, exist_ok=True)
    
    for i in [5]:
        study_name = f"weight_study_sigma0{i}"
        sigma = round(0.1 * i, 1)
        study_path = Path("data/DeepLearning") / study_name
        
        print(f"\n==============================================")
        print(f"[STUDY] Setting up {study_name} with --create-standard...")
        # Run create-standard subcommand via train.py to initialize folder structures and templates
        subprocess.run(
            [sys.executable, "scripts/train.py", study_name, "--create-standard"],
            check=True
        )
        
        # Parse configurations
        config_yaml_path = study_path / "config.yaml"
        with open(config_yaml_path, "r") as f:
            config = yaml.safe_load(f)
        num_nodes = config["architecture"]["mlp"]["output_features"]
        
        simulation_dir = study_path / "simulation"
        template_files = list(simulation_dir.glob("*.cfg")) + list(simulation_dir.glob("*.dat"))
        template_dat = template_files[0]
        
        # Instantiate solver first to parse bounds dynamically
        solver = get_solver_for_study(study_path)
        domain_bounds = solver.parse_domain_bounds(template_dat)
        
        geometries_json_path = study_path / "geometry" / "geometries.json"
        with open(geometries_json_path, "r", encoding="utf-8") as f:
            geometries_data = json.load(f)
        
        training_dataset = []
        for entry in geometries_data:
            payload = np.array(entry["input"]["payload_coords"])
            constraint = np.array(entry["input"]["constraint_coords"])
            boundary = np.array(entry["input"]["boundary_coords"])
            training_dataset.append((payload, constraint, boundary))
            
        # Instantiate Orchestrator
        print(f"[STUDY] Instantiating Orchestrator for {study_name}...")
        # 1. Instantiate the Brain (GNN)
        predictor = ControlParametersPredictor(
            weights_path=str(study_path),
            mode="learning",
        )
        
        # Calculate dynamic popsize: 4 + floor(3 * ln(N))
        N_weights = len(predictor.get_weights_vector())
        popsize = int(4 + np.floor(3 * np.log(N_weights)))
        print(f"[STUDY] GNN weights dimension N: {N_weights} -> Calculated popsize: {popsize}")
        
        # 2. Initialize the Optimizer
        optimizer = CMAESOptimizer(
            predictor_model=predictor,
            sigma0=sigma,
            popsize=popsize,
            penalty_score=100.0,
            seed=42,
        )
        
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
        
        # 4. Initialize the Grader (Physics Coefficient Engine)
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
