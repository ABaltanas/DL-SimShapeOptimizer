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

from src.aerodynamic_optimizer.orchestrator import OptimizationOrchestrator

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
    
    for i in range(1, 9):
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
            
        # Instantiate Orchestrator
        print(f"[STUDY] Instantiating Orchestrator for {study_name}...")
        orchestrator = OptimizationOrchestrator(
            workspace_base_dir=str(workspace_base_dir),
            fluidchen_build_dir="src/fluidchen_cpp/build",
            fluidchen_source_dir="src/fluidchen_cpp",
            study_dir=str(study_path),
            training_dataset=training_dataset,
            base_dat_template=str(template_dat),
            domain_bounds=domain_bounds,
            num_nodes=num_nodes,
            max_workers=None,
        )
        
        # Calculate dynamic popsize: 4 + floor(3 * ln(N))
        N = len(orchestrator.predictor.get_weights_vector())
        popsize = int(4 + np.floor(3 * np.log(N)))
        print(f"[STUDY] GNN weights dimension N: {N} -> Calculated popsize: {popsize}")
        
        epochs = 4
        print(f"[STUDY] Training {study_name} for {epochs} generations with sigma0={sigma}...")
        orchestrator.train(
            max_generations=epochs,
            popsize=popsize,
            sigma0=sigma
        )
        print(f"[SUCCESS] Completed training for {study_name}!")

if __name__ == "__main__":
    main()
