#!/usr/bin/env python
import argparse
import os
import sys
import shutil
import json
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
    parser = argparse.ArgumentParser(
        description="Run GNN neuroevolution training from a weight study folder."
    )
    parser.add_argument(
        "study_folder",
        type=str,
        help="Name of the weight_study folder (e.g. weight_study_1) under data/DeepLearning/ or absolute path."
    )
    parser.add_argument(
        "--create-standard",
        action="store_true",
        help="Initialize the weight study directory with standard GNN config, .dat template, and 4 input geometry cases."
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=50,
        help="Maximum CMA-ES generations (default: 50)"
    )
    parser.add_argument(
        "--popsize",
        type=int,
        default=16,
        help="Population size per generation (default: 16)"
    )
    args = parser.parse_args()

    # Determine study folder path
    study_path = Path(args.study_folder)
    if not study_path.exists():
        # Fall back to checking under data/DeepLearning/
        study_path = Path("data/DeepLearning") / args.study_folder

    # Handle creation subcommand/flag
    if args.create_standard:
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

        # 1. Copy ChannelWithObstacle.dat template
        source_dat = Path("data/Fluidchen/Example/ChannelWithObstacle_C1/input/ChannelWithObstacle.dat")
        if not source_dat.exists():
            print(f"Error: Source template .dat file not found at {source_dat}")
            sys.exit(1)
        shutil.copy2(source_dat, study_path / "simulation" / "ChannelWithObstacle.dat")
        print(f"  -> Copied dat template to simulation/ChannelWithObstacle.dat")

        # 2. Write config.yaml (12-node GNN brain architecture)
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
        with open(study_path / "config.yaml", "w") as f:
            yaml.safe_dump(gnn_config, f)
        print("  -> Created config.yaml with 12 output features")

        # 3. Create geometries.json with 4 cases
        default_geom_data = [
            {
                "id": 1,
                "input": {
                    "payload_coords": [[2.8, 0.8], [3.2, 0.8], [3.2, 1.2], [2.8, 1.2]],
                    "constraint_coords": [[1.5, 0.3], [5.5, 0.3], [5.5, 1.7], [1.5, 1.7]],
                    "boundary_coords": [[0.0, 0.0], [10.0, 0.0], [10.0, 2.0], [0.0, 2.0]]
                }
            },
            {
                "id": 2,
                "input": {
                    "payload_coords": [[3.8, 0.8], [4.2, 0.8], [4.2, 1.2], [3.8, 1.2]],
                    "constraint_coords": [[2.5, 0.3], [6.5, 0.3], [6.5, 1.7], [2.5, 1.7]],
                    "boundary_coords": [[0.0, 0.0], [10.0, 0.0], [10.0, 2.0], [0.0, 2.0]]
                }
            },
            {
                "id": 3,
                "input": {
                    "payload_coords": [[4.8, 0.9], [5.2, 0.9], [5.2, 1.1], [4.8, 1.1]],
                    "constraint_coords": [[3.5, 0.4], [6.5, 0.4], [6.5, 1.6], [3.5, 1.6]],
                    "boundary_coords": [[0.0, 0.0], [10.0, 0.0], [10.0, 2.0], [0.0, 2.0]]
                }
            },
            {
                "id": 4,
                "input": {
                    "payload_coords": [[5.8, 0.9], [6.2, 0.9], [6.2, 1.1], [5.8, 1.1]],
                    "constraint_coords": [[4.5, 0.4], [7.5, 0.4], [7.5, 1.6], [4.5, 1.6]],
                    "boundary_coords": [[0.0, 0.0], [10.0, 0.0], [10.0, 2.0], [0.0, 2.0]]
                }
            }
        ]
        with open(study_path / "geometry" / "geometries.json", "w", encoding="utf-8") as f:
            json.dump(default_geom_data, f, indent=4)
        print("  -> Created geometry/geometries.json containing 4 training cases")
        print("[SUCCESS] Study folder initialized successfully. Run without --create-standard to start training.")
        sys.exit(0)

    # Standard run: Verify all configurations exist
    if not study_path.exists() or not study_path.is_dir():
        print(f"Error: Weight study directory not found: {args.study_folder}")
        print("Use --create-standard flag to initialize a new study directory.")
        sys.exit(1)

    study_path = study_path.resolve()
    print(f"Using weight study directory: {study_path}")

    # Find config.yaml and extract num_nodes
    config_yaml_path = study_path / "config.yaml"
    if not config_yaml_path.exists():
        print(f"Error: config.yaml not found at {config_yaml_path}")
        sys.exit(1)
    with open(config_yaml_path, "r") as f:
        config = yaml.safe_load(f)
    try:
        num_nodes = config["architecture"]["mlp"]["output_features"]
    except KeyError:
        print("Error: Could not extract output_features from config.yaml architecture mlp section.")
        sys.exit(1)

    # Find template .dat file in simulation/
    simulation_dir = study_path / "simulation"
    dat_files = list(simulation_dir.glob("*.dat"))
    if not dat_files:
        print(f"Error: No .dat template file found in {simulation_dir}")
        sys.exit(1)
    template_dat = dat_files[0]
    print(f"Using simulation dat template: {template_dat}")

    # Parse domain bounds from .dat file
    try:
        domain_bounds = parse_domain_bounds(template_dat)
    except Exception as e:
        print(f"Error parsing domain bounds from template: {e}")
        sys.exit(1)
    print(f"Parsed domain bounds: {domain_bounds}")

    # Load geometries.json dataset
    geometries_json_path = study_path / "geometry" / "geometries.json"
    if not geometries_json_path.exists():
        print(f"Error: geometries.json not found at {geometries_json_path}")
        sys.exit(1)
    try:
        with open(geometries_json_path, "r", encoding="utf-8") as f:
            geometries_data = json.load(f)
    except Exception as e:
        print(f"Error reading geometries.json: {e}")
        sys.exit(1)

    training_dataset = []
    for entry in geometries_data:
        try:
            payload = np.array(entry["input"]["payload_coords"])
            constraint = np.array(entry["input"]["constraint_coords"])
            boundary = np.array(entry["input"]["boundary_coords"])
            training_dataset.append((payload, constraint, boundary))
        except KeyError as e:
            print(f"Warning: Skipping invalid geometry entry in JSON: missing input key {e}")

    if not training_dataset:
        print("Error: No training geometries successfully parsed from geometries.json.")
        sys.exit(1)
    print(f"Loaded {len(training_dataset)} training geometry case(s).")

    # Initialize and run Orchestrator
    workspace_base_dir = Path("tmp/run_workspaces").resolve()
    print(f"Using workspace directory: {workspace_base_dir}")
    print(f"Utilizing full-core parallelization (max_workers=None -> CPU auto-detection)")

    orchestrator = OptimizationOrchestrator(
        workspace_base_dir=str(workspace_base_dir),
        fluidchen_build_dir="src/fluidchen_cpp/build",
        fluidchen_source_dir="src/fluidchen_cpp",
        study_dir=str(study_path),
        training_dataset=training_dataset,
        base_dat_template=str(template_dat),
        domain_bounds=domain_bounds,
        num_nodes=num_nodes,
        max_workers=None,  # full-core parallelization
    )

    # Trigger CMA-ES training loop
    print(f"Starting GNN Neuroevolution training (Generations: {args.generations}, Popsize: {args.popsize})...")
    best_weights = orchestrator.train(max_generations=args.generations, popsize=args.popsize)
    print("\n=== Training Completed ===")
    print(f"Optimized GNN weights saved to: {study_path / 'weights'}")

if __name__ == "__main__":
    main()
