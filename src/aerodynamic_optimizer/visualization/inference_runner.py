"""Zero-shot inference pipeline runner and JSON case parsing utilities."""

import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import yaml

from aerodynamic_optimizer.control_parameters_predictor import (
    CorrectionFactorToRadiusRangePredictor,
)
from aerodynamic_optimizer.orchestrator import OptimizationOrchestrator
from aerodynamic_optimizer.paths import (
    DEFAULT_INFERENCE_CASES_PATH,
    DEFAULT_WORKSPACE_DIR,
    PROJECT_ROOT,
    STUDIES_DIR,
)
from aerodynamic_optimizer.physics_coefficient_engine import get_physics_engine_for_study
from aerodynamic_optimizer.simulation_engine import (
    ConsoleMonitor,
    LocalWorkspaceManager,
    SimulationEngine,
    get_solver_for_study,
)
from aerodynamic_optimizer.weights_optimizer import CMAESOptimizer

from .inference_plots import (
    generate_interactive_html,
    generate_velocity_plot,
    plot_physical_geometry,
    print_ascii_geometry,
)


def resolve_study_path(folder_name: str) -> Path:
    """Resolve a study directory path either directly or under ``STUDIES_DIR``."""
    study_path = Path(folder_name)
    if not study_path.exists():
        study_path = STUDIES_DIR / folder_name
    return study_path


def extract_boundary_coords(folder_path: Path) -> List[List[float]]:
    """Extract ``boundary_coords`` from a study directory's geometries JSON, or default."""
    primary = folder_path / "geometry" / "geometries.json"
    candidates = [primary] + sorted(folder_path.glob("**/*.json"))

    for json_path in candidates:
        if not json_path.is_file():
            continue
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list) and data:
                inputs = data[0].get("input", {})
            elif isinstance(data, dict):
                inputs = data.get("input", data)
            else:
                continue
            if "boundary_coords" in inputs:
                try:
                    rel = json_path.relative_to(PROJECT_ROOT)
                except ValueError:
                    rel = json_path
                print(f"[INFO] Extracted boundary_coords from {rel}")
                return inputs["boundary_coords"]
        except Exception:
            continue

    print(
        "[WARNING] Could not find boundary_coords in weight folder. "
        "Using default [[0.0, 0.0], [10.0, 0.0], [10.0, 2.0], [0.0, 2.0]]."
    )
    return [[0.0, 0.0], [10.0, 0.0], [10.0, 2.0], [0.0, 2.0]]


def parse_input_value(input_value: str, study_path: Path) -> List[Dict[str, Any]]:
    """Parse a Case ID, JSON file path, or raw JSON string into case dictionaries."""
    try:
        case_id = int(input_value)
        geom_json_path = study_path / "geometry" / "geometries.json"
        if not geom_json_path.exists() and DEFAULT_INFERENCE_CASES_PATH.exists():
            geom_json_path = DEFAULT_INFERENCE_CASES_PATH

        if not geom_json_path.exists():
            print(f"Error: geometries.json not found at {geom_json_path}")
            sys.exit(1)

        with open(geom_json_path, "r", encoding="utf-8") as f:
            geometries_data = json.load(f)

        for entry in geometries_data:
            if entry.get("id") == case_id:
                inputs = entry.get("input", {})
                return [
                    {
                        "case_id": case_id,
                        "payload_coords": np.array(
                            inputs["payload_coords"], dtype=float
                        ),
                        "constraint_coords": np.array(
                            inputs["constraint_coords"], dtype=float
                        ),
                        "boundary_coords": np.array(
                            inputs["boundary_coords"], dtype=float
                        ),
                    }
                ]

        print(f"Error: Case ID {case_id} not found in {geom_json_path}")
        sys.exit(1)
    except ValueError:
        pass

    if os.path.exists(input_value):
        try:
            with open(input_value, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:
            print(f"Error loading custom geometry JSON file {input_value}: {exc}")
            sys.exit(1)
    else:
        try:
            data = json.loads(input_value)
        except Exception as exc:
            print(
                f"Error: Could not parse input_value as Case ID, file path, "
                f"or JSON: {exc}"
            )
            sys.exit(1)

    if isinstance(data, list):
        cases = []
        for idx, entry in enumerate(data):
            case_id = entry.get("id", idx + 1)
            inputs = entry.get("input", entry)
            if all(
                k in inputs
                for k in ("payload_coords", "constraint_coords", "boundary_coords")
            ):
                cases.append(
                    {
                        "case_id": case_id,
                        "payload_coords": np.array(
                            inputs["payload_coords"], dtype=float
                        ),
                        "constraint_coords": np.array(
                            inputs["constraint_coords"], dtype=float
                        ),
                        "boundary_coords": np.array(
                            inputs["boundary_coords"], dtype=float
                        ),
                    }
                )
            else:
                print(
                    f"[WARNING] Skipping case index {idx}: missing required coords."
                )
        return cases

    if isinstance(data, dict):
        inputs = data.get("input", data)
        case_id = data.get("id", 1)
        if all(
            k in inputs
            for k in ("payload_coords", "constraint_coords", "boundary_coords")
        ):
            return [
                {
                    "case_id": case_id,
                    "payload_coords": np.array(inputs["payload_coords"], dtype=float),
                    "constraint_coords": np.array(
                        inputs["constraint_coords"], dtype=float
                    ),
                    "boundary_coords": np.array(
                        inputs["boundary_coords"], dtype=float
                    ),
                }
            ]
        print(
            "Error: JSON dict must contain payload_coords, constraint_coords, "
            "and boundary_coords."
        )
        sys.exit(1)

    print("Error: Parsed JSON data must be a list of cases or a single dict.")
    sys.exit(1)


def run_single_inference(
    folder_name: str,
    payload_coords: np.ndarray,
    constraint_coords: np.ndarray,
    boundary_coords: np.ndarray,
    case_label: str,
    output_dir_str: Optional[str] = None,
    payload_linewidth: float = 1.5,
    constraint_linewidth: float = 1.5,
    spline_linewidth: float = 2.5,
) -> dict:
    """Execute the full GNN inference, CFD validation, and visualization pipeline."""
    study_path = resolve_study_path(folder_name)
    if not study_path.exists() or not study_path.is_dir():
        print(f"Error: Model study directory not found: {folder_name}")
        sys.exit(1)
    study_path = study_path.resolve()

    config_yaml_path = study_path / "config.yaml"
    if not config_yaml_path.exists():
        print(f"Error: config.yaml not found at {config_yaml_path}")
        sys.exit(1)

    with open(config_yaml_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    try:
        num_nodes = config["architecture"]["mlp"]["output_features"]
    except KeyError:
        print("Error: Could not extract output_features from config.yaml")
        sys.exit(1)

    for name, arr in [
        ("payload_coords", payload_coords),
        ("constraint_coords", constraint_coords),
        ("boundary_coords", boundary_coords),
    ]:
        if arr.ndim != 2 or arr.shape[1] != 2:
            print(f"Error: {name} must have shape [N, 2], got {arr.shape}")
            sys.exit(1)

    if output_dir_str:
        output_dir = Path(output_dir_str).resolve()
    else:
        parent_dir = study_path / "plots" / "inference"
        parent_dir.mkdir(parents=True, exist_ok=True)
        max_idx = 0
        for item in parent_dir.iterdir():
            if item.is_dir():
                match = re.match(r"^inference_(\d+)$", item.name)
                if match:
                    max_idx = max(max_idx, int(match.group(1)))
        output_dir = parent_dir / f"inference_{max_idx + 1}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("                 CFD INFERENCE RUNNER & PIPELINE EMULATOR")
    print("=" * 70)
    print(f"Model Directory:   {study_path}")
    print(f"Config Nodes:      {num_nodes}")
    print(f"Target Input:      {case_label}")
    print(f"Output Plots Dir:  {output_dir}")

    workspaces_dir = DEFAULT_WORKSPACE_DIR
    print("\n=== Stage 0: Workspace hygiene ===")
    if workspaces_dir.exists():
        shutil.rmtree(workspaces_dir, ignore_errors=True)
    workspaces_dir.mkdir(parents=True, exist_ok=True)

    predictor = CorrectionFactorToRadiusRangePredictor(
        weights_path=str(study_path),
        mode="learning",
    )
    optimizer = CMAESOptimizer(
        x0=predictor.get_weights_vector(),
        sigma0=0.1,
        popsize=2,
        penalty_score=100.0,
        seed=42,
    )
    solver = get_solver_for_study(study_path)
    workspace_mgr = LocalWorkspaceManager(
        sync_filename="sync_status.json",
        input_patterns=solver.get_input_patterns(),
    )
    simulation_engine = SimulationEngine(
        solver=solver,
        workspace_manager=workspace_mgr,
        monitor=ConsoleMonitor(),
        base_path=workspaces_dir,
        max_workers=1,
    )
    physics_engine = get_physics_engine_for_study(study_path)

    orchestrator = OptimizationOrchestrator(
        study_dir=str(study_path),
        training_dataset=[(payload_coords, constraint_coords, boundary_coords)],
        predictor=predictor,
        simulation_engine=simulation_engine,
        physics_engine=physics_engine,
        optimizer=optimizer,
        num_nodes=num_nodes,
        seed=42,
    )

    print("\n=== Stage 1: Running Zero-Shot Inference ===")
    result = orchestrator.infer(
        unseen_payload_coords=payload_coords,
        unseen_constraint_coords=constraint_coords,
        unseen_boundary_coords=boundary_coords,
        output_pgm_path=str(output_dir / "predicted_fairing.pgm"),
        weights_path=str(study_path),
    )

    print("\n" + "=" * 70)
    print("                         INFERENCE PIPELINE RESULTS")
    print("=" * 70)
    print(f"Optimal Predicted Radii ({num_nodes} parameters):")
    print([round(float(r), 4) for r in result["radii"]])
    print(f"\nDrag Coefficient (Cd): {result['drag_coefficient']:.6f}")
    print("\nASCII Geometry Grid Preview:")
    print(print_ascii_geometry(result["mask"]))
    print("=" * 70)

    print("\n=== Stage 2: Plot Generation ===")
    plot_physical_geometry(
        payload=payload_coords,
        constraint=constraint_coords,
        boundary=boundary_coords,
        result=result,
        domain_bounds=orchestrator.domain_bounds,
        num_nodes=num_nodes,
        output_png_path=output_dir / "geometry_inference.png",
        payload_linewidth=payload_linewidth,
        constraint_linewidth=constraint_linewidth,
        spline_linewidth=spline_linewidth,
    )

    vtk_dir = Path(result["vtk_output_dir"])
    vtk_files = sorted(vtk_dir.glob("*.vtk")) if vtk_dir.exists() else []
    if vtk_files:
        generate_velocity_plot(vtk_files[-1], output_dir / "velocity_field.png")
    else:
        print("[WARNING] No VTK files found, skipping velocity field plot.")

    print("\n=== Stage 3: Interactive Plot Generation ===")
    generate_interactive_html(
        payload=payload_coords,
        constraint=constraint_coords,
        boundary=boundary_coords,
        result=result,
        domain_bounds=orchestrator.domain_bounds,
        num_nodes=num_nodes,
        output_html_path=output_dir / "interactive_plot.html",
        payload_linewidth=payload_linewidth,
        constraint_linewidth=constraint_linewidth,
        spline_linewidth=spline_linewidth,
    )

    print(f"\nResult files and plots saved at: {output_dir}\n")
    return result
