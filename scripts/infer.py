#!/usr/bin/env python
"""Unified CLI for zero-shot GNN inference, CFD validation, and interactive GUI."""

import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np

from aerodynamic_optimizer.paths import STUDIES_DIR
from aerodynamic_optimizer.visualization import (
    GeometryEditor,
    extract_boundary_coords,
    parse_input_value,
    resolve_study_path,
    run_single_inference,
)


def _prompt_study_path() -> Path:
    """Interactively select a trained study directory under ``studies/``."""
    folders = []
    if STUDIES_DIR.exists() and STUDIES_DIR.is_dir():
        folders = sorted(
            d
            for d in STUDIES_DIR.iterdir()
            if d.is_dir() and d.name != "old_not_important"
        )

    if not folders:
        weights_input = input(
            "Enter weights folder path (under studies/ or absolute): "
        ).strip()
        study_path = resolve_study_path(weights_input)
        if not study_path.exists() or not study_path.is_dir():
            print(f"[ERROR] Model directory not found: {weights_input}")
            sys.exit(1)
        return study_path.resolve()

    print("\nAvailable weight folders:")
    for idx, folder in enumerate(folders):
        print(f"[{idx + 1}] {folder.name}")

    while True:
        choice = input(
            f"Select weight folder (1-{len(folders)}) or enter custom path: "
        ).strip()
        if not choice:
            continue
        if choice.isdigit():
            val = int(choice)
            if 1 <= val <= len(folders):
                return folders[val - 1].resolve()
            print(f"Please enter a number between 1 and {len(folders)}.")
            continue
        study_path = resolve_study_path(choice)
        if not study_path.exists() or not study_path.is_dir():
            print(f"Path does not exist or is not a directory: {choice}")
            continue
        return study_path.resolve()


def _run_interactive_mode(args: argparse.Namespace) -> None:
    """Launch the Matplotlib interactive geometry editor and run inference."""
    if args.folder_name:
        study_path = resolve_study_path(args.folder_name)
        if not study_path.exists() or not study_path.is_dir():
            print(f"[ERROR] Model directory not found: {args.folder_name}")
            sys.exit(1)
        study_path = study_path.resolve()
    else:
        study_path = _prompt_study_path()

    print(f"\n[INFO] Selected model directory: {study_path}")
    boundary_coords = extract_boundary_coords(study_path)
    print(f"[INFO] Using Boundary Coordinates: {boundary_coords}")

    print("\n[INIT] Starting Geometry Editor...")
    print(
        "Instructions: Draw Payload (Blue) and Constraint (Red). "
        "Click 'Save Case & Next' to save a case. Click 'Run Inference' to start."
    )
    editor_app = GeometryEditor(boundary_coords=boundary_coords)

    if editor_app.run_inference_triggered:
        cases = editor_app.cases
        if not cases:
            print("[INFO] No cases drawn/saved. Exiting.")
            sys.exit(0)

        print(f"\n[INFO] Running inference on {len(cases)} case(s)...")
        for idx, case in enumerate(cases):
            case_label = f"custom_case_{case['id']}"
            print(f"\n--- Processing {case_label} ({idx + 1}/{len(cases)}) ---")
            run_single_inference(
                folder_name=str(study_path),
                payload_coords=np.array(case["input"]["payload_coords"], dtype=float),
                constraint_coords=np.array(
                    case["input"]["constraint_coords"], dtype=float
                ),
                boundary_coords=np.array(case["input"]["boundary_coords"], dtype=float),
                case_label=case_label,
                output_dir_str=args.output_dir,
                payload_linewidth=args.payload_linewidth,
                constraint_linewidth=args.constraint_linewidth,
                spline_linewidth=args.spline_linewidth,
            )
    else:
        print("[INFO] Geometry Editor closed without running inference.")


def _run_batch_or_case_mode(args: argparse.Namespace) -> None:
    """Run inference on a Case ID, JSON file, or raw JSON string."""
    if not args.folder_name:
        print("[ERROR] folder_name is required unless --interactive is passed.")
        sys.exit(1)

    study_path = resolve_study_path(args.folder_name).resolve()
    input_val: str = args.input_value if args.input_value is not None else "1"
    cases = parse_input_value(input_val, study_path)
    if not cases:
        print("[ERROR] No valid cases found to process.")
        sys.exit(1)

    if len(cases) == 1:
        case = cases[0]
        case_id = case["case_id"]
        run_single_inference(
            folder_name=str(study_path),
            payload_coords=case["payload_coords"],
            constraint_coords=case["constraint_coords"],
            boundary_coords=case["boundary_coords"],
            case_label=f"case_{case_id}" if isinstance(case_id, int) else str(case_id),
            output_dir_str=args.output_dir,
            payload_linewidth=args.payload_linewidth,
            constraint_linewidth=args.constraint_linewidth,
            spline_linewidth=args.spline_linewidth,
        )
        return

    print("=" * 70)
    print("                     BATCH CFD INFERENCE PIPELINE")
    print("=" * 70)
    print(f"Model Directory:   {study_path}")
    print(f"Total Cases Found: {len(cases)}")
    print("=" * 70)

    summary_results = []
    for idx, case in enumerate(cases):
        case_id = case["case_id"]
        case_label = f"case_{case_id}" if isinstance(case_id, int) else str(case_id)
        print(f"\n[BATCH] Processing case {idx + 1}/{len(cases)} ({case_label})...")
        try:
            result = run_single_inference(
                folder_name=str(study_path),
                payload_coords=case["payload_coords"],
                constraint_coords=case["constraint_coords"],
                boundary_coords=case["boundary_coords"],
                case_label=case_label,
                output_dir_str=args.output_dir,
                payload_linewidth=args.payload_linewidth,
                constraint_linewidth=args.constraint_linewidth,
                spline_linewidth=args.spline_linewidth,
            )
            summary_results.append(
                {
                    "id": case_id,
                    "cd": f"{result['drag_coefficient']:.6f}",
                    "status": "Success",
                }
            )
        except Exception as exc:
            print(f"[ERROR] Inference failed for Case ID {case_id}: {exc}")
            summary_results.append(
                {
                    "id": case_id,
                    "cd": "failed",
                    "status": f"Failed ({type(exc).__name__})",
                }
            )

    print("\n" + "=" * 70)
    print("                         BATCH RUN SUMMARY")
    print("=" * 70)
    print(f"{'Case ID':<12}{'Drag Coeff (Cd)':<22}{'Status'}")
    print("-" * 70)
    for res in summary_results:
        print(f"{res['id']:<12}{res['cd']:<22}{res['status']}")
    print("=" * 70)
    print("Batch inference run completed.\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified Zero-Shot GNN Inference, Interactive Editor & CFD Viewer"
    )
    parser.add_argument(
        "folder_name",
        type=str,
        nargs="?",
        default=None,
        help="Model directory name under studies/ or explicit path.",
    )
    parser.add_argument(
        "input_value",
        type=str,
        nargs="?",
        default=None,
        help="Input Case ID, path to a geometry JSON file, or raw JSON string.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Launch the interactive Matplotlib geometry editor before running inference.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for plots (default: study_dir/plots/inference/inference_<N>).",
    )
    parser.add_argument(
        "--payload-linewidth",
        type=float,
        default=1.5,
        help="Line width for the solid payload in plots (default: 1.5)",
    )
    parser.add_argument(
        "--constraint-linewidth",
        type=float,
        default=1.5,
        help="Line width for the constraint volume in plots (default: 1.5)",
    )
    parser.add_argument(
        "--spline-linewidth",
        type=float,
        default=2.5,
        help="Line width for the predicted B-spline fairing in plots (default: 2.5)",
    )
    args = parser.parse_args()

    if args.interactive:
        _run_interactive_mode(args)
    else:
        _run_batch_or_case_mode(args)


if __name__ == "__main__":
    main()
