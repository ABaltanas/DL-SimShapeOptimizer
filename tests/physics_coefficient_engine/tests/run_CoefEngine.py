import os
import sys
import glob
from pathlib import Path

# Add project root to the Python path
project_root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(project_root))

from src.aerodynamic_optimizer.physics_coefficient_engine import (
    CustomASCIIParser,
    DragCoefficientEvaluator,
    PhysicsCoefficientEngine,
)

def main():
    base_workspaces_path = project_root / "tmp" / "run_workspaces"
    output_summary_path = Path(__file__).resolve().parent / "coefficients.txt"
    
    print("=== Initializing Physics Coefficient Calculation ===")
    print(f"Base Workspace Path: {base_workspaces_path}")
    print(f"Summary Output File: {output_summary_path}\n")

    if not base_workspaces_path.exists():
        print(f"Error: Base workspace directory {base_workspaces_path} does not exist.")
        sys.exit(1)

    # Scan for run_* directories and sort them numerically
    import re
    def get_run_number(p):
        match = re.search(r'run_(\d+)', p.name)
        return int(match.group(1)) if match else 0

    workspaces = sorted(
        [p for p in base_workspaces_path.iterdir() if p.is_dir() and p.name.startswith("run_")],
        key=get_run_number
    )

    if not workspaces:
        print("No workspaces found.")
        sys.exit(0)

    # Initialize Physics Coefficient Engine
    parser = CustomASCIIParser()
    evaluator = DragCoefficientEvaluator()
    engine = PhysicsCoefficientEngine(
        fluid_density=1.0,
        parser=parser,
        evaluator=evaluator,
        time_slice_start=0.85,
        time_slice_end=1.00,
        penalty_score=100.0,
    )

    results = []

    print("--- Calculating Drag Coefficients (Cd) ---")
    for ws in workspaces:
        # Find .dat file
        dat_files = list(ws.glob("*.dat"))
        if not dat_files:
            msg = f"Workspace {ws.name}: [ERROR] Missing case .dat file"
            print(msg)
            results.append((ws.name, "Error: Missing case .dat"))
            continue
            
        case_name = dat_files[0].stem
        out_dir = ws / f"{case_name}_Output"
        
        if not out_dir.exists() or not list(out_dir.glob("*.vtk")):
            msg = f"Workspace {ws.name}: [ERROR] No VTK files found in output directory"
            print(msg)
            results.append((ws.name, "Error: No VTK files"))
            continue

        try:
            # Silence stdout during parsing to avoid cluttering terminal
            import contextlib
            import io
            with contextlib.redirect_stdout(io.StringIO()):
                cd = engine.calculate_coefficient(str(out_dir))
            
            msg = f"Workspace {ws.name}: Cd = {cd:.6f}"
            print(msg)
            results.append((ws.name, f"{cd:.6f}"))
        except Exception as e:
            msg = f"Workspace {ws.name}: [ERROR] Calculation failed: {e}"
            print(msg)
            results.append((ws.name, f"Error: {e}"))

    # Save results to txt file
    try:
        with open(output_summary_path, "w") as f:
            f.write("=== Drag Coefficient (Cd) Calculation Summary ===\n")
            for ws_name, val in results:
                f.write(f"{ws_name}: Cd = {val}\n")
        print(f"\nResults successfully saved to: {output_summary_path}")
    except Exception as e:
        print(f"\n[WARNING] Could not save results to file: {e}")

if __name__ == "__main__":
    main()
