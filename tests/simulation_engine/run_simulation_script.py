import os
import sys
import shutil
import time
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# Add project root to the Python path
project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from src.aerodynamic_optimizer.simulation_engine import (
    FluidchenSolver,
    LocalWorkspaceManager,
    MinimalistConsolePrinter,
    SimulationEngine,
)

def generate_velocity_plot(vtk_path: Path, output_png_path: Path) -> bool:
    """Parses a structured grid VTK file and generates a PNG plot of velocity magnitude with geometry overlay.

    Parameters
    ----------
    vtk_path : Path
        Path to the ASCII VTK file.
    output_png_path : Path
        Path to save the resulting PNG plot.

    Returns
    -------
    bool
        True if successfully parsed and plotted, False otherwise.
    """
    try:
        with open(vtk_path, 'r') as f:
            tokens = f.read().split()
        
        if not tokens:
            return False

        dimensions = None
        cell_data = {}
        
        idx = 0
        num_tokens = len(tokens)
        while idx < num_tokens:
            token = tokens[idx]
            if token == "DIMENSIONS":
                dimensions = (int(tokens[idx+1]), int(tokens[idx+2]), int(tokens[idx+3]))
                idx += 4
            elif token == "CELL_DATA":
                num_cells = int(tokens[idx+1])
                idx += 2
                if idx < num_tokens and tokens[idx] == "FIELD":
                    num_fields = int(tokens[idx+2])
                    idx += 3
                    for _ in range(num_fields):
                        if idx >= num_tokens:
                            break
                        f_name = tokens[idx]
                        f_comp = int(tokens[idx+1])
                        f_elem = int(tokens[idx+2])
                        idx += 4  # skip name, comp, elem, datatype
                        
                        expected = f_comp * f_elem
                        vals = []
                        for _ in range(expected):
                            if idx >= num_tokens:
                                break
                            vals.append(float(tokens[idx]))
                            idx += 1
                        cell_data[f_name] = np.array(vals)
            else:
                idx += 1

        if not dimensions or "geometry" not in cell_data or "velocity" not in cell_data:
            print(f"[WARNING] Could not parse required fields from {vtk_path}")
            return False

        nx, ny = dimensions[0] - 1, dimensions[1] - 1
        geom = cell_data['geometry'].reshape((ny, nx))
        vel = cell_data['velocity'].reshape((ny, nx, 3))
        
        u = vel[:, :, 0]
        v = vel[:, :, 1]
        vel_mag = np.sqrt(u**2 + v**2)
        
        plt.figure(figsize=(12, 4))
        # Plot velocity magnitude
        im = plt.imshow(vel_mag, cmap='jet', origin='lower', aspect='equal')
        plt.colorbar(im, label='Velocity Magnitude')
        
        # Overlay geometry (non-zero value represents obstacle)
        geom_mask = np.where(geom > 0.5, 1.0, np.nan)
        plt.imshow(geom_mask, cmap=mcolors.ListedColormap(['#555555']), origin='lower', aspect='equal')
        
        plt.title(f"Velocity Field & Geometry ({vtk_path.name})")
        plt.xlabel("X cell index")
        plt.ylabel("Y cell index")
        plt.tight_layout()
        
        plt.savefig(output_png_path, dpi=150)
        plt.close()
        print(f"[PLOT] Generated velocity plot: {output_png_path}")
        return True
    except Exception as e:
        print(f"[WARNING] Error generating plot for {vtk_path}: {e}")
        return False

def main():
    # 1. Define paths pointing to the project structure
    base_workspaces_path = project_root / "tmp" / "run_workspaces"
    build_path = project_root / "src" / "fluidchen_cpp" / "build"
    source_path = project_root / "src" / "fluidchen_cpp"

    # Set up argument parser
    parser = argparse.ArgumentParser(
        description="Run parallel simulations across workspaces."
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Clear previous simulation outputs (folders ending in _Output and sync_status.json) inside existing workspace folders before running."
    )
    parser.add_argument(
        "--full-core",
        action="store_true",
        help="Run in full-core mode, utilizing all available CPU cores. Default is 4 cores."
    )
    parser.add_argument(
        "--super-clean",
        type=int,
        metavar="N",
        help="Erase all data inside tmp/run_workspaces and create N fresh run_ folders with input files copied from data/Fluidchen/Example/ChannelWithObstacle_C1/input."
    )
    args = parser.parse_args()

    # Handle super-clean logic: erase existing workspaces and create N new ones
    if args.super_clean is not None:
        N = args.super_clean
        if N < 0:
            print("Error: Number of run folders to create must be non-negative.")
            sys.exit(1)
        print(f"Erasing all data inside {base_workspaces_path} and creating {N} fresh workspaces...")
        
        # Ensure base path exists
        base_workspaces_path.mkdir(parents=True, exist_ok=True)
        
        # Clean contents except .gitkeep
        for item in base_workspaces_path.iterdir():
            if item.name == ".gitkeep":
                continue
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink()
                
        if N == 0:
            print("Clean completed. No workspaces created as requested.")
            return
                
        # Copy inputs from template
        template_input_path = project_root / "data" / "Fluidchen" / "Example" / "ChannelWithObstacle_C1" / "input"
        if not template_input_path.exists():
            print(f"Error: Template directory {template_input_path} does not exist.")
            sys.exit(1)
            
        for i in range(N):
            run_dir = base_workspaces_path / f"run_{i}"
            run_dir.mkdir(parents=True, exist_ok=True)
            for file_path in template_input_path.iterdir():
                if file_path.is_file():
                    shutil.copy(file_path, run_dir / file_path.name)

    print("=== Initializing Simulation Permanent Workspace ===")
    print(f"Base Workspace Path: {base_workspaces_path}")
    print(f"Solver Source Path: {source_path}")
    print(f"Solver Build Path:  {build_path}")

    # 2. Instantiate strategies to scan workspaces dynamically
    solver = FluidchenSolver(build_path=build_path, source_path=source_path)
    workspace_manager = LocalWorkspaceManager(sync_filename="sync_status.json")
    progress_printer = MinimalistConsolePrinter()

    workspaces = workspace_manager.scan_workspaces(base_workspaces_path)
    if not workspaces:
        print(f"Error: No run_* workspaces found under {base_workspaces_path}.")
        return

    print(f"Found {len(workspaces)} workspaces: {[ws.name for ws in workspaces]}")

    # 3. Clean previous outputs to force a fresh simulation execution (optional via --clean flag)
    if args.clean:
        print("Clearing previous simulation outputs inside workspace folders...")
        for run_dir in workspaces:
            for item in list(run_dir.iterdir()):
                if item.is_dir() and item.name.endswith("_Output"):
                    shutil.rmtree(item)
                elif item.is_file() and item.name == "sync_status.json":
                    item.unlink()

    # Determine CPU core allocation limits
    max_workers = 4  # Default fallback
    if args.full_core:
        max_workers = os.cpu_count() or 4
        print(f"Running in full-core mode. Utilizing all {max_workers} available CPU cores.")
    else:
        print(f"Running in standard mode. Utilizing {max_workers} CPU cores.")

    # 4. Instantiate orchestrator engine
    engine = SimulationEngine(
        solver=solver,
        workspace_manager=workspace_manager,
        progress_printer=progress_printer,
        base_path=base_workspaces_path,
        max_workers=max_workers,
    )

    # 5. Check sync statuses
    engine.check_all_simulations()

    # 6. Execute simulations
    print("\nStarting parallel solver executions on cores...")
    start_time = time.time()
    results = engine.run_all_simulations()
    duration = time.time() - start_time

    print(f"\n=== Executions Finished (Execution Time: {duration:.2f} seconds) ===")
    for ws_path, status in results.items():
        print(f"Workspace {Path(ws_path).name}: {status}")

    # 7. Generate velocity and geometry plots from the latest VTK files
    print("\n=== Generating Velocity Field Plots ===")
    for ws in workspaces:
        dat_files = list(ws.glob("*.dat"))
        if not dat_files:
            continue
        case_name = dat_files[0].stem
        out_dir = ws / f"{case_name}_Output"
        if not out_dir.exists():
            continue
        vtk_files = sorted(list(out_dir.glob("*.vtk")))
        if not vtk_files:
            continue
        
        latest_vtk = vtk_files[-1]
        output_png = out_dir / "velocity_field.png"
        generate_velocity_plot(latest_vtk, output_png)

    # 8. Check sync status again (should now show synced)
    print("")
    engine.check_all_simulations()

if __name__ == "__main__":
    main()
