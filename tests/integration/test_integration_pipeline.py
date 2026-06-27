import os
import sys
import subprocess
import shutil
import pytest
import numpy as np
import platform
import re
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as patches
import pyvista as pv

"""  
Run:
    python -m pytest tests/integration/test_integration_pipeline.py -v -s
"""

# Add project root to path for module imports
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.aerodynamic_optimizer.geometry_engine.GeometryEngine import GeometryEngine
from src.aerodynamic_optimizer.physics_coefficient_engine.PhysicsCoefficientEngine import (
    PhysicsCoefficientEngine,
    CustomASCIIParser,
    DragCoefficientEvaluator
)

# =========================================================================
# TEST CASES CONFIGURATION
# Define different payloads and predicted radii here
# =========================================================================
TEST_CASES = [
    {
        "name": "case1_blunt_baseline",
        # Shrink to a 10-cell tall hexagon. Blockage is roughly 50%.
        "radii": np.array([5.0, 5.0, 5.0, 5.0, 5.0, 5.0]),
        "payload_y": (9, 13), 
        "payload_x": (20, 25)
    },
    {
        "name": "case2_optimal_teardrop",
        # Tail extends far downstream (20.0). 
        # Nose (4.0) tightly wraps the 4x5 payload without hitting the walls.
        # Top/Bottom (5.0) allow plenty of fluid to flow cleanly around.
        "radii": np.array([20.0, 5.0, 4.0, 4.0, 4.0, 5.0]),
        "payload_y": (9, 13), 
        "payload_x": (20, 25)
    },
    {
        "name": "case3_extreme_vertical_wall",
        # Tiny nose and tail (2.0). 
        # Top and bottom stretch aggressively (9.0) to block the tunnel 
        # vertically without completely crashing the Poisson solver.
        "radii": np.array([2.0, 9.0, 9.0, 2.0, 9.0, 9.0]),
        "payload_y": (9, 13), 
        "payload_x": (20, 25)
    }
]

@pytest.fixture(scope="session", autouse=True)
def compile_fluidchen():
    print("\n\n[SETUP] Compiling Fluidchen C++ source code...")
    fluidchen_src_dir = os.path.join(PROJECT_ROOT, "src", "fluidchen_cpp")
    build_dir = os.path.join(fluidchen_src_dir, "build")
    os.makedirs(build_dir, exist_ok=True)
    subprocess.run(["cmake", ".."], cwd=build_dir, check=True, capture_output=True)
    subprocess.run(["cmake", "--build", ".", "--config", "Release"], cwd=build_dir, check=True, capture_output=True)
    print("[SETUP] Compilation successful!\n")

def get_executable_path():
    base_build_dir = os.path.join(PROJECT_ROOT, "src", "fluidchen_cpp", "build")
    if platform.system() == "Windows":
        path = os.path.join(base_build_dir, "Release", "fluidchen.exe")
        if not os.path.exists(path):
            path = os.path.join(base_build_dir, "fluidchen.exe")
    else:
        path = os.path.join(base_build_dir, "fluidchen")
    return path

def write_pgm(path, grid):
    with open(path, 'w') as f:
        f.write(f"P2\n# Generated 102x22 Domain\n{grid.shape[1]} {grid.shape[0]}\n3\n")
        for row in grid:
            f.write(" ".join(map(str, row)) + "\n")

@pytest.mark.parametrize("case_config", TEST_CASES)
def test_geometry_cfd_physics_pipeline(tmp_path, case_config):
    # Setup Paths
    case_name = case_config["name"]
    print(f"\n\n{'='*60}")
    print(f"--- Starting Pipeline Test: {case_name} ---")
    print(f"{'='*60}")

    tmp_dir = tmp_path / case_name
    os.makedirs(tmp_dir, exist_ok=True)
    
    payload_path = os.path.join(tmp_dir, "payload_102x22.pgm")
    domain_path = os.path.join(tmp_dir, "domain_102x22.pgm")
    config_path = os.path.join(tmp_dir, "ChannelWithObstacle.dat")
    fluidchen_pgm_output = os.path.join(tmp_dir, "ChannelWithObstacle.pgm")
    sim_output_dir = os.path.join(tmp_dir, "ChannelWithObstacle_Output")
    os.makedirs(sim_output_dir, exist_ok=True)

    # Permanent Results Directory
    permanent_output_dir = os.path.join(PROJECT_ROOT, "test_results", "test_integration_pipeline", case_name)
    os.makedirs(permanent_output_dir, exist_ok=True)

    # Generate Dynamic Grids for this specific case
    payload = np.zeros((22, 102), dtype=int)
    py_start, py_end = case_config["payload_y"]
    px_start, px_end = case_config["payload_x"]
    payload[py_start:py_end, px_start:px_end] = 1 
    
    domain = np.zeros((22, 102), dtype=int)
    domain[1:-1, 3:-3] = 1

    write_pgm(payload_path, payload)
    write_pgm(domain_path, domain)
    
    source_dat_path = os.path.join(PROJECT_ROOT, "data", "Fluidchen", "Example", "ChannelWithObstacle_C1", "input", "ChannelWithObstacle.dat")
    shutil.copy(source_dat_path, config_path)

    # Initialize Engines
    geom_engine = GeometryEngine(payload_path, domain_path)
    physics_engine = PhysicsCoefficientEngine(
        fluid_density=1.0, 
        parser=CustomASCIIParser(), 
        evaluator=DragCoefficientEvaluator(),
        penalty_score=100.0,
        time_slice_start=0.85,
        time_slice_end=1.00
    )

    test_radii = case_config["radii"]
    fluidchen_mask = geom_engine.generate_geometry(test_radii, fluidchen_pgm_output)
    
    # =========================================================================
    # DETAILED VISUALIZATION BLOCK
    # =========================================================================
    plt.figure(figsize=(18, 5)) 
    
    cmap = mcolors.ListedColormap(['white', 'lightblue', 'lightgreen', 'dimgray'])
    bounds = [-0.5, 0.5, 1.5, 2.5, 3.5]
    norm = mcolors.BoundaryNorm(bounds, cmap.N)
    
    plt.imshow(fluidchen_mask, cmap=cmap, norm=norm, origin='upper')
    
    plt.grid(which='major', color='black', linestyle='-', linewidth=0.1, alpha=0.4)
    plt.xticks(np.arange(-0.5, geom_engine.nx, 1), labels=[])
    plt.yticks(np.arange(-0.5, geom_engine.ny, 1), labels=[])
    
    plt.scatter(geom_engine.centroid_x, geom_engine.centroid_y, color='red', marker='X', s=100, label='Centroid', zorder=5)
    
    y_idx, x_idx = np.where(geom_engine.payload_mask == 1)
    if len(y_idx) > 0:
        min_x, max_x = np.min(x_idx), np.max(x_idx)
        min_y, max_y = np.min(y_idx), np.max(y_idx)
        rect = patches.Rectangle(
            (min_x - 0.5, min_y - 0.5), max_x - min_x + 1, max_y - min_y + 1,
            linewidth=2, edgecolor='red', facecolor='none', hatch='////', 
            label='Payload Zone', zorder=5
        )
        plt.gca().add_patch(rect)
        
    dy, dx = np.where(geom_engine.domain_mask == 1)
    if len(dy) > 0:
        d_min_x, d_max_x = np.min(dx), np.max(dx)
        d_min_y, d_max_y = np.min(dy), np.max(dy)
        d_rect = patches.Rectangle(
            (d_min_x - 0.5, d_min_y - 0.5), d_max_x - d_min_x + 1, d_max_y - d_min_y + 1,
            linewidth=2, edgecolor='green', linestyle='--', facecolor='none', 
            label='Constraint Volume', zorder=4
        )
        plt.gca().add_patch(d_rect)
        
    plt.scatter(geom_engine.last_x_coords, geom_engine.last_y_coords, color='blue', s=30, label='Control Points', zorder=6)
    plt.plot(geom_engine.last_x_spline, geom_engine.last_y_spline, color='magenta', linewidth=2, label='B-Spline', zorder=5)
    
    plt.title(f"Geometry: {case_name} | Radii: {test_radii}")
    plt.legend(loc='upper right', bbox_to_anchor=(1.25, 1))
    
    plt.savefig(os.path.join(permanent_output_dir, "step1_geometry.png"), bbox_inches='tight', dpi=300)
    plt.close()

    # Backup PGMs and Configs
    for pgm_path in [payload_path, domain_path, fluidchen_pgm_output, config_path]:
        shutil.copy(pgm_path, os.path.join(permanent_output_dir, os.path.basename(pgm_path)))
    print(f"[INFO] Saved configuration and .pgm files to: {permanent_output_dir}")

    # =========================================================================
    # EXECUTE SOLVER
    # =========================================================================
    print(f"Executing CFD simulation for {case_name}...")
    fluidchen_executable = get_executable_path()
    
    try:
        process = subprocess.Popen(
            [fluidchen_executable, "ChannelWithObstacle.dat"], 
            cwd=tmp_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True            
        )
        
        print("\n" + "-"*40)
        print("FLUIDCHEN LIVE TERMINAL OUTPUT:")
        print("-" * 40)
        
        output_log = []
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            output_log.append(line)
            
        process.wait()
        print("-" * 40 + "\n")
        
        if process.returncode != 0:
            pytest.fail(f"Fluidchen crashed with return code {process.returncode}")
            
        class MockResult: pass
        result = MockResult()
        result.stdout = "".join(output_log)
        
    except Exception as e:
        pytest.fail(f"Could not launch Fluidchen: {e}")

    # =========================================================================
    # PHYSICS EVALUATION & DATA EXPORT (CLEAN FLOAT RETURN)
    # =========================================================================
    print("Parsing VTK files and calculating drag...")
    
    # Cleanly catching the single float variable
    drag_coefficient = physics_engine.calculate_coefficient(sim_output_dir)

    print(f"Pipeline Result -> Drag Coefficient: {drag_coefficient:.6f}")
    
    # Extract Max Iterations
    iteration_matches = re.findall(r"SOR iters = (\d+)", result.stdout)
    max_iters = max(int(i) for i in iteration_matches) if iteration_matches else 0
    
    # Write Summary File
    summary_file_path = os.path.join(permanent_output_dir, "solver_summary.txt")
    with open(summary_file_path, "w") as f:
        f.write(f"--- Simulation Summary: {case_name} ---\n")
        f.write(f"Final Average Drag Coefficient: {drag_coefficient:.6f}\n")
        f.write(f"Maximum SOR Iterations Reached: {max_iters}\n")
        if max_iters >= 100000: 
            f.write("WARNING: Solver hit the maximum iteration limit! Pressure field may be unstable.\n")

    # Move Simulation VTK Output Folder
    final_vtk_folder = os.path.join(permanent_output_dir, "simulation_results_vtk")
    shutil.copytree(sim_output_dir, final_vtk_folder, dirs_exist_ok=True)
    
    # Render final pressure field
    try:
        vtk_files = [f for f in os.listdir(sim_output_dir) if f.endswith('.vtk')]
        if vtk_files:
            latest_vtk = sorted(vtk_files)[-1]
            mesh = pv.read(os.path.join(sim_output_dir, latest_vtk))
            mesh.plot(scalars="pressure", cpos="xy", show_scalar_bar=True, screenshot=os.path.join(permanent_output_dir, "step2_pressure_field.png"))
            print(f"[INFO] Rendered pressure field image.")
    except Exception as e:
        print(f"[WARNING] Could not render PyVista plot: {e}")
    
    print(f"[SUCCESS] All data for {case_name} successfully saved to: {permanent_output_dir}")
    
    # Basic sanity checks (increased upper bound to 50.0 to account for massive drag)
    assert np.isfinite(drag_coefficient)
    assert 0.0 < drag_coefficient < 50.0