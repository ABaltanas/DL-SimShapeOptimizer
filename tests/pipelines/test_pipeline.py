import os
import sys
import shutil
import unittest
import subprocess
from pathlib import Path

# Add the project root to the Python path
project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

def execute_pipeline() -> bool:
    """Executes the full pipeline sequentially by calling the Python scripts directly:
    1. Cleans the tmp/run_workspaces folder.
    2. Runs test_GeometryEngine.py via unittest.
    3. Runs run_simulation_script.py.
    4. Runs run_CoefEngine.py.
    """
    workspaces_dir = project_root / "tmp" / "run_workspaces"
    
    print("=== Cleaning run workspaces ===")
    if workspaces_dir.exists():
        try:
            shutil.rmtree(workspaces_dir)
        except Exception as e:
            print(f"[WARNING] Could not clean {workspaces_dir}: {e}")
    workspaces_dir.mkdir(parents=True, exist_ok=True)
    try:
        with open(workspaces_dir / ".gitkeep", "w") as f:
            pass
    except Exception:
        pass

    python_executable = sys.executable

    # 1. Geometry Engine Stage
    print("\n=== STEP 1: Running Geometry Engine Tests ===")
    geom_cmd = [python_executable, "-m", "unittest", "tests/geometry_engine/test_GeometryEngine.py"]
    print(f"Executing: {' '.join(geom_cmd)}")
    geom_res = subprocess.run(geom_cmd, cwd=str(project_root))
    if geom_res.returncode != 0:
        print(f"[ERROR] Geometry engine tests failed with return code {geom_res.returncode}")
        return False

    # 2. Simulation Engine Stage
    print("\n=== STEP 2: Running Parallel Simulations ===")
    sim_cmd = [python_executable, "tests/simulation_engine/run_simulation_script.py"]
    print(f"Executing: {' '.join(sim_cmd)}")
    sim_res = subprocess.run(sim_cmd, cwd=str(project_root))
    if sim_res.returncode != 0:
        print(f"[ERROR] Simulation script failed with return code {sim_res.returncode}")
        return False

    # 3. Physics Coefficient Engine Stage
    print("\n=== STEP 3: Calculating and Saving Coefficients ===")
    coef_cmd = [python_executable, "tests/physics_coefficient_engine/tests/run_CoefEngine.py"]
    print(f"Executing: {' '.join(coef_cmd)}")
    coef_res = subprocess.run(coef_cmd, cwd=str(project_root))
    if coef_res.returncode != 0:
        print(f"[ERROR] Physics coefficient engine script failed with return code {coef_res.returncode}")
        return False

    print("\n=== Full Pipeline Execution Completed Successfully ===")
    return True

class TestPipeline(unittest.TestCase):
    def test_full_pipeline(self):
        """Pipeline test executing Geometry, Simulation, and Physics stages sequentially."""
        success = execute_pipeline()
        self.assertTrue(success, "Pipeline execution failed at one of the stages.")

if __name__ == "__main__":
    execute_pipeline()
