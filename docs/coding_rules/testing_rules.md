# Testing & Validation Rules

A robust testing framework is critical to prevent code changes from introducing physics errors or software regressions.

---

## 1. Testing Frameworks

* **Python**: We use [pytest](https://docs.pytest.org/en/latest/). All tests reside inside the `tests/` directory.
* **C++**: We use [GoogleTest](https://github.com/google/googletest) (or custom test suites provided in the `fluidchen_cpp` repository).

---

## 2. Test Classification

To optimize computational resources, tests are classified into three levels:

### ⚡ Unit Tests
* **Goal**: Validate simple logic, utility functions, or individual classes in isolation (e.g., bezier curve generation, math helper formulas).
* **Execution Time**: Must run in milliseconds.
* **Mocks**: External modules (like the C++ solver executable) **must** be mocked.
* **Command**: `pytest tests/`

### ⚙️ Integration Tests
* **Goal**: Verify that Python components work correctly together (e.g., passing control parameters from optimizer to geometry engine and writing coordinate files).
* **Execution Time**: Under 5 seconds.
* **Mocks**: Can use mock data files or precomputed solver outputs to avoid running a full simulation.

### 🌀 Regression & Physical Validation Tests
* **Goal**: Confirm that the optimizer/solver generates physical results (e.g., checking if aerodynamic lift calculation matches a known reference benchmark).
* **Execution Time**: Can take minutes or hours.
* **Execution Frequency**: Run nightly or before key release merges (not on every single commit).

---

## 3. Test Directory Structure & Reference Benchmarks

To maintain a clean and standardized test suite, every major module or core engine must have a corresponding test subdirectory under [tests/](file:///home/arturobaltanas/University/CFD_lab/Project_Optimizer/cfd-project-groupf/tests). 

For example, the `PhysicsCoefficientEngine` maps directly to [tests/physics_coefficient_engine](file:///home/arturobaltanas/University/CFD_lab/Project_Optimizer/cfd-project-groupf/tests/physics_coefficient_engine).

### Subdirectory Layout
Inside each module's test folder, organize files as follows:
* **`test_*.py` / `test_interface.py`**: The python test suite containing the logic and checks (e.g., using `unittest` or `pytest`).
* **`references/`**: Subdirectory containing gold-standard or manually verified benchmark files (e.g., `references/ChannelWithObstacle_C1/HandmadeCdCalculationsForT140.txt` in JSON format).
* **`tests/`**: Subdirectory containing the input files or geometry files (e.g. `pressure.txt`, `geometry.txt`) used during local test execution to avoid dependencies on external simulation run outputs.

### Dynamic Case Discovery
Test suites should dynamically scan the `references/` directory rather than hardcoding paths. Use dynamic lookup (e.g., `glob.glob()`) to resolve paths relative to the project root:
```python
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ref_dir = os.path.join(os.path.dirname(__file__), "references")
ref_pattern = os.path.join(ref_dir, "**", "*.txt")
ref_files = glob.glob(ref_pattern, recursive=True)
```

---

## 4. Mocking Python/C++ Interface

Since calling the C++ solver is computationally expensive, use Python's `unittest.mock` to mock execution of C++ binaries or external processes:

```python
from unittest.mock import patch
import pytest
from src.aerodynamic_optimizer.orchestrator import run_solver_simulation

@patch("src.aerodynamic_optimizer.orchestrator.subprocess.run")
def test_solver_interaction_doesnt_run_binary(mock_subprocess):
    # Setup mock subprocess output
    mock_subprocess.return_value.returncode = 0
    mock_subprocess.return_value.stdout = b"Simulation Completed. Cl = 0.42, Cd = 0.02"

    cl, cd = run_solver_simulation("test_airfoil.dat")

    assert cl == 0.42
    assert cd == 0.02
    mock_subprocess.assert_called_once()
```

---

## 5. Test Guidelines

* **Determinism**: Tests must be deterministic. Avoid random values in tests unless the seed is explicitly set (see [Scientific Computing Guidelines](file:///home/arturobaltanas/University/CFD_lab/Project_Optimizer/cfd-project-groupf/docs/coding_rules/scientific_computing.md)).
* **Clean State**: Each test must clean up its files or output directories after execution. Use `pytest` fixtures like `tmp_path` to handle temporary folders.
* **Coverage**: Aim for high test coverage on helper functions and critical core mathematical modules.

