# Python Coding Rules

This document outlines the Python code style and guidelines for the **CFD Project Optimizer**.

---

## 1. Naming Conventions

Follow [PEP 8](https://peps.python.org/pep-0008/) naming conventions strictly:

* **Classes**: `PascalCase` (e.g., `AerodynamicOptimizer`, `GeometryEngine`)
* **Functions & Methods**: `snake_case` (e.g., `calculate_lift_coefficient()`, `optimize_shape()`)
* **Variables & Attributes**: `snake_case` (e.g., `lift_drag_ratio`, `drag_coefficient`)
* **Constants**: `UPPER_SNAKE_CASE` (e.g., `AIR_DENSITY`, `GRAVITATIONAL_ACCELERATION`)
* **Private variables/methods**: Prefix with a single underscore (e.g., `_compute_mesh()`)

---

## 2. Code Formatting & Linting

To automate code style enforcement and minimize diff noise, we use standard tooling:

* **Formatter**: [Black](https://github.com/psf/black) or [Ruff](https://github.com/astral-sh/ruff) (configured with a line length limit of **88 characters**).
* **Linter**: [Flake8](https://flake8.pycqa.org/en/latest/) or [Ruff](https://github.com/astral-sh/ruff) to detect issues like unused imports, undefined variables, etc.
* **Imports Sorting**: [isort](https://github.com/PyCQA/isort) or `ruff check --select I`.

### Suggested imports order:
1. Standard library imports (e.g., `import os`, `import math`).
2. Third-party library imports (e.g., `import numpy as np`, `import torch`).
3. Local/application imports (e.g., `from src.aerodynamic_optimizer.geometry_engine import BezierCurve`).

---

## 3. Type Hinting

All new functions and methods **must** include type hints for parameters and return types. This facilitates static analysis and auto-completion.

```python
from typing import List, Tuple
import numpy as np

def generate_airfoil_points(
    control_points: np.ndarray, 
    num_points: int = 100
) -> Tuple[np.ndarray, np.ndarray]:
    """Generates x and y points representing the airfoil shape."""
    # implementation here
    pass
```

* Use `numpy.ndarray` or `torch.Tensor` type annotations specifically when dealing with arrays.
* For complex return types, define custom types or use typing containers (`List`, `Dict`, `Tuple`, `Optional`).

---

## 4. Docstrings

We adopt the **NumPy Docstring Style** as it is the standard for scientific and computational Python.

Every class and public function must have a docstring:

```python
def optimize_lift_to_drag(
    initial_shape: np.ndarray, 
    target_cl: float, 
    bounds: List[Tuple[float, float]]
) -> dict:
    """Optimizes the aerodynamic lift-to-drag ratio under drag constraints.

    Parameters
    ----------
    initial_shape : np.ndarray
        A 2D array of shape (N, 2) containing initial airfoil coordinate points.
    target_cl : float
        The desired lift coefficient to act as the target.
    bounds : list of tuple of float
        Optimization bounds for each shape parameter.

    Returns
    -------
    dict
        A dictionary containing keys:
        - 'optimal_shape': np.ndarray of optimal coordinates.
        - 'cl': float of final lift coefficient.
        - 'cd': float of final drag coefficient.

    Raises
    ------
    ValueError
        If the initial shape does not conform to the expected format.
    """
    if initial_shape.ndim != 2 or initial_shape.shape[1] != 2:
        raise ValueError("initial_shape must be an (N, 2) array.")
    
    # ... implementation ...
```

---

## 5. Best Practices & Code Structure

* **Pure Functions**: Write pure functions (functions with no side effects) wherever possible to simplify testing.
* **Avoid Globals**: Global variables are highly discouraged. Keep the state wrapped inside classes or configuration objects.
* **Resource Cleanup**: Use context managers (`with` statements) for opening files or network/solver resources.
