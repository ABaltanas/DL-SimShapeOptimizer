# Documentation: Constant Area Drag Coefficient Evaluator

## 1. Rationale & Aerodynamic Background

In standard aerodynamics, the Drag Coefficient ($C_d$) is a dimensionless parameter defined as:

$$C_d = \frac{F_x}{0.5 \cdot \rho \cdot v_{\text{inflow}}^2 \cdot A_{\text{ref}}}$$

In the default implementation (`DragCoefficientEvaluator`), the reference area $A_{\text{ref}}$ is calculated dynamically as the **vertical height of the entire generated shape** (payload + predicted fairing).

### The "Optimizer Cheat" Loophole
When $A_{\text{ref}}$ is dynamic, the optimizer (CMA-ES/GNN) can lower the $C_d$ score through a mathematical loophole:
* The optimizer can make the fairing **taller** (increasing the frontal area, $A_{\text{ref}}$).
* Because $A_{\text{ref}}$ is in the denominator, this inflates the denominator faster than the drag force $F_x$ increases in the numerator.
* This results in an artificially lower $C_d$, even though the physical drag force ($F_x$) is higher. The optimizer ends up choosing bulky, non-aerodynamic shapes.

### Quantization Noise
Because the vertical height is counted in discrete grid cells (`num_solid_rows`), $A_{\text{ref}}$ jumps in discrete steps (e.g. 10 cells, 11 cells). This introduces step-discontinuities (flat steps and jumps) into the optimization landscape, which can trap derivative-free optimization algorithms.

---

## 2. The Solution: `ConstantAreaDragCoefficientEvaluator`

To eliminate these issues, the `ConstantAreaDragCoefficientEvaluator` uses a **fixed, constant reference area** ($A_{\text{ref, const}}$) based strictly on the dimensions of the static payload itself (which never changes).

### Key Benefits:
1. **No Optimizer Cheating:** Because $A_{\text{ref}}$ is constant, the denominator is fixed. The only way the optimizer can minimize $C_d$ is by reducing the actual horizontal drag force $F_x$.
2. **Smooth Optimization Landscape:** Eliminating the step-changes of a dynamically calculated $A_{\text{ref}}$ removes quantization noise, allowing CMA-ES to converge more smoothly.
3. **Fair Dataset Normalization:** In multi-case GNN training, each case's drag is normalized by its own constant payload height. This ensures that large payloads and small payloads are treated with equal weight.

---

## 3. Mathematical Formulation

For any simulation case, the drag coefficient is computed as:

$$C_d = \frac{|F_x|}{0.5 \cdot \rho \cdot v_{\text{inflow}}^2 \cdot A_{\text{ref, const}}}$$

Where:
* $F_x$ is the integrated horizontal pressure force along the vertical walls of the solid boundary.
* $\rho$ is the fluid density (default `1.0`).
* $v_{\text{inflow}}$ is the average horizontal velocity at the inlet.
* $A_{\text{ref, const}}$ is the constant reference area passed during evaluator instantiation.

---

## 4. Code Implementation & Usage

The evaluator is implemented as a child of `BaseCoefficientEvaluator` inside `PhysicsCoefficientEngine.py`:

```python
class ConstantAreaDragCoefficientEvaluator(BaseCoefficientEvaluator):
    def __init__(self, ref_area: float = 1.0):
        self.ref_area = ref_area

    def evaluate(self, parsed_data: dict, fluid_density: float) -> float:
        # Integrates horizontal pressure force (Fx) and divides by:
        # 0.5 * fluid_density * (inflow_velocity ** 2) * self.ref_area
        ...
```

### Instantiating in Python
To use it, import it and specify the reference area (usually the scaled payload height):

```python
from src.aerodynamic_optimizer.physics_coefficient_engine import (
    PhysicsCoefficientEngine,
    CustomASCIIParser,
    ConstantAreaDragCoefficientEvaluator,
)

# 1. Initialize parser and evaluator with your fixed payload reference height
parser = CustomASCIIParser()
evaluator = ConstantAreaDragCoefficientEvaluator(ref_area=0.10)

# 2. Inject into the Physics Coefficient Engine
physics_engine = PhysicsCoefficientEngine(parser, evaluator)
```

---

## 5. Dynamic Runtime Calculation in Studies

For training runs and factor scale studies (such as in `scripts/run_factor_scale_study_constant_area.py`), the reference area is computed dynamically from the case parameters at startup and then held constant for the entire optimization run:

```python
# Extract the unscaled height of the payload and the domain
payload_height = np.max(payload_coords[:, 1]) - np.min(payload_coords[:, 1])   # e.g., 0.20
domain_height = np.max(boundary_coords[:, 1]) - np.min(boundary_coords[:, 1])   # e.g., 2.00

# Scale by the domain height (since the parser scales the grid to y-span = 1.0)
ref_area = payload_height / domain_height  # e.g., 0.10
```
This guarantees that the reference area perfectly matches the physical scale of the payload in the scaled simulation space.
