# Negative Drag Coefficient ($C_d$) Sign-Integration Analysis

This document explains why earlier pressure-integration logic produced negative drag coefficients ($C_d$) under strong suction / high channel blockage, why taking `abs(Fx)` on a sign-bugged sum is physically invalid, and how the sign-consistent integration in [physics_coefficient_engine.py](../../../src/aerodynamic_optimizer/physics_coefficient_engine/physics_coefficient_engine.py) resolves the issue.

---

## 1. Physics of Pressure Drag

For a 2D body, net horizontal pressure drag $F_x$ integrates surface pressure acting **inward** on solid walls:

* **Upstream (front) face:** Fluid sits to the left of the solid and pushes right ($+x$, generating drag):
  $$dF_{x,\text{front}} = +P_{\text{front}} \, dy$$
* **Downstream (rear) face:** Fluid sits to the right of the solid and pushes left ($-x$, opposing drag):
  $$dF_{x,\text{rear}} = -P_{\text{rear}} \, dy$$

Net horizontal force is therefore the difference between front and rear contributions:
$$F_x = \sum_{\text{front}} P_{\text{front}} \, dy - \sum_{\text{rear}} P_{\text{rear}} \, dy$$

---

## 2. The Original Implementation Bug

Earlier versions of `_extract_boundary_drag()` summed pressures with the same `+` sign on both upstream and downstream vertical faces:
$$F_{x,\text{buggy}} = \sum_{\text{front}} P_{\text{front}} \, dy + \sum_{\text{rear}} P_{\text{rear}} \, dy$$

---

## 3. Channel Blockage & Venturi Suction Effect

High-blockage candidate fairings constrict the tunnel cross-section, accelerating flow around the obstacle (Venturi effect) and dropping local gauge pressures ($P < 0$) across both front and rear faces:

* Suppose $P_{\text{front}} = -0.1$ and $P_{\text{rear}} = -0.9$.
* **Physical subtraction:** $F_x \propto (-0.1) - (-0.9) = +0.8 > 0$ (positive drag).
* **Buggy addition:** $F_{x,\text{buggy}} \propto (-0.1) + (-0.9) = -1.0 < 0$ (spurious negative drag).

---

## 4. Why `abs(Fx)` on the Buggy Sum Is Invalid

1. **Gauge-pressure reference dependence:** Shifting all incompressible pressures by an arbitrary constant $C$ ($P \to P + C$) cancels out under subtraction, whereas addition accumulates $2 C A_{\text{ref}}$.
2. **Inverted aerodynamic gradient:** Stronger wake suction (physically higher drag) would decrease $F_{x,\text{buggy}}$, misleading the optimizer.

---

## 5. Correct Sign-Consistent Integration

Implemented in [`DragCoefficientEvaluator._extract_boundary_drag`](../../../src/aerodynamic_optimizer/physics_coefficient_engine/physics_coefficient_engine.py):

```python
def _extract_boundary_drag(
    self,
    points: np.ndarray,
    pressure: np.ndarray,
    geometry: np.ndarray,
) -> float:
    ny, nx = pressure.shape
    fx = 0.0

    for j in range(ny):
        for i in range(nx):
            if geometry[j, i] == 0.0:
                if i > 0 and geometry[j, i - 1] == 1.0:
                    dy = points[j + 1, i, 1] - points[j, i, 1]
                    fx -= pressure[j, i] * dy
                if i < nx - 1 and geometry[j, i + 1] == 1.0:
                    dy = points[j + 1, i, 1] - points[j, i, 1]
                    fx += pressure[j, i] * dy

    return fx
```

This makes drag invariant to arbitrary pressure offsets, physically consistent, and reliably positive for valid steady-state CFD solutions.
