# Technical Specification: Physics Coefficient Engine

## 1. High-Level Overview

* **Module Name:** `src/aerodynamic_optimizer/physics_coefficient_engine/PhysicsCoefficientEngine.py`

* **Primary Responsibility:** Acts as the post-processing engine that converts raw, transient computational fluid dynamics (CFD) fields into a single scalar fitness value ($C_d$). It parses a sequential batch of VTK output files representing the fluid state, isolates the final 15% window (default: $0.85 \times N$ to $N$) to target steady-state conditions, extracts the pressure fields around solid boundaries, integrates the surface forces to compute total horizontal drag, and performs a temporal average over the stable window to output a reliable coefficient for the optimizer.

* **Execution Environment:** Python.

---

### Algorithm Variables

* **Fluidchen Output Directory:** The local file path containing the total collection of `.vtk` snapshot files produced during a candidate evaluation run.

*Note:* Check `data/Fluidchen/Example` for reference examples (e.g. `ChannelWithObstacle_C1` and `ChannelWithObstacle_C2`).

* **Time Slice Window ($T_{\text{slice}}$):** The specific array index range isolating strictly the final 15% of numerically sequenced VTK snapshots (from $0.85 \times N$ to $N$ by default).

* **Boundary Cell Sub-Set:** A filtered grid consisting of fluid domain cells that share at least one boundary edge with a solid obstacle cell ($1$ on the geometry mask).
  - **Wall ID with walls:** Fluid cells adjacent to any solid cell.
  - **Wall ID with vertical walls:** Fluid cells adjacent to a solid cell horizontally.

* **Horizontal Drag Force ($F_x$):** The integrated total aerodynamic force acting along the horizontal axis parallel to the free-stream flow velocity vector.

---

## 2. Dependencies & Prerequisites

* **Core Libraries:**
    * `numpy`: For handling coordinate point filters, boundary node slicing, matrix reduction routines, and final statistics processing.
    * `glob` & `os`: Standard system utilities for scanning file system directories and sorting simulation output files chronologically.
    * `contextlib` & `io`: Used to redirect/silence internal debug outputs during testing.

* **Parsers:**
    * **`CustomASCIIParser` (Default):** A custom-built ASCII VTK parser that parses coordinate grids, point data, cell pressure arrays, geometry masks, and point velocities directly from raw VTK ASCII formats without external compiled dependencies.
    * **`PyVistaParser` (Optional):** Underlying fallback parser utilizing `pyvista` for reading unstructured datasets into rapid in-memory objects.

* **Simulation Parameter Alignment:** The tracking script requires direct structural knowledge of the free-stream fluid density ($\rho$, predefined as $1.0$ in the optimizer), inflow velocity magnitude ($v_{\text{inflow}}$), and the geometry's reference frontal area projection ($A_{\text{ref}}$) to carry out force normalization formulas.

---

## 3. System Inputs

**A. Fluidchen Simulation Output Sequence:**

* **File Type:** Path reference containing numerous sequential `.vtk` data fields.

* **Contained Fields:** For each time increment, the files provide:
    * Spatial node configurations and connectivity arrays (dimensions $N_x \times N_y \times N_z$).
    * Scalar `pressure` attribute fields assigned to cells.
    * Vector `velocity` components ($u, v, w$) mapped to cells and points.
    * Binary `geometry` labels designating grid composition ($0.0$ for fluid domain, $1.0$ for solid objects).

---

## 4. Internal Logic & Processing Steps

* **Step 0: Steady-State File Slicing (The 15% Filtering Step)**
    * *Method:* Scan the designated target folder for all match files using standard pattern sorting. Compute total simulation snapshot volume $N$. To completely eliminate early transient numerical startup shocks, discard the initial 85% of files and preserve only the trailing indices spanning from $0.85 \times N$ to $N$.

* **Step 1: VTK Grid Reading and Geometry Masking**
    * *Method:* Loop through the isolated 15% data window using the parser (`CustomASCIIParser`). Query the discrete obstacle data vector (`geometry`) to find index variations. Isolate active fluid boundary cells that rest directly adjacent to cells flag-marked as a solid obstacle ($1.0$).

* **Step 2: Surface Integration (Force Derivation)**
    * *Method:* Loop through the fluid cells to identify vertical walls (where a fluid cell has a solid cell either to its left or right). Perform 2D surface integration of boundary pressures on these vertical walls:
      $$F_x = \sum (P_{j,i} \cdot \Delta y)$$
      where $\Delta y$ is the vertical spacing of the cell points grid.

* **Step 3: Summation and Normalization ($C_d$ Scaling)**
    * *Method:* Normalize the composite load parameter into a dimension-free Drag Coefficient using the definitive aerodynamic equation:
      $$C_d = \frac{F_x}{0.5 \cdot \rho \cdot v_{\text{inflow}}^2 \cdot A_{\text{ref}}}$$

      *(Note: The fluid density $\rho$ is fixed at $1.0$ in the engine configuration).*

* **Step 4: Statistical Evaluation (Temporal Averaging)**
    * *Method:* Collect the individually computed $C_d$ results tracked across all investigated time steps within the stable window. Use `numpy.mean()` to average these values, filtering out lingering spatial wake oscillations or shedding vortex frequencies.

---

## 5. Validation & Error Handling

* **Missing Output Fields:** If an execution directory lacks the requisite minimum file sequence volume, or if field records return unreadable datasets, the system throws an invalid signature exception.

* **Diverged / Blown Simulation Trapping:** If the pressure arrays contain infinity pointers ($\infty$) or missing computational flags (`NaN`), indicating Fluidchen encountered a solver convergence crash, the execution sequence bypasses standard averaging entirely and immediately writes a static penalty score ($C_d = 100$) back to the master controller to prevent polluting the optimizer search path.

---

## 6. Verification & Automated Testing

The module's correctness is validated dynamically by `tests/physics_coefficient_engine/test_interface.py`. This test suite:
1. Locates reference handmade calculation files (*.txt) dynamically in `tests/physics_coefficient_engine/references/`.
2. Cross-checks the computed values against manual calculations on the designated VTK snapshots.
3. Automatically runs and verifies a clean pass status checklist for all properties:
   - **Wall ID with walls** (fluid boundary cells matching `fluid_cells_with_solid_wall`)
   - **Wall ID with vertical walls** (fluid vertical boundary cells)
   - **Pressure values** (matching pressures at vertical wall cell IDs)
   - **delta_x** (coordinate spacing)
   - **F_x** (boundary integrated drag force)
   - **v_inflow** (inflow velocity)
   - **A_ref** (reference frontal area)
   - **C_d** (resulting normalized drag coefficient)

---

## 7. System Outputs

* **Output Data Type:** Python Float (64-bit precision scalar value).
* **Target Hand-off Interface:** Handed over directly as an in-memory variable return statement to `src/aerodynamic_optimizer/orchestrator.py`.
* **Downstream Usage:** Utilized as the fitness score to guide CMA-ES optimizer weights during optimization runs.