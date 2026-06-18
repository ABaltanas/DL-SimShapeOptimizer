# Technical Specification: Physics Coefficient Engine

## 1. High-Level Overview

* **Module Name:** `src/neuro_python/physics/coefficient_engine.py`
* 
**Primary Responsibility:** Acts as the post-processing engine that converts raw, transient computational fluid dynamics (CFD) fields into a single scalar fitness value ($C_d$). It parses a sequential batch of VTK output files representing the fluid state, isolates the final 15% window to target steady-state conditions , extracts the pressure fields around solid boundaries , integrates the surface forces to compute total horizontal drag , and performs a temporal average over the stable window to output a reliable coefficient for the CMA-ES optimizer.


* **Execution Environment:** Python.

---

### Algorithm Variables

* **Fluidchen Output Directory:** The local file path containing the total collection of `.vtk` snapshot files produced during a candidate evaluation run.

*Note:* Check the @data/Fluidchen/Example for an example reference.


* **Time Slice Window ($T_{\text{slice}}$):** The specific array index range isolating strictly the final 15% of numerically sequenced VTK snapshots.


* **Boundary Cell Sub-Set:** A filtered point cloud grid consisting exclusively of fluid domain cells that share at least one node or cell-edge with a solid obstacle cell ($1$ on the geometry mask).


* **Horizontal Drag Force ($F_x$):** The integrated total aerodynamic force acting along the horizontal axis parallel to the free-stream flow velocity vector ($U_\infty$).



---

## 2. Dependencies & Prerequisites

* **Core Libraries:**
    * `pyvista`: The underlying Python-VTK wrapper utilized to read unstructured or rectilinear VTK spatial datasets natively into rapid in-memory objects.


    * `numpy`: For handling coordinate point filters, boundary node slicing, matrix reduction routines, and final statistics processing.


    * `glob` & `os`: Standard system utilities for scanning file system directories and sorting simulation output files chronologically.




* **Simulation Parameter Alignment:** The tracking script requires direct structural knowledge of the free-stream fluid density ($\rho$), dynamic viscosity ($\mu$), inflow velocity magnitude ($U_\infty$), and the geometry's reference frontal area projection ($A_{\text{ref}}$) to carry out force normalization formulas.



---

## 3. System Inputs

**A. Fluidchen Simulation Output Sequence:**

* **File Type:** Path reference containing numerous sequential `.vtk` data fields.


* **Contained Fields:** For each time increment, the files provide:
    * Spatial node configurations and connectivity arrays.


    * Scalar `Pressure` attribute fields assigned to coordinates.


    * Vector `Velocity` components ($U, V$) mapped to elements.


    * Binary `Obstacle` labels designating grid composition ($0$ for fluid fluid domain, $1$ for solid objects).





---

## 4. Internal Logic & Processing Steps

* **Step 0: Steady-State File Slicing (The 15% Filtering Step)**

    *Method:* Scan the designated target folder for all match files using standard pattern sorting. Compute total simulation snapshot volume $N$. To completely eliminate early transient numerical startup shocks, discard the initial 85% of files and preserve only the trailing indices spanning from $0.80 \times N$ to $N$.




* **Step 1: VTK Grid Reading and Geometry Masking**

    *Method:* Loop through the isolated 15% data window using `pyvista.read()`. Query the discrete obstacle data vector to find index variations. Isolate active fluid boundary nodes that rest directly adjacent to cells flag-marked as a solid obstacle ($1$).




* **Step 2: Differential Surface Integration (Force Derivation)**

    *Method:* For each flagged interface element boundary:
    1. Extract local static pressure ($P$).


    2. Identify the orientation normals of the cell surface faces exposed to the active flow.
    3. Calculate the component horizontal area projection ($dA_x$) facing directly forward along the primary flow plane.
    4. Compute the local structural pressure force along the horizontal axis: $dF_x = P \cdot dA_x$.
    5. *(Optional/Extended)* Calculate local velocity gradients ($\frac{du}{dy}$) immediately adjacent to the wall interface to evaluate skin friction viscous force components.






* **Step 3: Summation and Normalization ($C_d$ Scaling)**

    *Method:* Compute the absolute horizontal drag force by summing across the entire boundary profile: $F_x = \sum dF_x$. Normalize this composite load parameter into a dimension-free Drag Coefficient using the definitive aerodynamic equation:

    $$C_d = \frac{F_x}{0.5 \cdot \rho \cdot U_\infty^2 \cdot A_{\text{ref}}}$$

    *(Note: Since your configuration defines $U_\infty$ as entirely horizontal, the drag calculation simplifies directly to the isolated total $F_x$ force scaling metric).*


* **Step 4: Statistical Evaluation (Temporal Averaging)**

    *Method:* Collect the individually computed $C_d$ results tracked across all investigated time steps within the stable window. Use a simple arithmetic matrix operation (`numpy.mean()`) to filter out lingering spatial wake oscillations or shedding vortex frequencies, yielding a clean, repeatable optimization objective metric.





---

## 5. Validation & Error Handling

* **Missing Output Fields:** If an execution directory lacks the requisite minimum file sequence volume, or if field records return unreadable datasets via PyVista, the system throws an invalid signature exception.


* **Diverged / Blown Simulation Trapping:** If the pressure arrays contain infinity pointers ($\infty$) or missing computational flags (`NaN`), indicating Fluidchen encountered a solver convergence crash, the execution sequence bypasses standard averaging entirely and immediately writes a static penalty score ($C_d = 100$) back to the master controller to prevent polluting the CMA-ES search path.



---

## 6. System Outputs

* **Output Data Type:** Python Float (64-bit precision scalar value).
**Target Hand-off Interface:** Handed over directly as an in-memory variable return statement to the `src/neuro_python/orchestrator.py` environment loop.


* **Downstream Usage:** Utilized as the unambiguous, scalar "fitness score" that directs covariance mutations during evolutionary candidate weighting cycles.