
# Technical Specification: Geometric Processor

## 1. High-Level Overview

* **Module Name:** `src/aerodynamic_optimizer/geometry_engine/GeometryEngine.py`
* **Primary Responsibility:** Step between the Neural Network and the CFD solver. It receives the payload volume, the Constraint Volume, and a 1D array of radial predictions from the GNN (currently 6, but the engine supports any `num_nodes` count via equidistant angle generation). It converts these polar parameters into Cartesian coordinates, interpolates a closed Cardinal spline, rasterizes the geometry into a binary grid, and strictly enforces the payload inclusion constraint.
* **Execution Environment:** Python.

---

### Algorithm Variables

* **Payload Centroid:** The calculated geometric center $(x_c, y_c)$ of the provided payload volume, serving as the origin for all polar coordinate operations.
* **Control Parameters:** `num_nodes` radial distances ($r$) predicted by the network, one per equidistant angle $\theta$ radiating from the centroid (e.g., for `num_nodes=6`: $0^\circ, 60^\circ, 120^\circ, 180^\circ, 240^\circ, 300^\circ$). `num_nodes` defaults to 6 but is a configurable constructor parameter, not a hardcoded constant.
* **Constraint Volume:** Defined by 4 nodes in a `.pgm` file, representing the bounding box that the generated geometry must not exceed. **Convention:** `1` marks cells INSIDE the allowed box, `0` marks cells outside it (same convention as the Payload Volume). This box may be smaller than the full grid and is independent of the outer wind-tunnel walls — the wind-tunnel walls are always painted at the array edges (see Step 4) regardless of this mask's shape.
* **Payload Volume:** Defined by 4 nodes in a `.pgm` file, representing the solid box that must be completely enclosed by the final fairing.

---

## 2. Dependencies & Prerequisites

* **Core Libraries:**
* `numpy`: For vectorized matrix operations and polar-to-Cartesian coordinate transformations.
* `skimage.draw` (`polygon`): For efficient rasterization of the continuous spline into a discrete binary grid.
* `scipy.ndimage` (`binary_dilation`): For morphological dilation of the rasterized fairing mask, ensuring perimeter connectivity before the payload Boolean OR.

* **Fluidchen Parameter Alignment:** Grid resolution (e.g., 100x100) must precisely match the Fluidchen configuration parameters for valid `.pgm` ingestion.

---

## 3. System Inputs

**A. Payload Volume Input:**

* **File Type:** `.pgm`
* **Values:** `1` (Payload boundary nodes), `0` (Fluid domain).
* **Shape/Dimensions:** Defined by the `.pgm` grid resolution.

**B. Domain Constraint Input:**

* **File Type:** `.pgm`
* **Values:** `1` (Domain boundary nodes), `0` (Fluid domain).
* **Shape/Dimensions:** Same as Payload Input.

**C. Neural Network Output (Prediction):**

* **Chosen Approach:** Radial Parameterization.
* **Data Type:** 1D Array / Vector.
* **Values:** `num_nodes` continuous scalar values representing the radius $r$ at each fixed angle $\theta$ (6 by default).

---

## 4. Internal Logic & Processing Steps

### Background Helper Methods
To support the core execution loop, the engine utilizes two static pre-computation methods during initialization to ensure mathematical stability and optimize runtime speed:

* **Payload Centroid Calculation (`_calculate_centroid`)**
    * *Method:* Scans the discrete Payload Volume matrix to locate all solid cells (1). It computes the arithmetic mean of the x and y indices of these cells.
    * *Purpose:* Establishes a dynamic, payload-agnostic origin point $(x_c, y_c)$ for the polar coordinate system, ensuring the 6 radial control nodes always radiate evenly from the payload's center of mass.

* **Constraint Volume Ray-Casting (`_calculate_radial_constraints`)**
    * *Method:* Simulates a pixel-by-pixel ray-cast originating from the centroid and traveling outward along each of the `num_nodes` fixed operational angles $\theta$. Because the Constraint Volume mask marks allowed cells as `1`, the ray is permitted to travel through `1` cells; it terminates the step before it would land on a `0` cell (exiting the box) or fall off the grid entirely. A 3-cell safety margin is subtracted from the last valid radius to avoid placing control points flush against the boundary.
    * *Purpose:* Pre-calculates the absolute maximum allowable radius ($r_{max}$) for each specific angle. By caching these limits during initialization, the engine avoids expensive collision-detection math during the high-frequency CMA-ES optimization loop, allowing Step 0 to execute a simple $O(1)$ scalar clipping operation. Because the Constraint Volume can be rectangular or square and is not necessarily centered uniformly relative to every angle, $r_{max}$ is generally non-uniform across angles — e.g. for a square box, diagonal angles reach a corner and yield a larger $r_{max}$ than axis-aligned angles reaching a flat edge.

### Core Execution Pipeline

* **Step 0: Domain Constraint Imposition (Radial Clamping)**
    *Method:* Ray-cast from the payload centroid outward along the 6 fixed angles to find the intersection with the Domain Constraint box. This calculates the absolute maximum radius $r_{max}$ for each angle. If the network predicts $r > r_{max}$, the radius is mathematically clamped to $r_{max}$.

* **Step 1: Polar to Cartesian Conversion & Adaptive Cardinal Spline**
    *Method:* Convert the clamped $(r, \theta)$ polar coordinates into Cartesian $(x, y)$ grid coordinates. A closed **Cardinal spline** is then fitted through these control points (custom Hermite-basis implementation; no external spline library). The spline's tension is chosen adaptively from the worst-case adjacent-node radius ratio: well-behaved (low-ratio) node sets get a low-tension, naturally smooth curve (closer to airfoil-like curvature), while node sets with sharp radius transitions (high ratio between neighbors) are given progressively higher tension, up to a cap, to keep the curve tightly bound to its control points and prevent self-intersecting loops. The resulting spline is sampled densely (2000 points by default) and clipped a few cells in from the grid edges as an extra safety margin against the rasterizer reading outside the array.


* **Step 2: Rasterization (Vector to Grid)**
    *Method:* Map the continuous closed spline onto the discrete grid matrix using `skimage.draw.polygon`, setting all matrix cells inside the spline boundary to `1` (Solid). The sampled perimeter points are then also explicitly set to `1` (Anti-Island Perimeter Trace) to guarantee a fully connected boundary even where polygon fill might leave a thin gap. Finally, a 2x2 morphological dilation (`scipy.ndimage.binary_dilation`) is applied to the fairing mask only, slightly thickening the solid region to close any remaining sub-pixel gaps before the payload union in Step 3.


* **Step 3: Payload Constraint Imposition (Boolean OR)**
    *Method:* The region enclosed by the payload box will be set to 1 (independently from the node values set in **Step 2**). Here is where the output .pgm file is generated.

* **Step 4: Fluidchen Boundary Formatting**
    *Method:* The binary matrix is converted into the native 4-value integer format required by the C++ solver. The combined solid geometry is mapped to 3. The top and bottom domain walls are painted as 3, the left vertical edge is painted as 1 (Inflow), and the right vertical edge is painted as 2 (Outflow).

---

## 5. Validation & Error Handling

* **Self-Intersection Prevention:** The fixed-angle radial parameterization mathematically eliminates the possibility of non-sequential node ordering. The adaptive Cardinal spline tension (see Step 1) further reduces the risk of self-intersecting loops when adjacent control points have sharply different radii.
* **Constraint Volume Enclosure Check:** At construction time, if the Payload centroid does not fall inside the Constraint Volume mask, `GeometryEngine.__init__` raises a `ValueError` immediately rather than silently producing a degenerate (near-zero) $r_{max}$ for every angle.
* **Payload Constraint Check:** If the generated curve is too tight or collapses locally, Step 3 overwrites those specific cells to 1 before scaling to 3, ensuring the minimum volume is always respected and preventing C++ division-by-zero crashes.

The robustness of the Geometric Motor is guaranteed through a dedicated automated test suite (`tests/geometry_engine/test_GeometryEngine_nodes.py`). This suite runs entirely in-memory using deterministic 100x100 grids, satisfying the requirement to test pipeline logic without executing the heavy C++ solver. Each test also renders a visual debug plot (payload zone, Constraint Volume contour, predicted vs. clamped control points, and resulting spline/fairing) to `test_results/geometry_engine_nodes/` for manual inspection.

### Edge-Case Testing Strategy
To ensure mathematical stability before evaluating stochastic Neural Network predictions, the suite validates the following scenarios:

* **Baseline Symmetry:** Feeds uniform baseline radii (at multiple `num_nodes` counts: 4, 6, 8, 12, 16) to verify standard Cartesian conversion and the native Fluidchen boundary painting pipeline (Inlet=1, Outlet=2, Walls=3).
* **Optimal Aerodynamic Shapes:** Feeds hand-tuned teardrop/airfoil/streamlined-body radii profiles to confirm realistic, non-degenerate fairing shapes.
* **Extreme Geometries:** Feeds highly irregular radii (diamonds, starfish, spiky gears) to confirm the Cardinal spline interpolator safely handles continuous, non-uniform curve generation without self-intersection or rasterization failures.
* **The "Too Small" Case (Payload Constraint Check):** Feeds microscopic radii (e.g., `0.1`) to the engine. Proves that the Step 3 Boolean OR mathematically overwrites the collapsed spline, ensuring the payload volume is never compromised.
* **The "Too Big" Case (Radial Clamping Check):** Feeds massive radii that purposefully exceed the Constraint Volume. Proves that the Step 0 `np.clip` failsafe successfully caps each radius at its angle-specific $r_{max}$, and that the resulting fairing stays inside the Constraint Volume rather than reaching the outer grid/wind-tunnel edge.
* **Variable Payload / Constraint Volume Sizes:** Exercises small-payload/large-box, large-payload/tight-box, and non-square (rectangular) payload and Constraint Volume combinations, confirming $r_{max}$ correctly reflects asymmetric box geometry (e.g. a wider box yields a larger horizontal $r_{max}$ than a narrower vertical one) and that the payload remains fully enclosed even under minimal clearance.
* **Constraint Volume Enclosure Validation:** Confirms `GeometryEngine.__init__` raises a `ValueError` when given a Constraint Volume mask that does not enclose the Payload centroid.

---

## 6. System Outputs

* **Output Data Type:** `.pgm` file.
* **Shape/Dimensions:** Identical to the input grid resolution.
* **Cell Definitions:**
* `0` represents: Fluid
* `1` represents: Inflow (Left Boundary)
* `2` represents: Outflow (Right Boundary)
* `3` represents: Wall/Obstacle (Top/Bottom boundaries, Fairing and Payload)


* **Export Format:** Saved locally to disk, ready to be ingested by the C++ Fluidchen executable for the drag optimization evaluation.