
# Technical Specification: Geometric Processor

## 1. High-Level Overview

* **Module Name:** `src/neuro_python/geometry/processor.py`
* **Primary Responsibility:** Step between the Neural Network and the CFD solver. It receives the payload volume, the domain constraints volumen, and a 1D array of 6 (at the moment) radial predictions from the GNN. It converts these polar parameters into Cartesian coordinates, interpolates a closed spline, rasterizes the geometry into a binary grid, and strictly enforces the payload inclusion constraint.
* **Execution Environment:** Python.

---

### Algorithm Variables

* **Payload Centroid:** The calculated geometric center $(x_c, y_c)$ of the provided payload volume, serving as the origin for all polar coordinate operations.
* **Control Parameters:** 6 radial distances ($r$) predicted by the network. Each corresponds to a fixed angle $\theta$ radiating from the centroid (e.g., $0^\circ, 60^\circ, 120^\circ, 180^\circ, 240^\circ, 300^\circ$). For now on it is harcoded for 6 nodes, but keep in mind this may be changed in the future.
* **Constraint Volume:** Defined by 4 nodes in a `.pgm` file, representing the bounding box that the generated geometry must not exceed.
* **Payload Volume:** Defined by 4 nodes in a `.pgm` file, representing the solid box that must be completely enclosed by the final fairing.

---

## 2. Dependencies & Prerequisites

* **Core Libraries:** * `numpy`: For vectorized matrix operations and polar-to-Cartesian coordinate transformations.
* `scipy.interpolate` (`splprep`, `splev`): For generating mathematically smooth B-splines from the control points (TO BE APPROVED).
* `skimage.draw` (`polygon`): For highly efficient rasterization of the continuous spline into a discrete binary grid (TO BE APPROVED).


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

* **Chosen Approach:** Radial Parameterization (Path A).
* **Data Type:** 1D Array / Vector.
* **Values:** 6 continuous scalar values representing the radius $r$ at each fixed angle $\theta$.

---

## 4. Internal Logic & Processing Steps

* **Step 0: Domain Constraint Imposition (Radial Clamping)**
    *Method:* Ray-cast from the payload centroid outward along the 6 fixed angles to find the intersection with the Domain Constraint box. This calculates the absolute maximum radius $r_{max}$ for each angle. If the network predicts $r > r_{max}$, the radius is mathematically clamped to $r_{max}$.

* **Step 1: Polar to Cartesian Conversion & Spline Generation**
    *Method:* Convert the 6 clamped $(r, \theta)$ polar coordinates into Cartesian $(x, y)$ grid coordinates. Because the angles are fixed and sequential, passing these points to the spline interpolator guarantees a valid, closed curve without self-intersections (bow-ties).


* **Step 2: Rasterization (Vector to Grid)**
    *Method:* Map the continuous closed spline onto the discrete grid matrix. All matrix cells inside the spline boundary are set to `1` (Solid), and all external cells are set to `0` (Fluid).


* **Step 3: Payload Constraint Imposition**
    *Method:* The region enclosed by the payload box will be set to 1 (independently from the node values set in **Step 2**). Here is where the output .pgm file is generated.





---

## 5. Validation & Error Handling

* **Self-Intersection Prevention:** By design, the fixed-angle radial parameterization mathematically eliminates the possibility of non-sequential node ordering, preventing rasterization failures.
* **Payload Constraint Check:** If the generated curve is too tight or collapses locally, Step 3 overwrites those specific cells to `1`, ensuring the minimum volume is always respected and preventing C++ division-by-zero crashes.

---

## 6. System Outputs

* **Output Data Type:** `.pgm` file.
* **Shape/Dimensions:** Identical to the input grid resolution.
* **Cell Definitions:**
* `0` represents: Fluid
* `1` represents: Solid Obstacle


* **Export Format:** Saved locally to disk, ready to be ingested by the C++ Fluidchen executable for the drag optimization evaluation.