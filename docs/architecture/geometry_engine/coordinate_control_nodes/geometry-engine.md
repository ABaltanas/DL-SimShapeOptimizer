
---

# Technical Specification: Geometric Processor

## 1. High-Level Overview

* **Module Name:** `src/neuro_python/geometry/processor.py`
* **Primary Responsibility:** Given a graph (.pgm file), which has the True value for control nodes(which define the nodes to interpolate the closed curve/spline), another 4 nodes defining the constraint volume (in a separate .pgm file) and another 4 nodes defining the payload volume (in a .pgm file), it generates the .pgm file, where all nodes inside the generated spline/curve are set to 1, and the rest 0. The script imposes all those nodes inside the 4 payload nodes are set to 1 as well.
* **Execution Environment:** Python.

---

### Algorithm Variables
* **Control Nodes:** Defined by 6 nodes insde the state space. Represents the nodes to be interpolated by the closed spline/curve.
* **Constraint Volume:** Defined by 4 nodes inside the state space. Represents the vertices of the "imaginary" box where the optimized geometry should not exceed.
* **Payload Volume:** Defined by 4 nodes inside the state space. Represents the vertices of the solid box that should be included inside the output geometry.


---

## 2. Dependencies & Prerequisites

*What libraries and configurations must be present for this code to run?*

* **Core Libraries:** * To be defined


* **Fluidchen Parameter Alignment:** To be defined


---

## 3. System Inputs

*Define exactly what data formats this processor will receive.*

**A. Payload Volume Input:**

* **File Type:** .pgm
* **Values:** 1:  nodes that determine the vertices of payload box, 0: rest of domain (only 4 nodes with value 1, for now)
* **Shape/Dimensions:** defined by .pgm
* **Origin:** To be defined

**B. Control Nodes Input:**

* **File Type:** .pgm
* **Values:** 1: control nodes, 0: rest of domain (only 6 nodes with value 1, for now)
* **Shape/Dimensions:** defined by .pgm
* **Origin:** To be defined

**C. Domain Constraint Input:**

* **File Type:** .pgm
* **Values:** 1: nodes that determine the vertices of the domain constraint , 0: rest of domain (only 4 nodes with value 1, for now)
* **Shape/Dimensions:** defined by .pgm
* **Origin:** To be defined

**D. Neural Network Output (Prediction):**

* **Chosen Approach:** Path A (Spline Control Points)
* **File Type:** .pgm
* **Shape/Dimensions:** defined by input .pgm
* **Value Range:** 0: fluid, 1: solid

---

## 4. Internal Logic & Processing Steps

*Step-by-step description of how the inputs are transformed into the final output.*

* **Step 0: Correction of the control nodes (Domain Constraint Imposition)**
* *Method:* All nodes out of the constraint domain must be corrected. The correction consists in replacing those nodes by the closest node to the constraint domain.

* **Step 1: Curve Generation / Binarization**
* *Method:* Take interpolation nodes from .pgm, and create a closed spline/curve.


* **Step 2: Rasterization (Vector to Grid)**
* *Method:* All nodes inside the spline are set to 1, and the rest to 0. 

* **Step 3:Payload Constraint Imposition**
* *Method:* The region enclosed by the payload box will be set to 1 (independently from the node values set in **Step 2**). Here is where the output .pgm file is generated.



---

## 5. Validation & Error Handling

*How will the motor handle bad predictions from the neural network before passing them to Fluidchen?*
* **Payload Constraint Check:** What happens if the generated closed spline/curve does not contain the payload box? The region contained by the payload box (Step 3), including them, is also set to 1. 

---

## 6. System Outputs

*Define exactly what this processor hands over to the C++ interface.*

* **Output Data Type:** .pgm file
* **Shape/Dimensions:** same as input.
* **Cell Definitions:**
* `0` represents: [Fluid]
* `1` represents: [Solid Obstacle]


* **Export Format:** saved locally as .pgm file

---

## 7. UML Class Diagram

```mermaid
classDiagram
    class GeometryEngine {
        +int num_nodes
        +np.ndarray payload_mask
        +np.ndarray domain_mask
        +int ny
        +int nx
        +int centroid_y
        +int centroid_x
        +np.ndarray angles
        +np.ndarray r_max
        +np.ndarray last_x_coords
        +np.ndarray last_y_coords
        +np.ndarray last_x_spline
        +np.ndarray last_y_spline
        +np.ndarray fairing_mask
        +__init__(payload_path: str, domain_path: str, num_nodes: int)
        +generate_geometry(predicted_radii: np.ndarray, output_filename: str) np.ndarray
        -_cardinal_spline(x_pts: np.ndarray, y_pts: np.ndarray, tension: float, n_samples: int) tuple
        -_calculate_centroid(mask: np.ndarray) tuple
        -_calculate_radial_constraints() np.ndarray
        -_load_pgm(filepath: str) np.ndarray
        -_export_pgm(mask: np.ndarray, filename: str)
    }
```