# Technical Specification: Neural Control Parameters Predictor

## 1. High-Level Overview

* **Module Name:** `src/aerodynamic_optimizer/control_parameters_predictor/predictor.py`
* **Primary Responsibility:** Acts as the mathematical "shape factory" prior to rasterization. It receives the continuous spatial coordinates of the payload, the constraint volume, and the wind tunnel boundaries represented as a **12-node Heterogeneous Graph**. It processes these spatial relationships to "understand" the physical limits and outputs 6 radial parameters that will define the aerodynamic fairing.
* **Execution Environment:** Python (PyTorch).

---

### Algorithm Variables

* **Graph Nodes (Total = 12):**
* **Payload Nodes (4):** Continuous $(x, y)$ coordinates of the payload box vertices. (Message: "Wrap me").
* **Constraint Volume Nodes (4):** Continuous $(x, y)$ coordinates of the maximum allowed bounding box. (Message: "Do not exceed me").
* **Domain Boundary Virtual Nodes (4):** Fixed $(x, y)$ coordinates representing the wind tunnel walls (Top, Bottom, Inlet, Outlet). (Message: "Avoid aerodynamic blockage").


* **Trainable Parameters ($N$):** The total number of weights and biases in the network. Strictly constrained to $< 2,000$ parameters to ensure mathematical viability and fast convergence of the CMA-ES optimizer.

---

## 2. Dependencies & Prerequisites

* **Core Libraries:** * `torch`: Core Deep Learning tensor operations and MLP fully-connected layers.
* `torch_geometric.nn` (PyG): For Graph Convolutional layers (e.g., `GCNConv`, `SAGEConv` or `GATConv`) and graph pooling functions.
* `numpy`: For handling standard arrays before conversion to PyTorch tensors.


* **Optimizer Alignment:** The architecture strictly relies on the **CMA-ES** algorithm (external to this module) for weight updates, bypassing traditional backpropagation since the downstream CFD solver is a non-differentiable black box.

---

## 3. System Inputs

**A. Node Features Matrix (`x`):**

* **Data Type:** PyTorch Tensor (Float32).
* **Shape/Dimensions:** `[12, 3]`
* **Values:** Each of the 12 nodes contains 3 features:
1. Coordinate $X$.
2. Coordinate $Y$.
3. `Node_Type` Identifier (e.g., `0` for Payload, `1` for Constraint, `2` for Boundary) to help the GNN distinguish the rules of each point.

> [!IMPORTANT]
> **Dimensionless Coordinates (Adimensionalization):** All spatial $(X, Y)$ coordinate inputs are strictly non-dimensionalized. The vertical span (altitude) is scaled to exactly `1.0`, and the horizontal span (longitud) is rescaled proportionally in accordance with this altitude scaling factor. This ensures a scale-invariant coordinate system for stable PyTorch training.




**B. Graph Connectivity (`edge_index`):**

* **Data Type:** PyTorch Tensor (Long/Int64).
* **Shape/Dimensions:** `[2, E]` (where $E$ is the number of edges).
* **Values:** Defines the topology. Payload nodes are connected to each other (to understand inner shape), to constraint nodes (to understand limits), and to boundary nodes (to understand tunnel context).

```

Top-Left (TL)                                      Top-Right (TR)
   Boundary_TL --------------------------------------- Boundary_TR
        |      \                                     /      |
        |       \                                   /       |
        |      Constraint_TL ------------- Constraint_TR    |
        |           |      \                 /      |       |
        |           |       \               /       |       |
        |           |      Payload_TL - Payload_TR  |       |
        |           |          |             |      |       |
        |           |      Payload_BL - Payload_BR  |       |
        |           |       /               \       |       |
        |           |      /                 \      |       |
        |      Constraint_BL ------------- Constraint_BR    |
        |       /                                   \       |
        |      /                                     \      |
   Boundary_BL --------------------------------------- Boundary_BR
 Bottom-Left (BL)                                  Bottom-Right (BR)
 
```
---

## 4. Internal Logic & Processing Steps

* **Step 1: Graph Feature Extraction (GNN Layers)**
*Method:* The input graph `(x, edge_index)` passes through 1 or 2 Graph Convolutional layers. The network aggregates information from neighboring nodes, allowing the Payload nodes to "sense" the distance to the Constraint and Boundary nodes.
*Dimensions:* Transforms the `[12, 3]` input into a hidden representation of `[12, 16]` or `[12, 32]`.
* **Step 2: Global Spatial Aggregation (Pooling)**
*Method:* Since the downstream task requires a single set of radii for the whole shape, the 12 node embeddings are compressed into a single global vector using a permutation-invariant function like `global_mean_pool` or `global_max_pool`.
*Dimensions:* Transforms the `[12, H]` tensor into a flat `[1, H]` vector.
* **Step 3: Radial Decoding (MLP Tail)**
*Method:* The global context vector passes through a standard Multi-Layer Perceptron (1 or 2 Linear layers with `ReLU` or `SiLU` activations) to decode the spatial understanding into the final geometric parameters.
* **Step 4: Output Activation**
*Method:* To ensure physical validity, the final layer output passes through an activation function (like `ReLU` or a scaled `Sigmoid`) to guarantee that all predicted radial distances are strictly non-negative ($r \ge 0$).

---

## 5. Validation & Error Handling

* **Parameter Explosion Prevention:** By utilizing continuous coordinates over a discrete 100x100 grid, the network avoids dense flattened layers. This mathematically guarantees the model stays within the CMA-ES safe optimization threshold ($\ll 10,000$ parameters).
* **Invalid Negative Radii Protection:** The Step 4 output activation strictly prevents the generation of negative values, which would otherwise invert the splines in the downstream Geometric Processor and crash the system.

---

## 6. System Outputs

* **Output Data Type:** 1D PyTorch Tensor (can be detached to Python Float/NumPy Array).
* **Shape/Dimensions:** `[6]`
* **Values:** 6 continuous scalar values representing the predicted radial distances ($r$) at the fixed angles ($0^\circ, 60^\circ, 120^\circ, 180^\circ, 240^\circ, 300^\circ$).
* **Target Hand-off Interface:** Handed over directly in-memory to `src/geometry_engine` to be clamped, interpolated, and rasterized into the `.pgm` matrix.