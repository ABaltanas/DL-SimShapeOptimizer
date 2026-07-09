# Technical Specification: Correction-Factor to Radius-Range Predictor

## 1. High-Level Overview

* **Module Name:** `src/aerodynamic_optimizer/control_parameters_predictor/CorrectionFactorToRadiusRangePredictor.py`
* **Primary Responsibility:** Acts as a mathematically constrained "shape generator." Instead of predicting raw, unconstrained radii values (which frequently fall outside boundaries and cause flat optimizer feedback landscapes), it predicts a normalized **Correction Factor ($f \in [0, 1]$)** for each control node. The factor is then mapped to the active range between the payload boundary ($r_{min}$) and the constraint volume boundary ($r_{max}$) along that node's angle.
* **Execution Environment:** Python (PyTorch).

---

### Algorithm Variables

* **Graph Nodes (Total = 12):**
  * **Payload Nodes (4):** Continuous $(x, y)$ coordinates of the payload box vertices. (Used to define $r_{min}$ limits).
  * **Constraint Volume Nodes (4):** Continuous $(x, y)$ coordinates of the maximum allowed bounding box. (Used to define $r_{max}$ limits).
  * **Domain Boundary Virtual Nodes (4):** Fixed $(x, y)$ coordinates representing the wind tunnel walls.

* **Correction Factor Mapping Equation:**
  For each control node $i$ (equidistantly distributed along angle $\theta_i$):
  $$r_i = r_{min, i} + f_i \times (r_{max, i} - r_{min, i})$$
  Where:
  * $f_i = \sigma(x_i) \in [0, 1]$ is the output of the GNN+MLP.
  * $r_{min, i}$ is the distance from centroid to payload boundary at angle $\theta_i$.
  * $r_{max, i}$ is the distance from centroid to constraint volume boundary at angle $\theta_i$.
  * $r_i$ is the final physical radius.

---

## 2. Dependencies & Prerequisites

* **Core Libraries:**
  * `torch`: PyTorch tensor operations and MLP fully-connected layers.
  * `torch_geometric.nn` (PyG): For Graph Convolutional layers (e.g., `GCNConv`, `SAGEConv` or `GATConv`) and graph pooling.
  * `numpy`: For handling arrays and vector calculations.
* **Optimizer Alignment:** This architecture is optimized with **CMA-ES** (via mutating the network weights). Since the output is mapped to a valid physical region, CMA-ES avoids the flat-landscape problem associated with hard-clamped inputs.

---

## 3. System Inputs

**A. Node Features Matrix (`x`):**
* **Data Type:** PyTorch Tensor (Float32).
* **Shape/Dimensions:** `[12, 3]`
* **Features per Node:**
  1. Coordinate $X$ (scaled).
  2. Coordinate $Y$ (scaled).
  3. `Node_Type` Identifier (`0.0` Payload, `1.0` Constraint, `2.0` Boundary).

**B. Graph Connectivity (`edge_index`):**
* **Data Type:** PyTorch Tensor (Long/Int64).
* **Shape/Dimensions:** `[2, E]`
* **Topology:** Predefined static connectivity linking closed loops for the payload, constraint box, and tunnel walls, alongside inter-group corner connections.

---

## 4. Internal Logic & Processing Steps

* **Step 1: Graph Feature Extraction (GNN Layers)**
  Aggregates neighborhood spatial data into hidden node embeddings (`[12, 16]` or `[12, 32]`).
* **Step 2: Global Spatial Aggregation (Pooling)**
  Compresses node embeddings using `global_mean_pool` to a single flat representation (`[1, 32]`).
* **Step 3: Factor Decoding (MLP Tail)**
  Decodes the pooled representation into factor logits.
* **Step 4: Sigmoid Output Activation**
  Applies `torch.nn.Sigmoid()` to constrain output features to strictly $[0, 1]$.

---

## 5. Validation & Error Handling

* **Active Sensitivity Guarantees:** By mathematically limiting outputs to $(0, 1)$, no predicted values can escape the $[r_{min}, r_{max}]$ boundaries. This prevents "clamping truncation" and ensures the optimizer gets sensitive, continuous feedback on all updates.
* **Payload Collision Avoidance:** The lower bound $r_{min}$ guarantees the fairing never cuts inside the solid payload.
* **Aerodynamic Blockage Control:** The upper bound $r_{max}$ guarantees the fairing stays strictly within the constraint volume limits.

---

## 6. System Outputs

* **Output Data Type:** 1D PyTorch Tensor of correction factors.
* **Shape/Dimensions:** `[6]`
* **Values:** 6 continuous factor values in $[0, 1]$ corresponding to fixed angles ($0^\circ, 60^\circ, 120^\circ, 180^\circ, 240^\circ, 300^\circ$).
* **Target Hand-off Interface:** Passed to `generate_geometry(..., input_as_factors=True)` in `src/geometry_engine` to be converted to actual radii and rasterized.

---

## 7. Engine Class Architecture & UML

```mermaid
classDiagram
    class CorrectionFactorToRadiusRangePredictor {
        +weights_path : str
        +mode : str
        +config : dict
        +device : torch.device
        +gnn_layers : torch.nn.ModuleList
        +mlp_layers : torch.nn.Sequential
        +__init__(weights_path: str, mode: str, config_path: str, **kwargs)
        +forward(x: torch.Tensor, edge_index: torch.Tensor) torch.Tensor
        +prepare_graph_input(payload_coords: np.ndarray, constraint_coords: np.ndarray, boundary_coords: np.ndarray)$ Tuple[torch.Tensor, torch.Tensor]
        +get_weights_vector() np.ndarray
        +set_weights_vector(weights: np.ndarray) void
        +save_weights(path: str) void
        +load_weights(path: str) void
        +load_geometry_and_simulation(geometry_id: int) Tuple
        +predicted_values(geometry_id: int, payload_coords: np.ndarray, constraint_coords: np.ndarray, boundary_coords: np.ndarray) np.ndarray
        -_build_network() void
    }
```

---

## 8. Study Directory Structure & Weight Persistence

Weights and predictions are persistent within study folders:
```
data/DeepLearning/weight_study_<N>/
├── config.yaml
├── weights/
│   └── best_weights.pt
├── geometry/
│   └── geometries.json       # Stores the inputs and predicted correction factors per epoch
└── simulation/
    └── *.dat
```

### Example of `geometries.json`
```json
[
  {
    "id": 1,
    "input": {
      "payload_coords": [[0.4, 0.6], [0.6, 0.6], [0.6, 0.4], [0.4, 0.4]],
      "constraint_coords": [[0.2, 0.8], [0.8, 0.8], [0.8, 0.2], [0.2, 0.2]],
      "boundary_coords": [[0.0, 1.5], [3.0, 1.5], [3.0, 0.0], [0.0, 0.0]]
    },
    "epochs": [
      {
        "epoch": 1,
        "predicted_factors": [0.51, 0.48, 0.62, 0.55, 0.45, 0.50]
      }
    ]
  }
]
```

---

## 9. Model Architecture Definition (YAML Configuration)

```yaml
# config.yaml configuration setup
architecture:
  gnn:
    conv_type: "GCNConv"
    input_features: 3
    hidden_channels: [16, 32]
    dropout: 0.0
    pooling: "global_mean_pool"
    
  mlp:
    hidden_channels: [16]
    activation: "ReLU"
    output_features: 6
    predict_factors: true  # Activates Sigmoid decoding tail
```

---

## 10. Code Example: GNN Inference Flow

```python
from src.aerodynamic_optimizer.control_parameters_predictor.CorrectionFactorToRadiusRangePredictor import CorrectionFactorToRadiusRangePredictor

# Initialize Predictor
predictor = CorrectionFactorToRadiusRangePredictor(
    weights_path="data/DeepLearning/weight_study_1",
    mode="learning",
    config_path="src/aerodynamic_optimizer/control_parameters_predictor/config.yaml"
)

# Run Inference
factors = predictor.predictedValues(
    geometryID=1,
    payload_coords=payload,
    constraint_coords=constraint,
    boundary_coords=boundary
)
print(f"Correction factors in [0, 1]: {factors}")
```

```mermaid
graph TD
    classDef tensor fill:#2d3436,stroke:#74b9ff,stroke-width:2px,color:#fff;
    classDef op fill:#0984e3,stroke:#0984e3,stroke-width:2px,color:#fff;
    classDef pool fill:#d63031,stroke:#d63031,stroke-width:2px,color:#fff;

    X["x: Node Embeddings<br/>[12, 3]"]:::tensor
    GNN["GNN Convolutional Layers"]:::op
    Pool["global_mean_pool"]:::pool
    MLP["MLP Linear Projection"]:::op
    Sigmoid["Sigmoid Activation"]:::op
    Out["Correction Factors [0, 1]<br/>(6 Node Offsets)"]:::tensor

    X --> GNN --> Pool --> MLP --> Sigmoid --> Out
```

---

## 11. Visual Explanation & Interactive Tool

To aid in presentations, documentation reviews, and debugging, we have generated visual assets:

* **Dark-Themed Schematic:** [correction_concept_dark.png](visual/correction_concept_dark.png) (Ideal for dark presentation slides)
* **Light-Themed Schematic:** [correction_concept_light.png](visual/correction_concept_light.png) (Ideal for documents or light slides)
* **Morphing Animation:** [correction_concept.gif](visual/correction_concept.gif) (Visualizes compliance bounds during search oscillations)
* **Interactive HTML Dashboard:** [interactive_explanation.html](visual/interactive_explanation.html) (Allows manual adjustment of GNN output factors and shows real-time mathematical calculations)

### Core Geometric Mapping Logic
1. **Centroid $(0,0)$** acts as the center of radial projection.
2. For each node angle $\theta_i$, a ray is cast.
3. The ray's intersection with the inner solid **Payload Box** defines the lower boundary limit $r_{min, i}$. This guarantees the generated fairing never slices into the payload.
4. The ray's intersection with the outer **Constraint Box** defines the upper boundary limit $r_{max, i}$. This guarantees the fairing never violates aerodynamic blockage parameters.
5. The GNN+MLP outputs a correction factor $f_i \in [0, 1]$ (enforced via Sigmoid).
6. The actual radius $r_i$ is mapped linearly along the ray within the safe zone $[r_{min, i}, r_{max, i}]$ via:
   $$r_i = r_{min, i} + f_i \times (r_{max, i} - r_{min, i})$$
7. This mathematically guarantees that no matter what values the GNN predicts, the shape is **always** valid and collision-free, resolving the flat-landscape optimization problem associated with hard-clipping.

