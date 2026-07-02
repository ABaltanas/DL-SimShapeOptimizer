# Technical Specification: Neural Control Parameters Predictor

## 1. High-Level Overview

* **Module Name:** `src/aerodynamic_optimizer/control_parameters_predictor/ControlParametersPredictor.py`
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
> 
> **Scaling Equivalence:** Because inputs are scaled dynamically relative to the domain boundary height (by dividing all coordinates by $H = Y_{boundary\_top} - Y_{boundary\_bottom}$), passing raw physical coordinates (e.g., height = `1.5`) or pre-scaled relative coordinates (where height = `1.0`) is mathematically identical. Both approaches yield the exact same dimensionless tensor representations.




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
 
---

```

**C. Graph Construction & Input Preprocessing:**

To bridge the gap between raw spatial dimensions and GNN features, a static preprocessor converts the coordinates into the 12-node graph:

1. **Adimensionalization (Scaling):**
   The coordinates $(X,Y)$ are scaled based on the vertical height span of the wind tunnel boundaries:
   $$H = Y_{boundary\_top} - Y_{boundary\_bottom}$$
   $$X_{scaled} = \frac{X}{H}, \quad Y_{scaled} = \frac{Y}{H}$$

2. **Node Features Sequence Assembly:**
   We append a type identifier feature to distinguish physical constraints ($0.0$ for Payload, $1.0$ for Constraint, $2.0$ for Domain boundary). The 12 nodes are sequenced as follows:
   * **Nodes 0–3:** Payload vertices ($x_{scaled}, y_{scaled}, 0.0$)
   * **Nodes 4–7:** Constraint volume vertices ($x_{scaled}, y_{scaled}, 1.0$)
   * **Nodes 8–11:** Boundary tunnel vertices ($x_{scaled}, y_{scaled}, 2.0$)
   
   These are concatenated into a PyTorch Tensor `x` of shape `[12, 3]`.

3. **Static Graph Topology (`edge_index`):**
   Because the configuration of vertices (Payload, Constraint, and domain boundary corners) is fixed, the connectivity is constant. The edges `edge_index` are predefined statically (both directions included for undirected processing):
   * **Intra-group loops (closed curves):**
     * Payload loop: `(0,1), (1,2), (2,3), (3,0)`
     * Constraint loop: `(4,5), (5,6), (6,7), (7,4)`
     * Boundary loop: `(8,9), (9,10), (10,11), (11,8)`
   * **Inter-group corner-wise connections:**
     * Corner TL: `(8,4)` and `(4,0)`
     * Corner TR: `(9,5)` and `(5,1)`
     * Corner BR: `(10,6)` and `(6,2)`
     * Corner BL: `(11,7)` and `(7,3)`

4. **Preprocessor Interface:**
   The `ControlParametersPredictor` class provides a static helper method to construct these:
   ```python
   @staticmethod
   def prepare_graph_input(
       payload_coords: np.ndarray,      # Shape [4, 2]
       constraint_coords: np.ndarray,   # Shape [4, 2]
       boundary_coords: np.ndarray,     # Shape [4, 2]
   ) -> Tuple[torch.Tensor, torch.Tensor]:
       """Normalizes inputs and outputs (x, edge_index)."""
   ```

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

---

## 7. Engine Class Architecture & UML

To operationalize the GNN+MLP model, the `ControlParametersPredictor` class handles model building, weight manipulation (getting/setting weights for CMA-ES), mode management, and serialization.

```mermaid
classDiagram
    class ControlParametersPredictor {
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
        +load_geometry_and_simulation(geometry_id: int, geometry_path: str, dat_path: str) Tuple
        +predicted_values(geometry_id: int, payload_coords: np.ndarray, constraint_coords: np.ndarray, boundary_coords: np.ndarray) np.ndarray
        +predictedValues(geometry_id: int, payload_coords: np.ndarray, constraint_coords: np.ndarray, boundary_coords: np.ndarray) np.ndarray
        -_build_network() void
    }
```

### Key Class Methods:
* **`__init__(self, weights_path: Optional[str] = None, mode: str = "execution", config_path: Optional[str] = None, **kwargs)`**: Initializes the predictor class, builds the network layers based on the GNN/MLP configuration, sets the target device, and loads weights if appropriate. In `"learning"` mode, `weights_path` is strictly required and the corresponding study directory must already exist; otherwise, it raises a `FileNotFoundError`.
* **`forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor`**: Runs the forward propagation, computing node embeddings, globally pooling them, and predicting the 6 parameters.
* **`prepare_graph_input(payload_coords: np.ndarray, constraint_coords: np.ndarray, boundary_coords: np.ndarray)`**: *(Static Method)* Normalizes coordinates via adimensionalization scaling, constructs node type feature sequences, and yields `x` and `edge_index` with predefined static topology.
* **`get_weights_vector(self) -> np.ndarray`**: Flattens all trainable parameters of the model (weights and biases) into a single 1D NumPy array. Needed by CMA-ES optimizer for population evaluations.
* **`set_weights_vector(self, weights: np.ndarray) -> None`**: Takes a flat 1D NumPy array of weights (proposed by CMA-ES), reconstructs the state tensors, and loads them into the PyTorch layers. Strictly throws a `PermissionError` if not in `'learning'` mode.
* **`save_weights(self, path: Optional[str] = None) -> None`**: Saves the state dict to disk. If no path is specified, it defaults to the path specified in `weights_path` or a timestamped file under `data/DeepLearning/weights/`. Strictly throws a `PermissionError` if not in `'learning'` mode.
* **`load_weights(self, path: str) -> None`**: Loads state dictionary from the specified file.
* **`load_geometry_and_simulation(self, geometry_id: Optional[int] = None, geometry_path: Optional[str] = None, dat_path: Optional[str] = None) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], str]`**: Loads continuous spatial geometry coordinates (payload, constraint box, tunnel boundary) and the path to the Fluidchen solver `.dat` configuration file. In `'learning'` mode, it uses `geometry_id` to query `geometries.json` under the study directory and automatically copies/reads the `.dat` file from the study's `simulation/` directory. In `'execution'` mode, it requires explicit `geometry_path` and `dat_path` arguments.
* **`predicted_values(self, geometry_id: Optional[int] = None, payload_coords: Optional[np.ndarray] = None, constraint_coords: Optional[np.ndarray] = None, boundary_coords: Optional[np.ndarray] = None, **kwargs) -> np.ndarray`**: Runs forward GNN inference on the geometry. In `"learning"` mode, it automatically updates/appends the prediction results inside the study's `geometry/geometries.json` file under the target geometry's `epochs` array section, using either the custom `epoch`/`epoch_num` parameter passed via keyword arguments or defaulting to auto-incrementing. In `"execution"` mode, it does not modify any files on disk. Returns the predicted radial parameters as a flat NumPy array.
* **`predictedValues(self, *args, **kwargs) -> np.ndarray`**: Alias for `predicted_values` supporting camelCase syntax.

---

## 8. Study Directory Structure & Weight Persistence

To facilitate reproducible neuroevolution runs and structured evaluations, model outputs are dynamically organized into unique study directories (`data/DeepLearning/weight_study_<N>`). 

### Study Directory Internal Layout:
```
data/DeepLearning/weight_study_<N>/
├── config.yaml               # Model architecture definition file (YAML format)
├── weights/
│   └── best_weights.pt       # Trained neural network model checkpoints
├── geometry/
│   └── geometries.json       # Holds all input geometries, their IDs, and their predicted radii per epoch
├── simulation/
│   └── *.dat                 # The raw Fluidchen configuration file used for the study (.dat format)
└── plots/
    ├── geometry/
    │   └── geometry_<ID>.png # Scaled visualization plot of the input geometry (with Node ID labels)
    └── results/
        └── *.png             # Plots representing training evolution KPIs
```

### Folder/File Descriptions:
* **`config.yaml`**: The model structural architecture definition file. Stored automatically upon initializing the study in `'learning'` mode, enabling `'execution'` mode to auto-resolve and load the correct model configuration from the study directory without requiring manual path specifications.
* **`weights/`**: Stores neural network model weights/checkpoints.
* **`geometry/geometries.json`**: A unified JSON file containing the continuous spatial input coordinates for the payload, constraint volume, and wind tunnel boundaries alongside the predicted radial output parameters per epoch for each geometry, indexed by geometry ID.

  ### Example of `geometries.json`
  ```json
  [
    {
      "id": 1,
      "input": {
        "payload_coords": [
          [0.4, 0.6],
          [0.6, 0.6],
          [0.6, 0.4],
          [0.4, 0.4]
        ],
        "constraint_coords": [
          [0.2, 0.8],
          [0.8, 0.8],
          [0.8, 0.2],
          [0.2, 0.2]
        ],
        "boundary_coords": [
          [0.0, 1.5],
          [3.0, 1.5],
          [3.0, 0.0],
          [0.0, 0.0]
        ]
      },
      "epochs": [
        {
          "epoch": 1,
          "predicted_radii": [0.124, 0.256, 0.312, 0.288, 0.185, 0.095]
        },
        {
          "epoch": 2,
          "predicted_radii": [0.131, 0.248, 0.305, 0.291, 0.192, 0.102]
        }
      ]
    },
    {
      "id": 2,
      "input": {
        "payload_coords": [
          [0.35, 0.7],
          [0.65, 0.7],
          [0.65, 0.3],
          [0.35, 0.3]
        ],
        "constraint_coords": [
          [0.15, 0.9],
          [0.85, 0.9],
          [0.85, 0.1],
          [0.15, 0.1]
        ],
        "boundary_coords": [
          [0.0, 1.5],
          [3.0, 1.5],
          [3.0, 0.0],
          [0.0, 0.0]
        ]
      },
      "epochs": [
        {
          "epoch": 1,
          "predicted_radii": [0.155, 0.221, 0.342, 0.311, 0.203, 0.114]
        }
      ]
    }
  ]
  ```

  ### Structural Details

  1. **id** (Integer): A unique identifier for the specific input geometry.
  2. **input** (Object): Contains the continuous physical spatial coordinates (X, Y) for the graph's nodes:
     * **payload_coords**: $4 \times 2$ list representing the payload vertices in clockwise order (TL, TR, BR, BL).
     * **constraint_coords**: $4 \times 2$ list representing the constraint volume limits.
     * **boundary_coords**: $4 \times 2$ list representing the wind tunnel boundaries (TL, TR, BR, BL).
  3. **epochs** (Array): Logs predictions saved during learning/training epochs:
     * **epoch**: The training epoch or iteration number.
     * **predicted_radii**: An array of 6 non-negative float values representing the predicted radial distance parameters ($r$) at the fixed angles ($0^\circ, 60^\circ, 120^\circ, 180^\circ, 240^\circ, 300^\circ$).
* **`simulation/`**: Holds the raw Fluidchen `.dat` solver configuration file (e.g. `ChannelWithObstacle.dat`) directly. Simulation conditions (such as grid size, initial velocity, viscosity, etc.) are kept here in their native solver format instead of being parsed/stored inside the geometries JSON.
* **`plots/geometry/`**: Contains the plots of each input geometry named `geometry_<ID>.png` displaying relative coordinates and GNN Node IDs.
* **`plots/results/`**: KPI visualization plots tracking optimizer and predictor training progress.

* **Instantiation Study Path:** 
  * Pass the path (e.g. `data/DeepLearning/weight_study_1`) via the `weights_path` constructor argument.
  * In `"learning"` (training) mode, the study directory must already exist. If it does not exist, a `FileNotFoundError` is raised. No auto-creation or auto-incrementing of the study directory name is performed.
  * In `"execution"` mode, the model loads the pre-existing weights located at `<study_path>/weights/best_weights.pt` or from a direct file path.

---

## 9. Instantiation Modes: Learning vs. Execution

The predictor class supports two operational modes passed during initialization via the `mode` parameter:

| Feature / Behavior | Execution Mode (`mode="execution"`) | Learning Mode (`mode="learning"`) |
| :--- | :--- | :--- |
| **Primary Use Case** | Real-Time User Inference (Zero-shot fairing prediction). | GNN Neuroevolution training using CMA-ES. |
| **Weight Loading** | **Required**. Must load verified pre-trained weights (`theta_opt`) from disk. | **Optional**. Can load existing weights to resume training, or initialize randomly. |
| **Gradient Tracking** | Disabled (`torch.no_grad()` active; model in `eval()` mode). | Disabled during evaluation loop (CMA-ES is gradient-free). |
| **Active Methods** | `forward()`, `load_geometry_and_simulation()` | `forward()`, `get_weights_vector()`, `set_weights_vector()`, `save_weights()`, `load_geometry_and_simulation()` |
| **Parameters State** | Frozen. Read-only. Modifications to weights strictly raise a `PermissionError`. | Evolving. Dynamically updated by injecting population weight vectors. |
| **Geometry & CFD Configuration Loading** | Requires explicit `geometry_path` and `dat_path` files. | Loads automatically from the study's `geometries.json` file (by ID) and the `simulation/` directory. |

### Key Differences:
1. **Weight Modification Restriction**:
   In `execution` mode, the model weights are treated as frozen. Calling `set_weights_vector` or `save_weights` will result in a `PermissionError`. In `learning` mode, weight modification is allowed to interface with the CMA-ES optimizer.
2. **Data Loading Interface**:
   In `learning` mode, `load_geometry_and_simulation(geometry_id=ID)` retrieves coordinates directly from the study's `geometry/geometries.json` and takes the `.dat` file directly from the study's `simulation/` directory, avoiding prompting the user or requiring external paths. In `execution` mode, the model does not assume a nested study directory layout and requires explicit paths to the geometry JSON (`geometry_path`) and Fluidchen `.dat` (`dat_path`) files.
3. **Write-Blocking in Execution Mode**:
   In `execution` mode, the model functions as a read-only mathematical function and is strictly blocked from making any modifications or writes to the filesystem (e.g. updating `geometries.json`).
4. **Study Directory Existence**:
   In `learning` mode, the study directory must already exist prior to initialization; otherwise, a `FileNotFoundError` is raised. No auto-creation or automatic folder name indexing is performed.

---

## 10. Model Architecture Definition (YAML Configuration)

### Recommendation: Hybrid YAML Configuration
For defining the GNN+MLP structural architecture, we recommend utilizing a **YAML configuration file** (e.g., `src/aerodynamic_optimizer/control_parameters_predictor/config.yaml`), combined with **dynamic constructor keyword arguments (`**kwargs`)** for overriding config values programmatically (e.g., for sweeps or tests).

#### Why this approach is preferred over constructor arguments alone:
1. **Decoupling and Maintainability:** Keeps the architecture design separated from the logic code, preventing the class constructor signature from bloating with GNN/MLP hyperparameters.
2. **Reproducibility:** The configuration is a single static document that can be checked into git, facilitating trackable experiments.
3. **Orchestrator Integration:** The master pipeline orchestrator can easily read a single config file and distribute it to instances.
4. **Dynamic Overrides:** Python keyword arguments (`**kwargs`) can override default YAML settings on the fly when initializing programmatically in code.

### Proposed YAML Structure (`config.yaml`)

```yaml
# Predictor GNN+MLP Structural Config
architecture:
  gnn:
    conv_type: "GCNConv"          # Supported: GCNConv, SAGEConv, GATConv
    input_features: 3             # Coordinate X, Coordinate Y, Node Type
    hidden_channels: [16, 32]     # Hidden dimensions per GNN layer
    dropout: 0.0                  # Dropout rate for graph layers
    pooling: "global_mean_pool"   # Graph pooling method (mean, max, sum)
    
  mlp:
    hidden_channels: [16]         # MLP decoding hidden layers
    activation: "ReLU"            # Activation: ReLU, SiLU, LeakyReLU
    output_features: 6            # 6 radial control parameters (fixed angles)
```

---

## 11. Code Example: Learning Mode & Graph Inference

The following python snippet demonstrates how the orchestrator/CLI uses the predictor during the CMA-ES training loop (in learning mode) to perform an evaluation step:

```python
import numpy as np
import torch

from src.aerodynamic_optimizer.control_parameters_predictor import (
    ControlParametersPredictor,
)


def run_evaluation_step() -> None:
    """Instantiates the predictor in learning mode, runs a GNN forward pass,
    and updates model weights vector as in the CMA-ES optimization loop.
    """
    # 1. Define raw physical geometries (X, Y vertices)
    # Shape [4, 2] representing corners: TL, TR, BR, BL
    payload_coords: np.ndarray = np.array(
        [[0.4, 0.6], [0.6, 0.6], [0.6, 0.4], [0.4, 0.4]]
    )

    constraint_coords: np.ndarray = np.array(
        [[0.2, 0.8], [0.8, 0.8], [0.8, 0.2], [0.2, 0.2]]
    )

    # Wind tunnel boundaries: top boundary y=1.5, bottom boundary y=0.0
    boundary_coords: np.ndarray = np.array(
        [[0.0, 1.5], [3.0, 1.5], [3.0, 0.0], [0.0, 0.0]]
    )

    # 2. Instantiate the predictor class in learning mode
    config_file: str = (
        "src/aerodynamic_optimizer/control_parameters_predictor/config.yaml"
    )
    predictor = ControlParametersPredictor(
        weights_path="data/DeepLearning/weight_study_1",
        mode="learning",
        config_path=config_file,
    )

    # 3. Perform GNN inference & save prediction outputs internally
    predicted_radii: np.ndarray = predictor.predictedValues(
        geometryID=1,
        payload_coords=payload_coords,
        constraint_coords=constraint_coords,
        boundary_coords=boundary_coords
    )

    print(f"Predicted shape: {predicted_radii.shape}")  # Expected: (6,)
    print(f"Predicted radial parameters: {predicted_radii}")

    # 5. Extract the flat weights vector to pass to the CMA-ES optimizer
    flat_weights: np.ndarray = predictor.get_weights_vector()
    print(f"Number of search parameters (N): {len(flat_weights)}")

    # 6. Inject the updated weights vector proposed by the optimizer back into GNN
    # Mock weight mutation:
    mutated_weights: np.ndarray = (
        flat_weights + 0.01 * np.random.randn(*flat_weights.shape)
    )
    predictor.set_weights_vector(mutated_weights)

    # 7. Persist the best weights checkpoint to disk
    predictor.save_weights()


if __name__ == "__main__":
    run_evaluation_step()
```

```mermaid
graph TD
    classDef tensor fill:#2d3436,stroke:#74b9ff,stroke-width:2px,color:#fff;
    classDef op fill:#0984e3,stroke:#0984e3,stroke-width:2px,color:#fff;
    classDef pool fill:#d63031,stroke:#d63031,stroke-width:2px,color:#fff;

    subgraph "1. Input"
        X["x: Tensor Entrada<br/>[12, 3]"]:::tensor
    end

    subgraph "2. Graph Convolutional Networks (GNN)"
        W1("W_1: Matriz de Pesos<br/>[3, 16]"):::op
        H1["H_1: Tensor Oculto<br/>[12, 16]"]:::tensor
        W2("W_2: Matriz de Pesos<br/>[16, 32]"):::op
        H2["H_2: Tensor Oculto<br/>[12, 32]"]:::tensor

        X -- "Multiplicación + Adyacencia" --> W1
        W1 --> H1
        H1 -- "Multiplicación + Adyacencia" --> W2
        W2 --> H2
    end

    subgraph "3. Global Pooling"
        Pool("global_mean_pool<br/>Media en dim=0"):::pool
        P["x_pooled: Vector Global<br/>[1, 32]"]:::tensor
        
        H2 --> Pool
        Pool --> P
    end
```