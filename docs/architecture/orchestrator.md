# Pipeline Orchestration Architecture

This document details the architectural design for coordinating the different components of the **CFD Project Optimizer**. To maintain a clean separation of concerns, the execution control is divided into a library component (the **Orchestrator**) and an executable CLI entry point (**Main**).

---

## 1. Structural Overview & Execution Modes

The codebase operates in two distinct phases: **Phase 1: GNN Training (Off-line Deep Neuroevolution)** and **Phase 2: User Inference (Real-Time Application)**.

### Mode A: Off-line GNN Training (HPC Execution)
Rather than optimizing a single shape, the Covariance Matrix Adaptation Evolution Strategy (CMA-ES) is used to optimize the **weight tensors of the Neural Generator (GNN/MLP)**. The GNN's fitness is evaluated across a dataset of $M$ payload polygons by measuring the average drag coefficient of the generated fairings.

```mermaid
graph TD
    A["main.py (CLI entry)"] -->|Initializes & runs| B["OptimizationOrchestrator (orchestrator.py)"]
    
    subgraph ModeA["Mode A: GNN Neuroevolution Training (Loop)"]
        B -->|Initialize| CMA["CMA-ES Loop     (Generates new weights for GNN+MLP)"]
        
        %% Forking the batch processing of M cases
        CMA -->|Evaluate dataset in parallel| Case1["Training Case 1 (Polygon M_1)"] --> GNN1["GNN/MLP Model (Param Predictor)"]
        CMA -->|Evaluate dataset in parallel| Case2["Training Case 2 (Polygon M_2)"] --> GNN2["GNN/MLP Model(Param Predictor)"]
        CMA -->|...| CaseDots["..."]-->|...| GNN_dots["..."]
        CMA -->|Evaluate dataset in parallel| CaseM["Training Case M (Polygon M_M)"] --> GNNM["GNN/MLP Model(Param Predictor)"]


        
        GNN1 -->|Generate shape| GE1["GeometryEngine"]
        GNN2 -->|Generate shape| GE2["GeometryEngine"]
        GNN_dots --> GEDots["..."]
        GNNM -->|Generate shape| GEM["GeometryEngine"]
        
        GE1 -->|Export mask 1| S1["CFD Solver Process 1"]
        GE2 -->|Export mask 2| S2["CFD Solver Process 2"]
        GEDots --> SDots["..."]
        GEM -->|Export mask M| SM["CFD Solver Process M"]
        
        %% Merging parallel solver processes
        S1 -->|Drag Cd_1| PE["PhysicsCoefficientEngine"]
        S2 -->|Drag Cd_2| PE
        SDots --> PE
        SM -->|Drag Cd_M| PE
        
        PE -->|Calculate average drag fitness| B
        B -->|Update Covariance & Mean| CMA
        CMA -->|On Convergence| SaveModel["Save optimized GNN weights (theta_opt)"]
    end
```

> [!NOTE]
> **Implementation Note on CFD Solver Processes:** While the flowchart visualizes `CFD Solver Process 1` through `CFD Solver Process M` as separate conceptual streams, they are executed as a single, highly parallelized MPI batch process (refer to the sequence diagram in Section 3). The orchestrator writes all $M$ masks to disk and runs one single `mpirun` command to evaluate them concurrently.



### Mode B: Real-Time Inference (Zero-Shot Fairing)
Once the neural generator model is trained, the optimizer loop and heavy fluid simulations are bypassed. The frozen GNN directly predicts the optimal shape control parameters (or density maps) for any new payload polygon instantly.

```mermaid
graph TD
    A["main.py (CLI entry)"] -->|Loads theta_opt & runs| B["OptimizationOrchestrator (orchestrator.py)"]
    
    subgraph ModeB["Mode B: User Inference (Fast Path)"]
        B -->|1. Unseen payload polygon| FGNN["Trained GNN/MLP"]
        FGNN -->|2. Predict optimal parameters| GE2["GeometryEngine"]
        GE2 -->|3. Export binary mask - Logical OR| Solver2["C++ CFD Solver (Fluidchen)"]
        Solver2 -->|4. Solve flow| PE2["PhysicsCoefficientEngine"]
        PE2 -->|5. Extract Cd| End["6. Output shape and Cd"]
    end
```

---

## 2. Component Roles

### 🚀 `main.py`
The CLI script at the project root.
* **Duties**:
  * Parses arguments (e.g., selection between `--mode train` and `--mode predict`).
  * Loads configurations and initializes logging.
  * Instantiates the orchestrator and triggers the correct mode execution.

### ⚙️ `src/aerodynamic_optimizer/orchestrator.py`
Contains the `OptimizationOrchestrator` class which acts as the central execution engine.
* **Duties**:
  * Coordinates GNN model instantiation and weight loading.
  * Manages the training and inference execution modes.
  * Directs file I/O (exporting payload binary matrices, running C++ solver MPI processes, invoking parser and evaluator).

```mermaid
classDiagram
    class OptimizationOrchestrator {
        +float PENALTY_SCORE
        +Path workspace_base
        +Path study_dir
        +List training_dataset
        +Path base_dat_template
        +Dict domain_bounds
        +int num_nodes
        +int max_workers
        +ControlParametersPredictor predictor
        +SimulationEngine simulation_engine
        +PhysicsCoefficientEngine physics_engine
        +CMAESOptimizer optimizer
        +__init__(study_dir: str, training_dataset: List, predictor: torch.nn.Module, simulation_engine: SimulationEngine, physics_engine: PhysicsCoefficientEngine, optimizer: CMAESOptimizer, num_nodes: int, seed: int)
        +train(max_generations: int, popsize: int, sigma0: float) List~float~
        +infer(unseen_payload_coords: np.ndarray, unseen_constraint_coords: np.ndarray, unseen_boundary_coords: np.ndarray, output_pgm_path: str, weights_path: str) None
        -_rasterize_polygon_to_pgm(polygon_coords: np.ndarray, output_path: Path) None
        -_evaluate_batch_callback(weight_population: List~np.ndarray~) List~float~
    }
```

### 🧠 `ControlParametersPredictor` (`src/aerodynamic_optimizer/control_parameters_predictor/`)
The GNN/MLP model implementation.
* **Role**:
  * Receives payload polygons as inputs.
  * Predicts shape control points (or density maps) that minimize aerodynamic drag while strictly satisfying physical packaging constraints (boolean operations).

---

## 3. Data Flow Diagrams

### Mode A: Training & Optimization Loop (Deep Neuroevolution)
In this loop, the optimizer evaluates populations of neural network weights across $M$ training polygons to minimize the average drag coefficient.

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant CMA as CMA-ES Optimizer
    participant Net as GNN/MLP Tensors
    participant GE as GeometryEngine
    participant Solver as "CFD Solver (Fluidchen MPI)"
    participant PE as PhysicsCoefficientEngine
    
    loop For each generation
        CMA->>O: Propose population of weight vectors
        loop For each candidate weight vector 'i'
            O->>Net: Inject weight vector 'i'
            loop For each training payload 'j' of M
                O->>Net: Pass payload polygon 'j'
                Net-->>O: Predict control points / density map
                O->>GE: Generate spline & apply logical OR with payload
                GE-->>O: Return binary matrix (solid/fluid)
            end
            O->>Solver: Run parallel solvers via MPI (e.g., 1 core per shape)
            Solver-->>O: Output VTK files
            O->>PE: Extract M drag coefficients (Cd)
            PE-->>O: Return Cd values
            O->>O: Compute average Cd (Fitness of weight 'i')
        end
        O->>CMA: Feed fitness scores back
        CMA->>CMA: Update covariance matrix and mean
    end
```

### Mode B: Inference (Trained Flow)
Given a new, unseen payload polygon, the trained GNN predicts the optimal aerodynamic fairing parameters instantly in a zero-shot fashion.

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant Net as "Trained GNN/MLP (theta_opt)"
    participant GE as GeometryEngine
    participant Solver as "CFD Solver (Fluidchen)"
    participant PE as PhysicsCoefficientEngine
    
    O->>Net: Pass unseen payload polygon
    Net-->>O: Predict optimal control parameters / density map
    O->>GE: Construct fairing & apply logical OR with payload
    GE-->>O: Return binary matrix (solid/fluid)
    O->>Solver: Run validation CFD simulation
    Solver-->>O: Output VTK files
    O->>PE: Extract validation drag coefficient (Cd)
    PE-->>O: Return Cd value
    O->>O: Output final optimal shape coordinates & Cd performance
```

---

## 4. Advantages of this Design

* **Zero-Shot Inference**: By using CMA-ES to optimize neural network weights off-line, runtime evaluation for any new geometry does not require iterative simulation or optimization.
* **Batch Optimization via MPI**: The orchestrator leverages MPI parallelization to evaluate the GNN's performance on $M$ geometries simultaneously, speeding up neuroevolution.
* **Strict Packaging Enforcement**: The `GeometryEngine` applies boolean logical OR constraints to guarantee that the payload is fully contained within the generated fairing, satisfying geometry constraints.

---

## 5. Orchestrator Test

The test `tests/orchestrator/test_orchestrator.py` verifies that the main Python components of the optimization pipeline are connected correctly.

It uses a realistic `ChannelWithObstacle_C1` configuration:

- Physical domain: $10 \times 2$ m
- Interior grid: $100 \times 20$ cells
- PGM grid including ghost cells: $102 \times 22$
- A rectangular payload surrounded by a larger constraint region

### Test Scope

The following components execute their real implementations:

- `OptimizationOrchestrator`
- `ControlParametersPredictor`, including the GNN forward pass
- Polygon-to-PGM rasterization
- `GeometryEngine`
- CMA-ES ask/evaluate/tell loop
- Creation of simulation workspaces and geometry files

The expensive external components are mocked:

- `SimulationEngine.run_all_simulations()`: no MPI processes or Fluidchen executions are started.
- `PhysicsCoefficientEngine.calculate_coefficient()`: predefined drag coefficients are returned because no VTK files are generated.

Therefore, this is an **integration test of the Python pipeline**, rather than a validation of the CFD solver or the computed aerodynamic coefficients.

### Verified Behaviour

| Test area | Verification |
|---|---|
| Predictor initialization | The predictor is created in `learning` mode. |
| Model parameters | The predictor exposes a non-empty, one-dimensional weight vector. |
| Grid rasterization | The generated PGM dimensions are `(imax + 2) × (jmax + 2)`, including Fluidchen ghost cells. |
| Geometry constraints | The rasterized payload lies inside the constraint region. |
| Batch evaluation | Two candidate weight vectors produce two finite fitness scores. |
| Workspace generation | Every candidate receives a `geometry.pgm` and `fluidchen.dat` file. |
| Failure handling | A failed simulation receives the penalty fitness value `100.0`. |
| CMA-ES connection | One complete CMA-ES generation with a population of two candidates runs successfully. |
| Final geometry | The generated fairing fully encloses the original payload. |
| Visual inspection | A debug plot of the payload, constraint region, control points, spline, and final mask is generated. |

---

## 6. Training Terminal User Interface (TUI) Dashboard

To monitor GNN training in real-time, the orchestrator features a Terminal User Interface (TUI) constructed using the `rich` library. This dashboard runs during **Phase 1: GNN Training** and is divided into a static information block at the top and a dynamic process list at the bottom.

### Static Dashboard Section
Provides high-level metadata about the ongoing search and optimization:
* **Hardware Info**: Shows whether calculations are running on the `cpu` or a CUDA `gpu` device.
* **GNN Architecture Output**: Displays the count of radial parameters the GNN is outputting (e.g., 12 nodes).
* **Epoch (Generation) Count**: The current CMA-ES generation number versus the max generations.
* **Active Candidate**: The candidate index currently being evaluated in the population (e.g., Candidate 1 of 2).
* **CMA-ES Learning Step (Sigma)**: The current mutation scale factor `sigma` showing search step size/convergence.
* **Epoch Duration**: Real-time timer tracking elapsed seconds/minutes on the current epoch.
* **Best Fitness ($C_d$)**: The overall best (lowest) drag coefficient achieved by any candidate weights configuration so far.

### Dynamic Execution Monitor
Shows the parallel execution flow of the C++ Fluidchen simulation batch:
* **Active Simulations Table**: Live grid showing each parallel workspace directory (e.g., `run_0`, `run_1`).
* **Progress Bars**: Dynamic percentage completion bars showing solver progression based on the count of output `.vtk` files generated by Fluidchen.
* **Status Flags**: Live indicators of each simulation process (`Queued`, `Running`, `Success`, or `Failed`).
