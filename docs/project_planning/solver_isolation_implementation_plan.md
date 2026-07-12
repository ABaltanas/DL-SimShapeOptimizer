# CFD Solver Isolation: Implementation & Architecture Plan

This document outlines the refactoring strategy to isolate the CFD Solver from the rest of the **CFD Project Optimizer** pipeline. By decoupling the solver, we ensure that switching between solver packages (e.g., from **Fluidchen** to **OpenFOAM** or a mock solver) requires zero modifications to the core orchestration, geometry, and predictor modules.

---

## 1. High-Level UML Architecture

The redesigned system uses **Dependency Injection (DI)**. The `SimulationEngine` and `OptimizationOrchestrator` interact only with abstract interfaces, allowing solver wrappers to be dynamically injected at runtime.

```mermaid
classDiagram
    direction TB

    %% Core Orchestration
    class OptimizationOrchestrator {
        +study_dir: Path
        +base_dat_template: Path
        +domain_bounds: Dict
        +simulation_engine: SimulationEngine
        +physics_engine: PhysicsCoefficientEngine
        +geometry_engine: GeometryEngine
        +predictor: Module
        +train()
        +infer()
    }

    class SimulationEngine {
        +solver: BaseSimulationSolver
        +workspace_manager: BaseWorkspaceManager
        +progress_printer: BaseProgressPrinter
        +base_path: Path
        +run_all_simulations() Dict
        +check_all_simulations() Dict
    }

    %% Interfaces
    class BaseSimulationSolver {
        <<interface>>
        +build_solver()* bool
        +run_simulation(case_file: Path)* int
        +parse_domain_bounds(template_path: Path)* Dict
        +prepare_case(workspace_dir: Path, template_path: Path, geometry_mask: ndarray, geometry_filename: str)* Path
        +get_progress(workspace_dir: Path, case_file: Path)* float
        +get_output_dir(workspace_dir: Path, case_file: Path)* Path
    }

    class BaseWorkspaceManager {
        <<interface>>
        +scan_workspaces(base_path: Path)* List~Path~
        +is_out_of_sync(workspace_dir: Path)* bool
        +update_sync_state(workspace_dir: Path, status: str)* None
    }

    class BaseProgressPrinter {
        <<interface>>
        +initialize_display(tasks: List~str~)* None
        +update_progress(task_id: int, progress: float, status: str)* None
        +finalize_display()* None
    }

    %% Concrete Implementations (Fluidchen)
    class FluidchenSolver {
        +build_path: Path
        +source_path: Path
        +build_solver() bool
        +run_simulation(case_file: Path) int
        +parse_domain_bounds(template_path: Path) Dict
        +prepare_case(...) Path
        +get_progress(...) float
        +get_output_dir(...) Path
    }

    class LocalWorkspaceManager {
        +sync_filename: str
        +scan_workspaces(base_path: Path) List~Path~
        +is_out_of_sync(workspace_dir: Path) bool
    }

    class MinimalistConsolePrinter {
        +tasks: List~str~
        +update_progress(...) None
    }

    %% Relationships
    OptimizationOrchestrator o-- SimulationEngine : delegates simulation running
    SimulationEngine o-- BaseSimulationSolver : uses solver strategy
    SimulationEngine o-- BaseWorkspaceManager : uses sync strategy
    SimulationEngine o-- BaseProgressPrinter : uses UI strategy

    BaseSimulationSolver <|-- FluidchenSolver : implements
    BaseWorkspaceManager <|-- LocalWorkspaceManager : implements
    BaseProgressPrinter <|-- MinimalistConsolePrinter : implements
```

---

## 2. Data Flow & I/O Flowchart

This flowchart outlines the file I/O operations occurring during a single neuroevolution evaluation iteration. Notice how the **Solver Wrapper** acts as the exclusive translator between generic data types and solver-specific files.

```mermaid
flowchart TD
    %% Dataset Inputs
    subgraph InputFiles ["1. Input Database (Physical Units)"]
        A[("geometries.json")] -->|Payload & Constraint Coordinates| B["OptimizationOrchestrator"]
        C["Case Template Path"] -->|Reference to Baseline Config| B
    end

    %% Shapes & Constraints
    subgraph ShapeGeneration ["2. Shape Generation & Validation"]
        B -->|Inject Weights & Target Polygon| GNN["GNN Predictor"]
        GNN -->|Radii Predictions| GE["GeometryEngine"]
        GE -->|Boolean Intersection & Packaging Checks| GE
        GE -->|"Generic Binary Mask (1=Solid, 0=Fluid)"| B
    end

    %% Solver Translation
    subgraph CasePreparation ["3. Solver Translation & Prep (I/O)"]
        B -->|Pass generic mask & template path| SolverWrapper["BaseSimulationSolver Instance (FluidchenSolver)"]
        
        %% File writing inside workspace
        SolverWrapper -->|Paint boundary conditions & write| GeoFile["Workspace (run_i)/geometry.pgm"]
        SolverWrapper -->|Write case configuration pointing to PGM| CaseFile["Workspace (run_i)/fluidchen.dat"]
        SolverWrapper -->|Clear output directory| OutDir["Workspace (run_i)/fluidchen_Output/"]
    end

    %% Execution and Monitoring
    subgraph SimulationRun ["4. Concurrent Simulation & Monitoring"]
        CaseFile -->|Passed to| SE["SimulationEngine"]
        SE -->|Executes binary in parallel| Processes["Solver Processes (MPI)"]
        
        %% Progress loop
        Processes -->|Write output snapshots| OutDir
        SE -->|Poll get_progress| SolverWrapper
        SolverWrapper -->|Count files / read logs| OutDir
        SolverWrapper -->|Progress %| SE
        SE -->|Update dynamic console bars| TUI["Progress TUI Dashboard"]
    end

    %% Post Processing
    subgraph Grading ["5. Evaluation & Grading"]
        Processes -->|Completion code 0| SE
        SE -->|Scan output directory| SolverWrapper
        SolverWrapper -->|Return output path| OutDir
        OutDir -->|Read output VTK/CSV| Grader["PhysicsCoefficientEngine"]
        Grader -->|Extract Drag Cd| B
        B -->|"Average Cd (Fitness Score)"| CMA["CMA-ES Optimizer"]
    end
```

---

## 3. Interfaces & Refactoring Specifications

### 3.1. `BaseSimulationSolver`
The new solver wrapper interface isolates all file-handling, parsing, and execution configurations:

* `parse_domain_bounds(template_path)`: Opens the case template (file or directory) and returns physical boundaries (`xlength`, `ylength`) and discretization limits (`imax`, `jmax`).
* `prepare_case(workspace_dir, template_path, geometry_mask, geometry_filename)`:
  * Creates directory structures.
  * Translates the generic geometry binary mask (where `1` represents payload/fairing and `0` represents fluid) into the solver's preferred geometry input format (e.g. ASCII PGM with custom boundary flags, STL surface mesh, or blockMesh boundary definitions).
  * Prepares configuration input files pointing to the generated geometry.
* `get_progress(workspace_dir, case_file)`: Queries simulation completion percentage. For Fluidchen, this scans files matching `*.vtk`. For other solvers, this might read completion timestamps or log outputs.
* `get_output_dir(workspace_dir, case_file)`: Directs the `PhysicsCoefficientEngine` to the folder containing simulation snapshots.

### 3.2. Decoupling and Centralizing Geometry Operations (The `GeometryEngine`)
Currently, the geometry pipeline is fragmented and coupled:
1. `orchestrator.py` takes raw coordinate lists from `geometries.json`, scales them to physical bounds, rasterizes them to grid pixels, and writes temporary `.pgm` files (`payload.pgm` and `constraint.pgm`) to disk.
2. `GeometryEngine` reads these `.pgm` files back from disk, extracts grid masks, fits the spline, and converts the final shape into a Fluidchen-specific boundary-painted format (codes `1`, `2`, `3`).
3. `CorrectionFactorToRadiusRangePredictor.py` performs its own duplicate scaling and rasterization of physical coordinates to grid space to calculate radial bounds.

**Refined Architecture:**
* **`GeometryEngine` becomes the Sole Geometry Source of Truth:**
  * It will be initialized with **raw physical coordinates** (from `geometries.json`) and the active **`domain_bounds`** dictionary (`xlength`, `ylength`, `imax`, `jmax`) parsed by the solver.
  * It performs all scaling and rasterization **in-memory**, completely eliminating the slow temporary disk writing/reading of `payload.pgm` and `constraint.pgm` files.
  * It exposes the clean, grid-scaled masks (`payload_mask`, `domain_mask`) and grid dimensions (`ny`, `nx`) to any other module.
  * It returns a clean, solver-agnostic binary mask (where `1` represents the solid fairing/payload structure, and `0` represents the fluid domain).
* **`BaseSimulationSolver` (e.g., `FluidchenSolver`) Wrapper Role:**
  * Receives this clean binary mask from the orchestrator and handles formatting it for the solver (e.g., painting boundary cell codes `1`, `2`, `3` for Fluidchen, or generating surface meshes for other solvers).
* **Decoupling Predictors:**
  * Instead of parsing `.dat` files and doing duplicate scaling, the predictors will simply reference the `GeometryEngine` instance (or be passed the pre-scaled grid bounds and dimensions from it) to perform ray-casting and boundary checks.

---

## 4. Verification & Verification Tests

To verify the refactoring, we will adapt **[tests/simulation_engine/test_simulation_engine.py](file:///home/arturobaltanas/University/CFD_lab/Project_Optimizer/cfd-project-groupf/tests/simulation_engine/test_simulation_engine.py)**:
1. Implement the new interface methods in `MockSolver`.
2. Update mock patch targets to point to the correct locations inside the decoupled files (e.g. `src/aerodynamic_optimizer/simulation_engine/solvers/fluidchen_solver.py` instead of the monolithic `SimulationEngine.py`).
3. Execute the full test suite using `venv/bin/python -m unittest discover tests` to verify integration safety.

---

## 5. Files to Modify

The following files in the project codebase will be modified during the refactoring process:

### 5.1. Refactoring Core Engine & Interfaces
* **[src/aerodynamic_optimizer/simulation_engine/SimulationEngine.py](file:///home/arturobaltanas/University/CFD_lab/Project_Optimizer/cfd-project-groupf/src/aerodynamic_optimizer/simulation_engine/SimulationEngine.py)**: Refactor to be solver-agnostic, and re-export classes from submodules for compatibility.
* **[src/aerodynamic_optimizer/simulation_engine/\_\_init\_\_.py](file:///home/arturobaltanas/University/CFD_lab/Project_Optimizer/cfd-project-groupf/src/aerodynamic_optimizer/simulation_engine/__init__.py)**: Export submodules and `get_solver`.

### 5.2. Refactoring Component Dependencies
* **[src/aerodynamic_optimizer/geometry_engine/GeometryEngine.py](file:///home/arturobaltanas/University/CFD_lab/Project_Optimizer/cfd-project-groupf/src/aerodynamic_optimizer/geometry_engine/GeometryEngine.py)**: Remove Fluidchen-specific PGM boundary painting codes, returning a generic binary numpy array instead.
* **[src/aerodynamic_optimizer/orchestrator.py](file:///home/arturobaltanas/University/CFD_lab/Project_Optimizer/cfd-project-groupf/src/aerodynamic_optimizer/orchestrator.py)**: Remove hardcoded `fluidchen.dat` writing and output stem, calling the active solver wrapper's `prepare_case`, `get_output_dir`, and `parse_domain_bounds` methods instead.
* **[src/aerodynamic_optimizer/control_parameters_predictor/CorrectionFactorToRadiusRangePredictor.py](file:///home/arturobaltanas/University/CFD_lab/Project_Optimizer/cfd-project-groupf/src/aerodynamic_optimizer/control_parameters_predictor/CorrectionFactorToRadiusRangePredictor.py)**: Remove direct parsing of Fluidchen `.dat` files, receiving bounds inside the constructor or method parameters instead.
* **[src/aerodynamic_optimizer/simulation_engine/workspace.py](file:///home/arturobaltanas/University/CFD_lab/Project_Optimizer/cfd-project-groupf/src/aerodynamic_optimizer/simulation_engine/workspace.py)**: Generalize the `compute_inputs_hash` method to scan all input files (or those declared by the active solver) rather than hardcoding `.dat` and `.pgm` file extensions.

### 5.3. Entrypoint Scripts (Injecting Solvers)
* **[scripts/train.py](file:///home/arturobaltanas/University/CFD_lab/Project_Optimizer/cfd-project-groupf/scripts/train.py)**
* **[scripts/run_training.py](file:///home/arturobaltanas/University/CFD_lab/Project_Optimizer/cfd-project-groupf/scripts/run_training.py)**
* **[scripts/run_inference.py](file:///home/arturobaltanas/University/CFD_lab/Project_Optimizer/cfd-project-groupf/scripts/run_inference.py)**
* **[scripts/run_inference_combined.py](file:///home/arturobaltanas/University/CFD_lab/Project_Optimizer/cfd-project-groupf/scripts/run_inference_combined.py)**
* **[scripts/run_scale_study.py](file:///home/arturobaltanas/University/CFD_lab/Project_Optimizer/cfd-project-groupf/scripts/run_scale_study.py)**
* **[scripts/run_factor_scale_study.py](file:///home/arturobaltanas/University/CFD_lab/Project_Optimizer/cfd-project-groupf/scripts/run_factor_scale_study.py)**
* **[scripts/run_factor_scale_study_constant_area.py](file:///home/arturobaltanas/University/CFD_lab/Project_Optimizer/cfd-project-groupf/scripts/run_factor_scale_study_constant_area.py)**

### 5.4. Testing Framework
* **[tests/simulation_engine/test_simulation_engine.py](file:///home/arturobaltanas/University/CFD_lab/Project_Optimizer/cfd-project-groupf/tests/simulation_engine/test_simulation_engine.py)**: Implement `MockSolver` methods and update patch targets.
