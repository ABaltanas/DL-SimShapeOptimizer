# Extensive Project UML & Class Reference

This document provides a comprehensive and detailed UML Class Diagram for all modules within the `src/aerodynamic_optimizer` package. It showcases class architectures, inheritance structures, method interfaces, attributes, and relationships.

---

## 1. Complete Package Class Diagram

The following diagram illustrates all classes within the optimizer project, showing how the orchestration system, GNN network, simulation engine, and physics evaluation engines are coupled.

```mermaid
classDiagram
    direction TB

    %% Classes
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

    class ControlParametersPredictor {
        +str mode
        +device device
        +dict config
        +str study_dir
        +str weights_dir
        +str geometry_dir
        +str simulation_dir
        +str plots_geometry_dir
        +str plots_results_dir
        +str weights_path
        +ModuleList gnn_layers
        +Callable pooling_fn
        +Sequential mlp_layers
        +__init__(weights_path: str, mode: str, config_path: str)
        +forward(x: Tensor, edge_index: Tensor, batch: Tensor) Tensor
        +get_weights_vector() np.ndarray
        +set_weights_vector(weights: np.ndarray) None
        +save_weights(path: str) None
        +load_weights(path: str) None
        +load_geometry_and_simulation(geometry_id: int, geometry_path: str, dat_path: str) Tuple
        +prepare_graph_input(payload_coords: np.ndarray, constraint_coords: np.ndarray, boundary_coords: np.ndarray) Tuple~Tensor_Tensor~$
        +predicted_values(geometry_id: int, payload_coords: np.ndarray, constraint_coords: np.ndarray, boundary_coords: np.ndarray) np.ndarray
        +predictedValues(*args, **kwargs) np.ndarray
        -_setup_study_directory(path: str) None
        -_get_next_study_dir(target_dir: str) str
        -_get_latest_study_dir(base_dir: str) str
        -_build_network() None
    }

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
        -_cardinal_spline(x_pts: np.ndarray, y_pts: np.ndarray, tension: float, n_samples: int) Tuple
        -_calculate_centroid(mask: np.ndarray) Tuple~int_int~
        -_calculate_radial_constraints() np.ndarray
        -_load_pgm(filepath: str) np.ndarray
        -_export_pgm(mask: np.ndarray, filename: str) None
    }

    class CMAESOptimizer {
        +torch.nn.Module model
        +float sigma0
        +int popsize
        +float penalty_score
        +np.ndarray x0
        +cma.CMAEvolutionStrategy es
        +__init__(predictor_model: torch.nn.Module, sigma0: float, popsize: int, penalty_score: float)
        +optimize(evaluate_population_fn: Callable, max_generations: int) np.ndarray
    }

    class SimulationEngine {
        +BaseSimulationSolver solver
        +BaseWorkspaceManager workspace_manager
        +BaseProgressPrinter progress_printer
        +Path base_path
        +int max_workers
        +__init__(solver: BaseSimulationSolver, workspace_manager: BaseWorkspaceManager, progress_printer: BaseProgressPrinter, base_path: Path, max_workers: int)
        +check_all_simulations() Dict~str_str~
        +run_all_simulations() Dict~str_str~
        -_parse_case_params(case_file: Path) Dict~str_str~
    }

    class BaseSimulationSolver {
        <<abstract>>
        +build_solver() bool
        +run_simulation(case_file: Path) int
    }

    class FluidchenSolver {
        +Path build_path
        +Path source_path
        +__init__(build_path: Path, source_path: Path)
        +build_solver() bool
        +run_simulation(case_file: Path) int
    }

    class BaseWorkspaceManager {
        <<abstract>>
        +scan_workspaces(base_path: Path) List~Path~
        +is_out_of_sync(workspace_dir: Path) bool
        +update_sync_state(workspace_dir: Path, status: str) None
    }

    class LocalWorkspaceManager {
        +str sync_filename
        +__init__(sync_filename: str)
        +scan_workspaces(base_path: Path) List~Path~
        +compute_inputs_hash(workspace_dir: Path) str
        +is_out_of_sync(workspace_dir: Path) bool
        +update_sync_state(workspace_dir: Path, status: str) None
    }

    class BaseProgressPrinter {
        <<abstract>>
        +initialize_display(tasks: List~str~) None
        +update_progress(task_id: int, progress: float, status: str) None
        +finalize_display() None
    }

    class MinimalistConsolePrinter {
        +List~str~ tasks
        -_initialized bool
        +__init__()
        +initialize_display(tasks: List~str~) None
        +update_progress(task_id: int, progress: float, status: str) None
        +finalize_display() None
    }

    class PhysicsCoefficientEngine {
        +float fluid_density
        +BaseVtkParser parser
        +BaseCoefficientEvaluator evaluator
        +float time_slice_start
        +float time_slice_end
        +float penalty_score
        +__init__(parser: BaseVtkParser, evaluator: BaseCoefficientEvaluator, fluid_density: float, time_slice_start: float, time_slice_end: float, penalty_score: float)
        +calculate_coefficient(simulation_dir: str, debug_last_only: bool) float
        -_is_diverged(parsed_data: dict) bool
    }

    class BaseVtkParser {
        <<abstract>>
        +parse(file_path: str) dict
    }

    class CustomASCIIParser {
        +parse(file_path: str) dict
    }

    class PyVistaParser {
        +parse(file_path: str) dict
    }

    class BaseCoefficientEvaluator {
        <<abstract>>
        +evaluate(parsed_data: dict, fluid_density: float) float
    }

    class DragCoefficientEvaluator {
        +evaluate(parsed_data: dict, fluid_density: float) float
        -_extract_boundary_drag(points: np.ndarray, pressure: np.ndarray, geometry: np.ndarray) float
    }

    class LiftCoefficientEvaluator {
        +evaluate(parsed_data: dict, fluid_density: float) float
    }

    %% Inheritance
    BaseSimulationSolver <|-- FluidchenSolver
    BaseWorkspaceManager <|-- LocalWorkspaceManager
    BaseProgressPrinter <|-- MinimalistConsolePrinter
    BaseVtkParser <|-- CustomASCIIParser
    BaseVtkParser <|-- PyVistaParser
    BaseCoefficientEvaluator <|-- DragCoefficientEvaluator
    BaseCoefficientEvaluator <|-- LiftCoefficientEvaluator

    %% Composition/Aggregation Relationships
    OptimizationOrchestrator o-- ControlParametersPredictor : aggregates
    OptimizationOrchestrator o-- SimulationEngine : aggregates
    OptimizationOrchestrator o-- PhysicsCoefficientEngine : aggregates
    OptimizationOrchestrator o-- CMAESOptimizer : aggregates

    CMAESOptimizer --> ControlParametersPredictor : drives/mutates

    SimulationEngine *-- BaseSimulationSolver : uses
    SimulationEngine *-- BaseWorkspaceManager : uses
    SimulationEngine *-- BaseProgressPrinter : uses

    PhysicsCoefficientEngine *-- BaseVtkParser : uses
    PhysicsCoefficientEngine *-- BaseCoefficientEvaluator : uses
```

---

## 2. Component Design Specifications

### 🚀 Pipeline Orchestrator
* **Source Code**: [orchestrator.py](file:///home/arturobaltanas/University/CFD_lab/Project_Optimizer/cfd-project-groupf/src/aerodynamic_optimizer/orchestrator.py)
* **Description**: Coordinates all engines. It manages the training loop callback (`_evaluate_batch_callback`) by instantiating the optimizer and passing geometries forward. During inference (`infer`), it loads checkpoints and produces zero-shot results.

### 🧠 Control Parameters Predictor (GNN + MLP)
* **Source Code**: [ControlParametersPredictor.py](file:///home/arturobaltanas/University/CFD_lab/Project_Optimizer/cfd-project-groupf/src/aerodynamic_optimizer/control_parameters_predictor/ControlParametersPredictor.py)
* **Description**: Translates continuous geometries to graphs using `prepare_graph_input`. Evaluates the graph structure to predict radial values. Operates in two distinct modes: `"learning"` (weight tuning via CMA-ES) and `"execution"` (inference only).

### 📐 Geometry Engine
* **Source Code**: [GeometryEngine.py](file:///home/arturobaltanas/University/CFD_lab/Project_Optimizer/cfd-project-groupf/src/aerodynamic_optimizer/geometry_engine/GeometryEngine.py)
* **Description**: Translates polar coordinate predictions to Cartesian coordinates, evaluates closed cardinal splines, and uses morphological operations to generate a binary mask. Applies a Boolean `OR` constraint to guarantee containment of the payload.

### ⚙️ Simulation Engine
* **Source Code**: [SimulationEngine.py](file:///home/arturobaltanas/University/CFD_lab/Project_Optimizer/cfd-project-groupf/src/aerodynamic_optimizer/simulation_engine/SimulationEngine.py)
* **Description**: Handles simulation runs, parallel processing, and workspace synchronizations.
  * **Solvers**: Wraps custom C++ execution wrappers (e.g. `FluidchenSolver`).
  * **Workspace Management**: Checks if files are out-of-sync or modified based on SHA-256 hashes of inputs (`LocalWorkspaceManager`).
  * **Reporting**: Implements cursor-controlled terminal progress updates (`MinimalistConsolePrinter`).

### 📊 Physics Coefficient Engine
* **Source Code**: [PhysicsCoefficientEngine.py](file:///home/arturobaltanas/University/CFD_lab/Project_Optimizer/cfd-project-groupf/src/aerodynamic_optimizer/physics_coefficient_engine/PhysicsCoefficientEngine.py)
* **Description**: Computes aerodynamic coefficients (e.g. `Cd`) over simulation outputs.
  * **Parsers**: Custom ASCII parser (`CustomASCIIParser`) that decodes structured VTK files without external library dependencies.
  * **Evaluators**: Implements boundary-pressure integration algorithms (`DragCoefficientEvaluator`).

### 📈 Weights Optimizer
* **Source Code**: [cmaes_loop.py](file:///home/arturobaltanas/University/CFD_lab/Project_Optimizer/cfd-project-groupf/src/aerodynamic_optimizer/weights_optimizer/cmaes_loop.py)
* **Description**: Implements the derivative-free CMA-ES evolutionary loop. Mutates network weights and processes batch evaluations through the orchestrator.
