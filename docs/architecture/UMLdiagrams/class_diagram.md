# Package Class Diagram

Acyclic, contract-driven UML class diagram for the refactored `aerodynamic_optimizer` package.

> **Shared Data Contracts (`aerodynamic_optimizer/contracts.py`):**
> Pure `@dataclass` transfer objects shared across module boundaries: `DomainBounds`, `DesignCase`, `GeometryResult`, `FlowFrame`, `SimulationOutput`, and `TrainingSnapshot`.

```mermaid
classDiagram
    direction TB

    namespace Core {
        class OptimizationOrchestrator {
            +float PENALTY_SCORE
            +Path study_dir
            +Path workspace_base
            +DomainBounds domain_bounds
            +ControlParametersPredictor predictor
            +GeometryEngine geometry_engine
            +SimulationEngine simulation_engine
            +PhysicsCoefficientEngine physics_engine
            +CMAESOptimizer optimizer
            +BaseTrainingMonitor monitor
            +train(max_generations, popsize, sigma0, seed) ndarray
            +infer(unseen_payload_coords, unseen_constraint_coords, unseen_boundary_coords, output_pgm_path, weights_path) Dict
        }

        class CMAESOptimizer {
            +ndarray x0
            +float sigma0
            +int popsize
            +float penalty_score
            +optimize(evaluate_population_fn, max_generations, generation_callback) ndarray
        }
    }

    namespace Predictor {
        class ControlParametersPredictor {
            +str mode
            +Dict config
            +prepare_graph_input(payload, constraint, boundary)$ Tuple
            +forward(x, edge_index) Tensor
            +predicted_values(geometry_id, payload, constraint, boundary) ndarray
            +get_weights_vector() ndarray
            +set_weights_vector(weights) None
            +save_weights(path) None
            +load_weights(path) None
        }

        class CorrectionFactorToRadiusRangePredictor {
            +GeometryEngine geometry_engine
            +predicted_values(geometry_id, payload, constraint, boundary) ndarray
            -_build_network() None
        }
    }

    namespace Geometry {
        class GeometryEngine {
            +int num_nodes
            +DomainBounds domain_bounds
            +compute_radial_bounds(payload_coords, constraint_coords, domain_bounds) Tuple
            +build_fairing(payload_coords, constraint_coords, predicted_radii, domain_bounds, output_filename) GeometryResult
        }
    }

    namespace Simulation {
        class SimulationEngine {
            +BaseSimulationSolver solver
            +BaseWorkspaceManager workspace_manager
            +BaseTrainingMonitor monitor
            +Path base_path
            +int max_workers
            +check_all_simulations() Dict
            +run_all_simulations() Dict
        }

        class BaseSimulationSolver {
            <<Abstract>>
            +build_solver()* bool
            +run_simulation(case_file)* int
            +parse_domain_bounds(template_path)* Dict
            +prepare_case(workspace_dir, template_path, geometry_mask, geometry_filename)* Path
            +get_progress(workspace_dir, case_file)* float
            +get_output_dir(workspace_dir, case_file)* Path
            +get_case_file_pattern() str
            +has_valid_output(workspace_dir, case_file) bool
            +get_input_patterns() List~str~
            +read_results(output_dir, time_slice_start, time_slice_end, last_only) SimulationOutput
        }

        class FluidchenSolver {
            +Path build_path
            +Path source_path
            +parse_vtk_file(file_path)$ FlowFrame
            +read_results(output_dir, time_slice_start, time_slice_end, last_only) SimulationOutput
        }

        class SU2Solver {
            +Path local_bin_dir
            +parse_history_file(file_path)$ ndarray
            +read_results(output_dir, time_slice_start, time_slice_end, last_only) SimulationOutput
        }

        class BaseWorkspaceManager {
            <<Abstract>>
            +scan_workspaces(base_path)* List~Path~
            +is_out_of_sync(workspace_dir, solver)* bool
            +update_sync_state(workspace_dir, status)* None
        }

        class LocalWorkspaceManager {
            +str sync_filename
            +List~str~ input_patterns
            +compute_inputs_hash(workspace_dir) str
            +is_out_of_sync(workspace_dir, solver) bool
        }
    }

    namespace Physics {
        class PhysicsCoefficientEngine {
            +float fluid_density
            +Optional~float~ ref_area
            +float time_slice_start
            +float time_slice_end
            +float penalty_score
            +BaseSimulationSolver solver
            +compute_cd(sim_output, debug_output_dir) float
            +evaluate_frame(frame) float
            +calculate_coefficient(simulation_dir, debug_last_only, debug_output_dir) float
        }
    }

    namespace Monitoring {
        class BaseTrainingMonitor {
            <<Abstract>>
            +on_sim_start(tasks)* None
            +on_sim_progress(task_id, progress, status)* None
            +on_sim_finish()* None
            +on_training_update(snapshot) None
        }

        class ConsoleMonitor {
            +on_sim_start(tasks) None
            +on_sim_progress(task_id, progress, status) None
            +on_sim_finish() None
        }

        class RichTUIMonitor {
            +on_sim_start(tasks) None
            +on_sim_progress(task_id, progress, status) None
            +on_sim_finish() None
            +on_training_update(snapshot) None
        }
    }

    ControlParametersPredictor <|-- CorrectionFactorToRadiusRangePredictor
    BaseSimulationSolver <|-- FluidchenSolver
    BaseSimulationSolver <|-- SU2Solver
    BaseWorkspaceManager <|-- LocalWorkspaceManager
    BaseTrainingMonitor <|-- ConsoleMonitor
    BaseTrainingMonitor <|-- RichTUIMonitor

    OptimizationOrchestrator o-- ControlParametersPredictor : predicts radii
    OptimizationOrchestrator o-- GeometryEngine : builds fairings
    OptimizationOrchestrator o-- SimulationEngine : executes CFD
    OptimizationOrchestrator o-- PhysicsCoefficientEngine : evaluates Cd
    OptimizationOrchestrator o-- CMAESOptimizer : evolves weights
    OptimizationOrchestrator o-- BaseTrainingMonitor : pushes TrainingSnapshot

    CorrectionFactorToRadiusRangePredictor --> GeometryEngine : compute_radial_bounds()
    SimulationEngine o-- BaseSimulationSolver
    SimulationEngine o-- BaseWorkspaceManager
    SimulationEngine o-- BaseTrainingMonitor
    LocalWorkspaceManager ..> BaseSimulationSolver : has_valid_output()
    PhysicsCoefficientEngine o-- BaseSimulationSolver : read_results()
```
