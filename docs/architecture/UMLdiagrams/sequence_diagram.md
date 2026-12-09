# End-to-End Sequence Diagrams

Sequence interactions across `CLI`, `OptimizationOrchestrator`, `CMAESOptimizer`, `Predictor`, `GeometryEngine`, `SimulationEngine`/`Solver`, `PhysicsCoefficientEngine`, and `BaseTrainingMonitor` for both **Phase A (Off-line Training)** and **Phase B (Zero-Shot Inference)**.

---

## 1. Phase A — Off-line Deep Neuroevolution Training

```mermaid
sequenceDiagram
    autonumber
    participant CLI as CLI (scripts/train.py)
    participant Orch as OptimizationOrchestrator
    participant CMAES as CMAESOptimizer
    participant Pred as Predictor (GNN+MLP)
    participant Geom as GeometryEngine
    participant Sim as SimulationEngine / Solver
    participant Phys as PhysicsCoefficientEngine
    participant Mon as BaseTrainingMonitor

    CLI->>Orch: train(max_generations, popsize)
    Orch->>CMAES: optimize(_epoch_counting_callback, log_generation_best)

    loop Each Generation (until max_generations or es.stop())
        CMAES->>CMAES: solutions = es.ask()
        CMAES->>Orch: _evaluate_batch_callback(solutions, epoch)

        loop Each Candidate Weights in Population
            Orch->>Pred: set_weights_vector(weights)

            loop Each Training Case j in M
                Orch->>Pred: predictedValues(payload, constraint, boundary, domain_bounds)
                Pred-->>Orch: radii
                Orch->>Geom: build_fairing(payload, constraint, radii, run_j/geometry.pgm)
                Geom-->>Orch: GeometryResult
                Orch->>Sim: solver.prepare_case(run_j, template, binary_mask)
            end

            Orch->>Mon: on_training_update(TrainingSnapshot)
            Orch->>Sim: run_all_simulations()
            Sim->>Mon: on_sim_start / on_sim_progress / on_sim_finish
            Sim-->>Orch: run_statuses (success / skipped / failed)

            loop Each Training Case j in M
                Orch->>Phys: calculate_coefficient(output_dir)
                Phys->>Sim: solver.read_results(output_dir, slice_start, slice_end)
                Sim-->>Phys: SimulationOutput
                Phys-->>Orch: cd (or PENALTY_SCORE=100.0)
                Orch->>Orch: log_geometry_prediction(geometries.json)
            end
        end

        Orch-->>CMAES: mean_cd fitness scores[]
        CMAES->>CMAES: es.tell(solutions, fitness_scores)
        CMAES->>Orch: log_generation_best(epoch, best_weights)
        Orch->>Pred: set_weights_vector(best_weights) & save_weights()
        Orch->>Geom: build_fairing(payload, constraint, radii, output_filename=None)
        Orch->>Orch: plot_geometry_case() & plot_results_evolution()
        Orch->>Mon: on_training_update(TrainingSnapshot)
    end
```

---

## 2. Phase B — Zero-Shot Inference & Optional CFD Validation

```mermaid
sequenceDiagram
    autonumber
    participant CLI as CLI (scripts/infer.py)
    participant Orch as OptimizationOrchestrator
    participant Pred as Frozen Predictor (execution)
    participant Geom as GeometryEngine
    participant Sim as SimulationEngine / Solver
    participant Phys as PhysicsCoefficientEngine
    participant Vis as visualization.inference_plots

    CLI->>Orch: infer(unseen_payload, unseen_constraint, unseen_boundary, output_pgm_path)
    Orch->>Pred: Instantiate with mode='execution'
    Orch->>Pred: predictedValues(payload, constraint, boundary, domain_bounds)
    Pred-->>Orch: optimal_radii
    Orch->>Geom: build_fairing(payload, constraint, optimal_radii, inference/run_0/geometry.pgm)
    Geom-->>Orch: GeometryResult
    Orch->>Sim: solver.prepare_case() & run_all_simulations()
    Sim-->>Orch: simulation_status
    Orch->>Phys: calculate_coefficient(output_dir)
    Phys->>Sim: solver.read_results(output_dir)
    Sim-->>Phys: SimulationOutput
    Phys-->>Orch: drag_coefficient
    Orch-->>CLI: result dict
    CLI->>Vis: plot_physical_geometry() & generate_interactive_html()
```
