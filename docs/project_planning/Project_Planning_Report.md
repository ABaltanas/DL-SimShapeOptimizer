# Project Planning Report: Zero-Shot Inverse Aerodynamic Design via Deep Neuroevolution

## 1. Project Objectives
* **Scientific/Computational:** Develop an end-to-end computational pipeline that predicts the optimal aerodynamic fairing for an arbitrary, static 2D payload to achieve the minimum possible drag coefficient ($C_d$). Ensure strict physical packaging constraints are met through deterministic mathematical boolean operations ($\Omega_{\text{payload}} \subseteq \Omega_{\text{solid}}$).
* **Software Engineering:** Decouple heavy computational fluid dynamics (CFD) evaluations from runtime deployment. Achieve near-instantaneous (millisecond) inference speeds for unseen geometries. Maintain the integrity of the existing C++ solver (Fluidchen) strictly as a non-differentiable, black-box oracle.
* **Performance:** Exploit High-Performance Computing (HPC) concurrency via Message Passing Interface (MPI) to evaluate large batches of geometries simultaneously during the off-line training phase.

## 2. Scope
* **In-Scope:**
  * Implementation of a Python-based Neural Geometric Generator (Graph Neural Network or Multi-Layer Perceptron) outputting low-dimensional spatial coordinates.
  * Development of a vectorized geometric processor in NumPy for spline/Bézier curve generation and boolean union operations.
  * Integration of the Covariance Matrix Adaptation Evolution Strategy (CMA-ES) for derivative-free optimization.
  * Python-driven MPI orchestration for parallel batch evaluation utilizing the C++ Fluidchen solver.
  * Final real-time zero-shot deployment script for inference on new geometries.
* **Out-of-Scope:**
  * 3D geometry generation and 3D fluid simulation.
  * Derivation or implementation of continuous/discrete adjoint Navier-Stokes solvers.
  * Modification of the core C++ Fluidchen mathematics or physics engine.
  * Integration of gradient-based optimization frameworks directly inside the C++ solver.
  * Graphical User Interface (GUI) development.

## 3. Work Breakdown Structure (WBS)
* **Phase 1: Dataset Generation & Geometric Processor Infrastructure**
  * Develop Python routines to synthesize datasets of $M$ random 6-node polygons.
  * Implement the geometric processor to generate smooth closed curves from control points and apply strict boolean union (OR operation) against the payload.
  * Create the I/O interface to rasterize geometries into 2D binary matrices ($0$ for fluid, $1$ for solid).
* **Phase 2: Neural Geometric Generator Setup**
  * Design and initialize the GNN/MLP architecture in PyTorch.
  * Define the input structure and the low-dimensional control point vector outputs.
* **Phase 3: CMA-ES Orchestration & Fluidchen Integration**
  * Implement the CMA-ES mutation and population sampling logic.
  * Develop the Python orchestrator script to spawn concurrent C++ Fluidchen workers via MPI.
  * Implement mechanisms to extract the scalar Drag Coefficient ($C_d$) from the C++ `Fields` class to compute GNN fitness.
* **Phase 4: Off-line Deep Neuroevolution (Training Loop)**
  * Assemble the end-to-end training pipeline.
  * Execute the evolutionary loop on the HPC cluster, iterating until the covariance matrix and mean vector converge.
  * Save and freeze the optimized network weights ($\theta_{\text{opt}}$).
* **Phase 5: Validation & Deployment (Zero-Shot Inference)**
  * Verify the trained network against unseen payload geometries.
  * Deploy the lightweight inference script capable of bypassing iterative fluid simulations to instantly generate fairings.

## 4. System Architecture Flowchart


```mermaid
flowchart TD
    %% --- VISUAL STYLES ---
    classDef orchestrator fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px,color:#000
    classDef gnn fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px,color:#000
    classDef geometry fill:#fff3e0,stroke:#e65100,stroke-width:2px,color:#000
    classDef fluidchen fill:#e3f2fd,stroke:#1565c0,stroke-width:2px,color:#000
    classDef user fill:#e8eaf6,stroke:#3f51b5,stroke-width:2px,color:#000
    classDef dataset fill:#fff9c4,stroke:#fbc02d,stroke-width:2px,color:#000

    %% =========================================================
    %% PHASE 1: OFF-LINE TRAINING (DEEP NEUROEVOLUTION)
    %% =========================================================
    subgraph Phase_Training ["PHASE 1: GNN Training (HPC Cluster Execution)"]
        direction TB
        
        InitDataset[Generate Training Dataset: M random polygons]:::dataset
        
        subgraph Orchestrator_CMAES ["Orchestrator Script (Python)"]
            direction TB
            GenerateWeights[CMA-ES: Generate a population of N mutated weight vectors]:::orchestrator
            CalculateFitness[Calculate Average Drag of the GNN across M cases]:::orchestrator
            UpdateDistribution[Update CMA-ES covariance matrix and mean]:::orchestrator
        end

        subgraph Evaluation_Loop ["Evaluation of Candidate Network 'i'"]
            direction TB
            SetWeights[Inject mutated weights 'i' into GNN tensors]:::gnn
            
            %% --- PATH A: SHAPE OPTIMIZATION (SPLINES) ---
            InferenceGNN_Spline[Path A - Spline: Predict M sets of Control Points]:::gnn
            GeometryProcessor[Geometric Script: Generate M Spline curves and apply OR]:::geometry
            
            %% --- PATH B: TOPOLOGY OPTIMIZATION (DENSITY MAP) ---
            InferenceGNN_Density[Path B - Density: Predict M continuous density maps from 0 to 1]:::gnn
            Thresholding[Filter: Binarize maps via threshold and apply logical OR with payload]:::geometry
            
            ExportMasks[Export batch of M binary matrices]:::geometry
            SimulateFlow[C++ MPI: Fluidchen solves M flows in parallel]:::fluidchen
            ExtractDrag[C++ Fields: Extract M drag coefficients]:::fluidchen
        end

        InitDataset --> GenerateWeights
        InitDataset --> InferenceGNN_Spline
        InitDataset --> InferenceGNN_Density
        
        GenerateWeights --> SetWeights
        
        SetWeights --> InferenceGNN_Spline
        SetWeights --> InferenceGNN_Density
        
        InferenceGNN_Spline --> GeometryProcessor
        InferenceGNN_Density --> Thresholding
        
        GeometryProcessor --> ExportMasks
        Thresholding --> ExportMasks
        
        ExportMasks --> SimulateFlow
        SimulateFlow --> ExtractDrag
        ExtractDrag --> CalculateFitness
        
        CalculateFitness --> UpdateDistribution
        UpdateDistribution --> GenerateWeights
        UpdateDistribution -->|Convergence Reached| SaveModel[Save final optimized weights of the trained GNN]:::orchestrator
    end

    %% =========================================================
    %% PHASE 2: INFERENCE (REAL-TIME APPLICATION)
    %% =========================================================
    subgraph Phase_Inference ["PHASE 2: User Inference (Final Product)"]
        direction TB
        InputUser[User: Input a NEW random polygon unseen during training]:::user
        LoadModel[Load Trained GNN weights]:::gnn
        
        %% --- PATH A ---
        InferenceFinal_Spline[Path A: Predict optimized Control Points]:::gnn
        GeometryFinal_Spline[Geometric Script: Generate Spline matrix]:::geometry
        
        %% --- PATH B ---
        InferenceFinal_Density[Path B: Predict continuous density map]:::gnn
        GeometryFinal_Density[Filter: Binarize and apply logical OR]:::geometry
        
        OutputFinal([Output: Optimized Aerodynamic Fairing for Minimum Drag]):::user
    end

    SaveModel --> LoadModel
    InputUser --> InferenceFinal_Spline
    InputUser --> InferenceFinal_Density
    LoadModel --> InferenceFinal_Spline
    LoadModel --> InferenceFinal_Density
    
    InferenceFinal_Spline --> GeometryFinal_Spline
    InferenceFinal_Density --> GeometryFinal_Density
    
    GeometryFinal_Spline --> OutputFinal
    GeometryFinal_Density --> OutputFinal

```

## 5. Project Schedule

| Milestone | Description | Estimated Duration |
| :--- | :--- | :--- |
| **M1** | Phase 1 Complete: Geometric constraint processor & dataset generation validated. | TBD based on resources |
| **M2** | Phase 2 Complete: Neural architecture initialized and capable of forward tensor passes. | TBD based on resources |
| **M3** | Phase 3 Complete: CMA-ES integrated; Python orchestrator successfully spawning parallel Fluidchen MPI tasks. | TBD based on resources |
| **M4** | Phase 4 Complete: Off-line training loop reaches convergence on HPC cluster; weights frozen. | TBD based on resources |
| **M5** | Phase 5 Complete: Zero-shot inference deployed, verified, and documented. | TBD based on resources |

## 5. Risk Register

| Risk Description | Impact | Probability | Mitigation Strategy |
| :--- | :--- | :--- | :--- |
| **Algorithm:** CMA-ES fails to converge or gets trapped in local drag minima. | High | Med | Tune CMA-ES hyper-parameters (population size $N$, mutation step). Ensure high variance and diversity in the $M$ training polygons. |
| **Performance:** High MPI latency or blocking when spawning $M$ parallel Fluidchen processes. | High | Med | Optimize the Python orchestrator for asynchronous execution. Ensure cluster allocation supports the required concurrency without severe context switching. |
| **Numerical:** Invalid geometries generated (e.g., self-intersecting splines) causing Fluidchen solver instability. | High | Low | Implement robust geometric validation checks and fallback penalties in the NumPy processor before rasterizing and passing to the C++ oracle. |
| **Development:** I/O bottlenecks between Python orchestrator and C++ executable. | Med | Low | Utilize fast file-system I/O (e.g., RAM disks) or memory-mapped files for passing the binary matrices and retrieving the $C_d$ scalar. |

## 6. Resources (Software & Tech Stack)
* **Core Languages:** C++17 (Black-Box Oracle), Python 3.x (Orchestrator & Neuroevolution).
* **Math & Deep Learning:** PyTorch (Neural Generators, Tensor Operations), NumPy (Vectorized Geometry, Boolean Processing).
* **Evolutionary Algorithms:** CMA-ES implementation (e.g., `cma` library in Python).
* **Parallelization/HPC:** OpenMPI, `mpi4py` (Batch Process Orchestration).
* **Simulation Back-End:** Fluidchen (Donor-Cell Convection, SOR Pressure Poisson Equation Solver).

## 7. References
* **Algorithms:** Foundational literature on Covariance Matrix Adaptation Evolution Strategy (CMA-ES).
* **Architecture:** Project Python and C++ Architectural Documentation (refer to [Pipeline Orchestration Architecture](../architecture/orchestrator.md) and module specifications).
* TBD: Specific academic papers on Zero-Shot Inference and Graph Neural Networks applied to computational fluid dynamics.