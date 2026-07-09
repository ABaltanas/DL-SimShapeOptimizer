
# Technical Specification: Deep Neuroevolution Optimizer

## 1. High-Level Overview

* **Module Name:** `src/aerodynamic_optimizer/weights_optimizer/`
* **Primary Responsibility:** Bridges the PyTorch neural network with the derivative-free CMA-ES algorithm. It acts as the master loop: extracting the network's weights, managing the generation of mutated weight populations, coordinating their evaluation through the CFD pipeline, and updating the covariance matrix to iteratively evolve better neural weights.
* **Execution Environment:** Python.

---

### Algorithm Variables

* **Initial Mean ($x_0$):** A 1D NumPy array containing the randomly initialized, flattened weights of the GNN (Search Space Dimension $N_{params} < 2000$).
* **Initial Step Size ($\sigma_0$):** Scalar value dictating the initial standard deviation of the weight mutations (e.g., `0.1`). Controls early exploration.
* **Population Size ($\lambda$):** The number of mutated networks evaluated per generation (epoch). Strictly set to match the MPI cluster allocation (e.g., `16` or `32`) for perfectly balanced concurrent evaluations.
* **Fitness Metric (KPI):** The scalar average drag coefficient ($C_d$) across the payload training dataset.

---

## 2. Dependencies & Prerequisites

* **Core Libraries:** * `cma`: The official Python library for Covariance Matrix Adaptation Evolution Strategy. Treated strictly as a black-box optimizer.
* `torch`: For neural network instantiation.
* `torch.nn.utils` (`parameters_to_vector`, `vector_to_parameters`): Essential bridge functions for seamless translation between PyTorch's computational graph and the `cma` library's flat 1D array requirements.


* **Autograd Disabled:** PyTorch's gradient tracking must be strictly disabled (`torch.no_grad()`) throughout the entire execution to save RAM, as backpropagation is fundamentally incompatible with the black-box CFD solver.

---

## 3. System Inputs

**A. Initial GNN State:**

* **Data Type:** PyTorch Model (`torch.nn.Module`).
* **Format:** The untrained neural network instance, providing the architectural shape and initial random weights to establish $x_0$.

**B. Fitness Feedback (From Orchestrator):**

* **Data Type:** List of Floats (`List[float]`).
* **Format:** An array of length $\lambda$, containing the average drag coefficient ($C_d$) returned by the `PhysicsCoefficientEngine` for each candidate in the current generation.

---

## 4. Internal Logic & Processing Steps

* **Step 0: Initialization**
*Method:* Instantiate the GNN model. Extract its initial random weights, flatten them into a 1D NumPy array, and initialize the `cma.CMAEvolutionStrategy` object with $x_0$ and $\sigma_0$.
* **Step 1: Ask (Generate Population)**
*Method:* Call `es.ask()` to request a list of $\lambda$ new flat weight vectors. Each vector represents a uniquely mutated neural network candidate.
* **Step 2: Injection & Zero-Shot Inference**
*Method:* For each weight vector in the population, inject the weights into the GNN using `vector_to_parameters`. Run a forward pass over the training dataset of payload polygons and output the resulting `.pgm` binary matrices to disk.
* **Step 3: CFD Evaluation (MPI Block Hand-off)**
*Method:* Trigger the orchestrator to run *Fluidchen* concurrently over all generated `.pgm` geometries. Wait for the pipeline to process the VTK outputs and return the corresponding $C_d$ scores.
* **Step 4: Tell (Update Weights)**
*Method:* Pass the list of $\lambda$ weight vectors and their corresponding $C_d$ fitness scores back to the optimizer via `es.tell(solutions, fitness_scores)`. The algorithm internally performs all statistical updates to the covariance matrix. Loop back to Step 1 until convergence.

---

## 5. Validation & Error Handling

* **Catastrophic CFD Failures:** If a specific weight mutation generates an unphysical shape that crashes *Fluidchen* (e.g., returning a NaN or infinite drag), the execution bypasses the optimizer crash by assigning a severe static penalty score (e.g., $C_d = 100$). The `cma` library naturally avoids that region of the search space in the next generation.
* **Checkpointing:** The flat weight vector $W_{best}$ with the lowest historical fitness is saved to disk at the end of every generation (`weights/best_weights.pt`) to prevent data loss in case of a cluster timeout.

---

## 6. System Outputs

* **Output Data Type:** PyTorch state dictionary (`.pt` or `.pth` file).
* **Values:** The fully trained, optimized weights and biases of the GNN.
* **Target Hand-off:** Loaded by the real-time inference scripts to instantly generate fairings for novel payloads without further computational optimization.

---

## 7. Verification & Automated Testing

The module's capabilities will be validated using an integration verification script located at `tests/weights_optimizer/test_weights_optimizer.py`. Because the optimizer is fundamentally a mathematical engine that bridges the neural network with the CMA-ES algorithm, testing it does not require launching the heavy C++ CFD solver. 

The standalone test script will:
1. **Mock the Neural Network:** Instantiate a dummy predictor class to verify the optimizer can correctly extract the initial random weights ($x_0$) at startup and inject the final trained weights back into the state dictionary upon completion.
2. **Mock the Orchestrator Evaluation:** Replace the heavy CFD drag evaluation with a simple mathematical objective (e.g., the Sphere function, which minimizes the sum of squared weights toward 0.0). This proves the algorithm can successfully search a multi-dimensional space and converge on an optimal mathematical solution.
3. **Verify the Failsafe:** Intentionally inject `NaN` scores into the mocked evaluation callback to simulate a CFD crash. This proves the optimizer correctly catches the error and applies the severe static penalty score (e.g., $C_d = 100$) without permanently crashing the underlying `cma` library.

---