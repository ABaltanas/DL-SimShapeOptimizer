# CFD Project Optimizer

An end-to-end Python/C++ pipeline for **Zero-Shot Inverse Aerodynamic Design via Deep Neuroevolution**. 

Instead of optimizing a single fairing shape at a time, this system uses Covariance Matrix Adaptation Evolution Strategy (CMA-ES) to optimize the **weight tensors of a Neural Generator (GNN/MLP)**. Once trained, the GNN predicts optimal shape control parameters (or density maps) for any new payload geometry instantly, bypassing heavy fluid simulations at runtime.

---

## 🚀 Key Features

* **Zero-Shot Inference:** Predicts optimal aerodynamic shapes under physical constraints in milliseconds.
* **Strict Packaging Constraints:** The [GeometryEngine](src/aerodynamic_optimizer/geometry_engine/GeometryEngine.py) uses boolean operations (logical `OR`) to guarantee the payload is fully enclosed, and clips splines within constraint boundaries.
* **Transient Drag Evaluation:** The [PhysicsCoefficientEngine](src/aerodynamic_optimizer/physics_coefficient_engine/PhysicsCoefficientEngine.py) integrates transient boundary pressures on solid walls over a steady-state time window (default: final 15% of VTK files).
* **Parallel Simulation Orchestration:** Spawns concurrent C++ *Fluidchen* CFD solvers inside CPU-bound workspace pools to evaluate neural candidate fitness.
* **Terminal User Interface (TUI):** Includes a dynamic dashboard built with `rich` to track simulation progress, completion bars, and solver statuses.

---

## 📦 Requirements & Installation

1. **Virtual Environment Setup:**
   Ensure Python 3.10+ is installed. Activate your environment and install dependencies:
   ```bash
   source venv/bin/activate
   pip install -r requirements.txt
   ```
   *(Dependencies include PyTorch, PyTorch Geometric, `cma`, `matplotlib`, `scipy`, `scikit-image`, and `pyyaml`)*

2. **C++ CFD Solver (Fluidchen):**
   The C++ solver submodule is located in `src/fluidchen_cpp`. The python orchestrator automatically builds it during execution. To build it manually:
   ```bash
   mkdir -p src/fluidchen_cpp/build
   cd src/fluidchen_cpp/build
   cmake -DCMAKE_BUILD_TYPE=RELEASE ..
   make -j
   cd ../../..
   ```

---

## 🛠️ CLI Usage Commands

All execution commands should be run from the repository root.

### 1. Initialize a Weight Study Folder
Before training, initialize a structured study folder under `data/DeepLearning/` containing standard configuration, a simulation `.dat` template, and training cases:
```bash
python scripts/train.py weight_study_1 --create-standard
```
This sets up `data/DeepLearning/weight_study_1/` with a default `config.yaml`, the default `geometries.json` with 4 payload cases, and simulation configurations.

### 2. Train New Weights
Run the CMA-ES neuroevolution training loop over the loaded geometry dataset:
```bash
python scripts/train.py weight_study_1 --generations 50 --popsize 16
```
* **`--generations`**: Maximum number of evolutionary epochs to run (default: 50).
* **`--popsize`**: Number of mutated GNN candidates evaluated per generation (default: 16).

### 3. Resume Training
If a training run is interrupted, you can resume it simply by executing the same training command:
```bash
python scripts/train.py weight_study_1 --generations 50 --popsize 16
```
The GNN loader detects the presence of the best historical checkpoint (`weights/best_weights.pt`) in the study directory, loads it, and CMA-ES automatically resumes searching centered around those weights.

### 4. Interactive Geometry Editor & Inference
Run real-time zero-shot inference on custom-drawn shapes:
```bash
python scripts/run_inference_combined.py weight_study_1
```
* If no weight folder is provided as an argument, the script will scan the `data/DeepLearning/` directory and prompt you to choose one.
* This launches an interactive Matplotlib GUI where you can adjust the payload box, constraint limits, and instantly see the GNN-predicted fairing, then run a Fluidchen simulation to verify the drag coefficient ($C_d$).

---

## 🧪 Testing & Validation

Run the complete test suite (unit and integration tests) using Python's `unittest`:
```bash
python -m unittest discover -s tests -p "test_*.py"
```
Individual module tests can also be executed:
* **Physics Engine:** `python -m unittest tests/physics_coefficient_engine/test_interface.py`
* **Geometry Engine:** `python -m unittest tests/geometry_engine/test_GeometryEngine.py`
* **Orchestrator:** `python -m unittest tests/orchestrator/test_orchestrator.py`
