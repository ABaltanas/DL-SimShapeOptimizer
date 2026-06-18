# Development Plan: Physics Coefficient Engine

This document outlines the development plan for the [PhysicsCoefficientEngine](file:///home/arturobaltanas/University/CFD_lab/Project_Optimizer/cfd-project-groupf/src/aerodynamic_optimizer/physics_coefficient_engine/PhysicsCoefficientEngine.py) class, which processes computational fluid dynamics (CFD) results to compute the aerodynamic drag coefficient ($C_d$) used as a fitness score.

The plan is designed in accordance with the technical specification in [physics-coeff-engine.md](file:///home/arturobaltanas/University/CFD_lab/Project_Optimizer/cfd-project-groupf/docs/architecture/physics_coefficient_engine/physics-coeff-engine.md) and the high-level roadmap in [Project_Planning_Report.md](file:///home/arturobaltanas/University/CFD_lab/Project_Optimizer/cfd-project-groupf/docs/project_planning/Project_Planning_Report.md).

---

## 1. Libraries and Tools Discussion (KISS Philosophy)

To follow the **KISS (Keep It Simple and Stupid)** methodology, we aim to minimize dependencies and external library overhead, especially when deploying on high-performance computing (HPC) nodes where installing complex compiled packages can be error-prone.

We compare two implementation approaches:

### Option A: External VTK Wrappers (`pyvista` / `vtk`)
* **Overview:** Use the `pyvista` library to read VTK files and extract surface boundaries.
* **Pros:** Offloads geometric processing, boundary detection, and normal vector computation to an existing, well-tested package.
* **Cons:** Extremely heavy dependency chain. Installing `pyvista` requires the base `vtk` C++ wrapper, which contains OpenGL and other GUI-oriented libraries. This is highly problematic on headless HPC clusters, causing installation failures, dependency bloat, and slower loading times.

### Option B: Custom NumPy-Based ASCII VTK Parser (Recommended)
* **Overview:** Parse the ASCII VTK files directly using built-in standard Python libraries (`os`, `glob`, `re`) and vectorize geometry manipulations using `numpy`.
* **Pros:** 
  * **Zero External Dependencies:** Only requires standard Python and `numpy` (which is already a core package in `requirements.txt`).
  * **High Performance:** Custom line-scanning parses only the fields of interest (`pressure`, `geometry` obstacle mask, and `POINTS` coordinates), avoiding loading unnecessary fields like temperature or point-based velocities.
  * **HPC Compatibility:** Guarantees 100% portability across all computing clusters and environments.
  * **Simple Grid Geometry:** Since Fluidchen output files are structured grids (`DATASET STRUCTURED_GRID`) with uniform cell patterns, extracting boundary faces can be expressed in less than 50 lines of vectorized NumPy logic.
* **Cons:** Requires implementing custom VTK block reading and boundary cell normal calculation.

> [!TIP]
> **Decision:** We select **Option B (Custom NumPy-Based Parser)** to adhere to the KISS principle, minimize dependencies, and maximize runtime performance and portability.

---

## 2. Object-Oriented Design (OOP)

To provide maximum flexibility and adhere to key design patterns (specifically the **Dependency Injection**, **Strategy**, and **Open-Closed** principles), the architecture separates parsing and coefficient evaluation from the main orchestration loop. 

Instead of a single monolithic class, the engine uses subclassing and composition:
1. **VTK Parser Strategy:** Abstract base class for parsing, with concrete implementations for the custom NumPy parser and a future PyVista parser.
2. **Coefficient Evaluator Strategy:** Abstract base class for physical coefficients, with concrete implementations for Drag ($C_d$) and potential future coefficients like Lift ($C_l$).
3. **Orchestrator Engine:** Coordinates file scanning, time-slicing, divergence checks, parser execution, evaluation execution, and temporal averaging.

### Class Architecture

```mermaid
classDiagram
    class PhysicsCoefficientEngine {
        +fluid_density: float
        +inflow_velocity: float
        +ref_area: float
        +time_slice_start: float
        +time_slice_end: float
        +penalty_score: float
        +parser: BaseVtkParser
        +evaluator: BaseCoefficientEvaluator
        +__init__(fluid_density, inflow_velocity, ref_area, parser, evaluator, time_slice_start, time_slice_end, penalty_score)
        +calculate_coefficient(simulation_dir: str) float
        -_is_diverged(parsed_data: dict) bool
    }

    class BaseVtkParser {
        <<abstract>>
        +parse(file_path: str) dict*
    }

    class CustomASCIIParser {
        +parse(file_path: str) dict
    }

    class PyVistaParser {
        +parse(file_path: str) dict
    }

    class BaseCoefficientEvaluator {
        <<abstract>>
        +evaluate(parsed_data: dict, density: float, inflow_velocity: float, ref_area: float) float*
    }

    class DragCoefficientEvaluator {
        +evaluate(parsed_data: dict, density: float, inflow_velocity: float, ref_area: float) float
        -_extract_boundary_drag(points: ndarray, pressure: ndarray, geometry: ndarray) float
    }

    class LiftCoefficientEvaluator {
        +evaluate(parsed_data: dict, density: float, inflow_velocity: float, ref_area: float) float
    }

    PhysicsCoefficientEngine --> BaseVtkParser : Uses (Composition)
    PhysicsCoefficientEngine --> BaseCoefficientEvaluator : Uses (Composition)
    BaseVtkParser <|-- CustomASCIIParser
    BaseVtkParser <|-- PyVistaParser
    BaseCoefficientEvaluator <|-- DragCoefficientEvaluator
    BaseCoefficientEvaluator <|-- LiftCoefficientEvaluator
```

### Class Specifications and Interfaces

#### 2.1. VTK Parser Module

##### Base VTK Parser: `BaseVtkParser`
Defines the abstract interface that all parser implementations must support.
```python
from abc import ABC, abstractmethod

class BaseVtkParser(ABC):
    @abstractmethod
    def parse(self, file_path: str) -> dict:
        """
        Parses a VTK simulation snapshot.

        Args:
            file_path (str): Path to the VTK file.

        Returns:
            dict: Structured data dictionary containing:
                  - 'points': np.ndarray of shape (Ny, Nx, 3)
                  - 'pressure': np.ndarray of shape (Ny-1, Nx-1)
                  - 'geometry': np.ndarray of shape (Ny-1, Nx-1) (obstacle mask)
                  - 'dimensions': tuple (Nx, Ny, Nz)
        """
        pass
```

##### Concrete Custom ASCII Parser: `CustomASCIIParser` (Option B)
The lightweight, dependency-free parser chosen for implementation.
```python
class CustomASCIIParser(BaseVtkParser):
    def parse(self, file_path: str) -> dict:
        """
        Reads plain-text ASCII VTK structured grid files and parses 'pressure',
        'geometry', and 'POINTS' directly into NumPy arrays.
        """
        # (Refer to Section 5 for parsing implementation details)
        pass
```

##### Concrete PyVista Parser: `PyVistaParser` (Option A)
An alternative implementation using `pyvista`, to be added in the future if advanced mesh features are required.
```python
class PyVistaParser(BaseVtkParser):
    def parse(self, file_path: str) -> dict:
        """
        Alternative parser that uses the pyvista library under the hood.
        """
        # (Future implementation if Option A is desired)
        pass
```

---

#### 2.2. Coefficient Evaluator Module

##### Base Coefficient Evaluator: `BaseCoefficientEvaluator`
Defines the abstract interface that all physical evaluator implementations must support.
```python
class BaseCoefficientEvaluator(ABC):
    @abstractmethod
    def evaluate(
        self,
        parsed_data: dict,
        fluid_density: float,
        inflow_velocity: float,
        ref_area: float,
    ) -> float:
        """
        Evaluates a physical coefficient from the parsed grid data.

        Args:
            parsed_data (dict): Parsed snapshot data containing grid variables.
            fluid_density (float): Fluid density (rho).
            inflow_velocity (float): Freestream velocity magnitude (U_inf).
            ref_area (float): Reference frontal area projection (A_ref, not wetted area).

        Returns:
            float: Evaluated dimensionless coefficient.
        """
        pass
```

##### Concrete Drag Coefficient Evaluator: `DragCoefficientEvaluator`
Integrates local pressure forces to compute $C_d$.
```python
class DragCoefficientEvaluator(BaseCoefficientEvaluator):
    def evaluate(
        self,
        parsed_data: dict,
        fluid_density: float,
        inflow_velocity: float,
        ref_area: float,
    ) -> float:
        """
        Extracts horizontal drag force (Fx) and normalizes it to compute the
        drag coefficient (Cd) using the aerodynamic formula.
        """
        points = parsed_data['points']
        pressure = parsed_data['pressure']
        geometry = parsed_data['geometry']
        
        fx = self._extract_boundary_drag(points, pressure, geometry)
        
        # Calculate Cd
        cd = fx / (0.5 * fluid_density * (inflow_velocity ** 2) * ref_area)
        return cd

    def _extract_boundary_drag(
        self, points: np.ndarray, pressure: np.ndarray, geometry: np.ndarray
    ) -> float:
        """
        Performs 2D surface integration of boundary pressures.
        (Refer to Section 3 for mathematical details)
        """
        pass
```

##### Concrete Lift Coefficient Evaluator: `LiftCoefficientEvaluator`
Placeholder for calculating the lift coefficient ($C_l$) if required in the future.
```python
class LiftCoefficientEvaluator(BaseCoefficientEvaluator):
    def evaluate(
        self,
        parsed_data: dict,
        fluid_density: float,
        inflow_velocity: float,
        ref_area: float,
    ) -> float:
        """
        Integrates vertical pressure forces to compute the Lift Coefficient (Cl).
        """
        # (Future implementation)
        pass
```

---

#### 2.3. Orchestrator Engine Module

##### Physics Coefficient Engine: `PhysicsCoefficientEngine`
The coordinator class that handles data pipeline flow. It uses **Dependency Injection** to receive its parser and evaluator strategies.
```python
class PhysicsCoefficientEngine:
    def __init__(
        self,
        fluid_density: float,
        inflow_velocity: float,
        ref_area: float,
        parser: BaseVtkParser,
        evaluator: BaseCoefficientEvaluator,
        time_slice_start: float = 0.85,
        time_slice_end: float = 1.00,
        penalty_score: float = 100.0,
    ):
        """
        Orchestrator for transient snapshot evaluations.
        
        Args:
            fluid_density (float): Fluid density (rho).
            inflow_velocity (float): Freestream velocity magnitude (U_inf).
            ref_area (float): Reference frontal area projection (A_ref, not wetted area).
            parser (BaseVtkParser): Injected parser strategy instance.
            evaluator (BaseCoefficientEvaluator): Injected coefficient evaluator instance.
            time_slice_start (float): Slicing start ratio.
            time_slice_end (float): Slicing end ratio.
            penalty_score (float): Default score returned if simulation diverges.
        """
        self.fluid_density = fluid_density
        self.inflow_velocity = inflow_velocity
        self.ref_area = ref_area
        self.parser = parser
        self.evaluator = evaluator
        self.time_slice_start = time_slice_start
        self.time_slice_end = time_slice_end
        self.penalty_score = penalty_score

    def calculate_coefficient(self, simulation_dir: str) -> float:
        """
        Loads files, applies time-slice window, parses via the injected parser strategy,
        verifies convergence, evaluates via the injected evaluator strategy, and averages.
        """
        # (Refer to Section 4 for details on the execution loop flow)
        pass

    def _is_diverged(self, parsed_data: dict) -> bool:
        """
        Inspects parsed data structures (e.g., pressure) for NaN or Inf values.
        """
        pressure = parsed_data.get('pressure', None)
        if pressure is None:
            return True
        return np.isnan(pressure).any() or np.isinf(pressure).any()
```

---

## 3. Mathematical Integration Formulation

We compute the horizontal drag force ($F_x$) by performing a line integration of the static pressure ($P$) along the boundary interface between the solid obstacle and the fluid domain.

The local pressure force acting on a surface boundary element with area/length $dA$ and outward unit normal vector $\vec{n}$ pointing from the solid into the fluid is given by:
$$d\vec{F} = -P \vec{n} dA$$

Taking the horizontal $x$-component:
$$dF_x = -P n_x dA$$

### Vectorized Boundary Normal Integration
In a structured grid where coordinates are indexed by row $j$ and column $i$:
1. A solid cell has index `geometry[j, i] == 1`.
2. A fluid cell has index `geometry[j, i] == 0`.
3. An interface exists where a solid cell shares a face with a fluid neighbor.

By orienting the vertices of a boundary face counter-clockwise (CCW) around the solid cell, the outward normal $\vec{n}$ pointing into the fluid always lies to the **right** of the face vector path. 

For a boundary segment going from a start point $(x_{\text{start}}, y_{\text{start}})$ to an end point $(x_{\text{end}}, y_{\text{end}})$:
* The tangent vector is: $\vec{v} = (x_{\text{end}} - x_{\text{start}}, y_{\text{end}} - y_{\text{start}})$
* The normal vector weighted by area (length) is: $\vec{n} dA = (y_{\text{end}} - y_{\text{start}}, -(x_{\text{end}} - x_{\text{start}}))$
* The horizontal projection component is: $n_x dA = y_{\text{end}} - y_{\text{start}}$

Therefore, the integrated horizontal force component on the face is:
$$dF_x = -P \cdot (y_{\text{end}} - y_{\text{start}})$$

where $P$ is the static pressure of the adjacent fluid cell.

```
       Fluid cell (j+1, i)
             ▲
             │ Normal vector (0, +1)
      ┌──────┴──────┐
      │   Top CCW   │
      │   Path ◄──  │
      ├─────────────┤
Fluid ◄─ Left CCW   │  Right CCW ─► Fluid
cell  │   Path │    │  Path   │     cell
(j,   │        ▼    │  ▲      │     (j,
i-1)  │  Solid Cell │  │      │     i+1)
      │    (j, i)   │  │      │
      ├─────────────┤
      │  Bottom CCW │
      │   ──► Path  │
      └──────┬──────┘
             ▼
       Normal vector (0, -1)
       Fluid cell (j-1, i)
```

### Cell Boundary Table (Counter-Clockwise Sweep)

For a solid cell $C_{j, i}$ with boundary neighbors, the faces are evaluated as follows:

| Neighbor Relation | Neighbor Cell Index | Neighbor State Required | Start Vertex | End Vertex | Height Component ($y_{\text{end}} - y_{\text{start}}$) | Pressure source cell |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Bottom** | $(j-1, i)$ | Fluid (`0`) | Point $(j, i)$ | Point $(j, i+1)$ | $y_{j, i+1} - y_{j, i}$ | Neighbor cell $(j-1, i)$ |
| **Right** | $(j, i+1)$ | Fluid (`0`) | Point $(j, i+1)$ | Point $(j+1, i+1)$ | $y_{j+1, i+1} - y_{j, i+1}$ | Neighbor cell $(j, i+1)$ |
| **Top** | $(j+1, i)$ | Fluid (`0`) | Point $(j+1, i+1)$ | Point $(j+1, i)$ | $y_{j+1, i} - y_{j+1, i+1}$ | Neighbor cell $(j+1, i)$ |
| **Left** | $(j, i-1)$ | Fluid (`0`) | Point $(j+1, i)$ | Point $(j, i)$ | $y_{j, i} - y_{j+1, i}$ | Neighbor cell $(j, i-1)$ |

*Note: Coordinates and pressure values are indexed as `[row, column]` corresponding to `[y, x]` structured formatting.*

---

## 4. Execution Workflow

```mermaid
flowchart TD
    Start([Call calculate_drag_coefficient]) --> ScanFiles[Scan target folder for .vtk snapshots]
    ScanFiles --> SortFiles[Sort files chronologically by float value in filename]
    SortFiles --> SliceFiles[Apply Time Slice Filter: Discard initial 85%]
    SliceFiles --> LoopVTK{Loop through isolated 15% VTK files}
    
    LoopVTK -->|Parse snapshot| ParseVTK[_parse_vtk: Extract points, pressure, geometry]
    ParseVTK --> CheckDiverge{_is_diverged: Check for NaN or Inf?}
    
    CheckDiverge -->|Yes: Blown Simulation| ReturnPenalty[Immediately halt loop & return Penalty Cd = 100.0]
    CheckDiverge -->|No: Valid Data| Integrator[_extract_boundary_drag: CCW face pressure summation]
    
    Integrator --> AppendCd[Compute Cd and append to list]
    AppendCd --> LoopVTK
    
    LoopVTK -->|All snapshots done| AverageCd[Temporal Average: numpy.mean]
    AverageCd --> ReturnCd([Return final Cd value])
```

### Ambiguity Resolution: Time Window
The technical specification contains a minor layout ambiguity:
* Line 7: "...isolates the final 15% window..."
* Line 82: "...discard the initial 85% of files and preserve only the trailing indices spanning from $0.80 \times N$ to $N$." (Spanning from $0.80 \times N$ to $N$ is 20% of the dataset).

**Resolution:** We configure the class constructor with variable bounds `time_slice_start=0.85` (which preserves the final 15%) while keeping it modular so that the calling orchestrator can override it (e.g., to `0.80` if needed).

---

## 5. Detailed Custom Parser Structure

Since Fluidchen outputs plain-text structured grid ASCII VTK files, the `_parse_vtk` method will scan the file sequentially. It only needs to locate key sections:

1. **Dimensions:** Find `DIMENSIONS Nx Ny Nz` to reconstruct coordinate and cell grids.
2. **Points:** Find `POINTS N_pts float` and read the raw coordinates into a NumPy array, subsequently reshaped to `(Ny, Nx, 3)`.
3. **Cell Data Block:** Find `CELL_DATA N_cells` and parse custom field blocks:
   * **Pressure:** Read values under `pressure 1 N_cells double`.
   * **Geometry:** Read values under `geometry 1 N_cells double` (which functions as the obstacle mask).
   These are reshaped into `(Ny-1, Nx-1)`.

This approach avoids loading vertex velocity arrays, point data velocities, or temperature fields, resulting in a significantly lower memory footprint and fast processing speed.

---

## 6. Implementation and Verification Checklist

- [ ] **Step 1: Test Parser Validation**
  * Read a sample VTK file (e.g. `ChannelWithObstacle_0.0.vtk` under [ChannelWithObstacle_Output](file:///home/arturobaltanas/University/CFD_lab/Project_Optimizer/cfd-project-groupf/data/Fluidchen/Example/output/ChannelWithObstacle_Output/)) using `_parse_vtk`.
  * Validate that the dimensions are correctly detected ($101 \times 21 \times 1$) and cell data contains exactly $2000$ values.
- [ ] **Step 2: Boundary Extraction Verification**
  * Check that `geometry` coordinates with value `1` align with the known obstacle shape.
  * Verify that CCW face normals correctly calculate pressure contributions.
- [ ] **Step 3: Slicing Verification**
  * Read the 141 files in the example directory, ensuring that `0.85 * 141` to `141` isolates the trailing 21 files.
- [ ] **Step 4: Divergence Trap Validation**
  * Test that manually introducing `nan` or `inf` into cell arrays triggers `_is_diverged` and yields a penalty score of `100.0` without runtime exceptions.
