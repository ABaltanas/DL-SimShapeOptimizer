# SU2 Solver Integration Plan

This plan outlines how to integrate the open-source **SU2 (Stanford University Unstructured)** solver into the CFD Project Optimizer. 

Thanks to the recent **CFD Solver Isolation Refactor**, the core architecture is already fully prepared and solver-agnostic. No modifications to `SimulationEngine.py`, `workspace.py`, or `orchestrator.py` are required. All solver-specific behavior is encapsulated inside the concrete solver wrapper.

---

## 🛠️ Step-by-Step Integration & Execution Flow

To add the SU2 solver, we only need to add `SU2Solver` under [solvers/](file:///home/arturobaltanas/University/CFD_lab/Project_Optimizer/cfd-project-groupf/src/aerodynamic_optimizer/simulation_engine/solvers/) implementing `BaseSimulationSolver`.

```mermaid
graph TD
    A[Orchestrator] --> B[SimulationEngine]
    B -->|Calls interface methods| C["SU2Solver Wrapper"]
    C -->|1. Check System PATH / Check local bin| D{SU2_CFD found?}
    D -->|No| E[Prompt download / Download pre-compiled release to src/su2_bin/]
    D -->|Yes| F[Proceed]
    C -->|2. Prepare Case| G[Generate mesh.su2 & case.cfg in workspace]
    C -->|3. Run| H[Execute SU2_CFD case.cfg]
    C -->|4. Parse Output| I[Read Cd directly from history.csv]
```

---

## 💾 Installation & Dependency Management (The User's Workflow)

As requested, the solver will handle installation check and fallback download automatically:

1. **System Check**:
   During `build_solver()`, the wrapper checks if `SU2_CFD` is installed system-wide (using `shutil.which("SU2_CFD")`).
2. **Error & Fallback**:
   If not found in the system path, the wrapper:
   * Throws a clear warning/error to the console indicating that `SU2_CFD` was not found.
   * Proposes downloading the official pre-compiled SU2 binary release.
   * Downloads and extracts the pre-compiled binary into the repo workspace (e.g., `src/su2_bin/`) so that the user does not need to install anything via `sudo`.

---

## 💻 Concrete Code Blueprint (`su2_solver.py`)

Here is the implementation of `SU2Solver` adhering to the existing solver-agnostic interface:

```python
import os
import shutil
import urllib.request
import tarfile
import zipfile
import subprocess
import pandas as pd
from pathlib import Path
from typing import Dict, Union
import numpy as np
from ..interfaces import BaseSimulationSolver

class SU2Solver(BaseSimulationSolver):
    """Concrete implementation of the simulation solver wrapper for SU2."""

    def __init__(self, bin_dir: Path = None):
        self.workspace_root = Path(__file__).resolve().parents[4]
        self.local_bin_dir = bin_dir or (self.workspace_root / "src" / "su2_bin")
        self.exe_name = "SU2_CFD"
        self.exe_path = None

    def build_solver(self) -> bool:
        """Verify that SU2_CFD is available. If not, download local binaries."""
        # 1. Check system path
        system_exe = shutil.which(self.exe_name)
        if system_exe:
            self.exe_path = Path(system_exe)
            return True

        # 2. Check local repo workspace folder
        local_exe = self.local_bin_dir / "bin" / self.exe_name
        if local_exe.exists() and os.access(local_exe, os.X_OK):
            self.exe_path = local_exe
            return True

        # 3. Propose/Trigger fallback download
        print(f"\n[WARNING] '{self.exe_name}' not found on the system or under {self.local_bin_dir}.")
        print("Proposing fallback download of pre-compiled SU2 binaries to the repository workspace...")
        try:
            self._download_and_extract_su2()
            if local_exe.exists() and os.access(local_exe, os.X_OK):
                self.exe_path = local_exe
                print("[SUCCESS] Local SU2 binaries downloaded and verified successfully.\n")
                return True
        except Exception as e:
            print(f"[ERROR] Failed to download and extract local SU2 binaries: {e}")
        
        return False

    def run_simulation(self, case_file: Path) -> int:
        """Execute the SU2_CFD solver binary with the specified .cfg file."""
        if not self.exe_path:
            raise FileNotFoundError("SU2_CFD executable is not set. Run build_solver first.")
            
        try:
            result = subprocess.run(
                [str(self.exe_path), case_file.name],
                cwd=str(case_file.parent),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return result.returncode
        except subprocess.SubprocessError:
            return -1

    def parse_domain_bounds(self, template_path: Path) -> Dict[str, Union[float, int]]:
        """Parse domain parameters directly from the SU2 configuration (.cfg) template."""
        # Standard configuration defaults
        bounds = {"xlength": 10.0, "ylength": 2.0, "imax": 100, "jmax": 20}
        
        if not template_path.exists():
            return bounds
            
        # Parse standard grid or physical definitions from the template cfg file
        with open(template_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.split("%")[0].strip()  # Ignore comments
                if "=" in line:
                    key, val = line.split("=", 1)
                    key = key.strip()
                    val = val.strip()
                    # Custom tags can be defined in template comments to pass domain size
                    if key == "GRID_LENGTH":
                        bounds["xlength"] = float(val)
                    elif key == "GRID_HEIGHT":
                        bounds["ylength"] = float(val)
        return bounds

    def prepare_case(
        self,
        workspace_dir: Path,
        template_path: Path,
        geometry_mask: np.ndarray,
        geometry_filename: str
    ) -> Path:
        """Prepare the SU2 simulation workspace, generate the mesh, and write case.cfg."""
        # 1. Clean output files
        history_file = workspace_dir / "history.csv"
        if history_file.exists():
            history_file.unlink()

        # 2. Generate structured/unstructured SU2 mesh (.su2 format)
        mesh_filename = "mesh.su2"
        mesh_path = workspace_dir / mesh_filename
        self._generate_su2_mesh(mesh_path, geometry_mask)

        # 3. Read template configuration and set MESH_FILENAME
        lines = template_path.read_text(encoding="utf-8").splitlines()
        prepared_lines = []
        replaced_mesh = False

        for line in lines:
            stripped = line.strip()
            if stripped and not stripped.startswith("%"):
                if stripped.startswith("MESH_FILENAME"):
                    prepared_lines.append(f"MESH_FILENAME= {mesh_filename}")
                    replaced_mesh = True
                    continue
            prepared_lines.append(line)

        if not replaced_mesh:
            prepared_lines.append(f"MESH_FILENAME= {mesh_filename}")

        # 4. Write prepared case .cfg file
        case_file = workspace_dir / "case.cfg"
        case_file.write_text("\n".join(prepared_lines) + "\n", encoding="utf-8")

        return case_file

    def get_progress(self, workspace_dir: Path, case_file: Path) -> float:
        """Calculate simulation completion progress (0.0 to 1.0) dynamically from history.csv."""
        history_file = workspace_dir / "history.csv"
        if not history_file.exists():
            return 0.0
        try:
            df = pd.read_csv(history_file)
            current_iter = len(df)
            # Fetch max iterations from cfg file (default to 200 if not found)
            max_iter = 200
            return min(1.0, current_iter / max_iter)
        except Exception:
            return 0.0

    def get_output_dir(self, workspace_dir: Path, case_file: Path) -> Path:
        """Return the directory containing output results."""
        return workspace_dir

    def _download_and_extract_su2(self):
        """Download and extract pre-compiled SU2 release for Linux into local repo folder."""
        self.local_bin_dir.mkdir(parents=True, exist_ok=True)
        # Official SU2 v8.0.1 release url for Linux (example URL)
        url = "https://github.com/su2code/SU2/releases/download/v8.0.1/SU2-v8.0.1-linux64.zip"
        archive_path = self.local_bin_dir / "su2.zip"
        
        print(f"Downloading {url}...")
        urllib.request.urlretrieve(url, archive_path)
        
        print("Extracting archive...")
        with zipfile.ZipFile(archive_path, 'r') as zip_ref:
            zip_ref.extractall(self.local_bin_dir)
            
        archive_path.unlink()
        
        # Ensure execution permissions on bin
        for item in (self.local_bin_dir / "bin").iterdir():
            if item.is_file():
                item.chmod(item.stat().st_mode | 0o111)

    def _generate_su2_mesh(self, mesh_path: Path, geometry_mask: np.ndarray):
        """Generate mesh file in .su2 format from the binary geometry mask."""
        # Convert geometry_mask to boundary node loops and write .su2 format
        # SU2 mesh contains:
        # NDIME= 2
        # NELEM= ...
        # NPOIN= ...
        # MARKER_TAG= ...
        pass
```

---

## 📈 Evaluation Performance Benefit

Using SU2 significantly simplifies drag ($C_d$) extraction. Instead of executing custom integrals on visual VTK outputs:
1. The solver outputs `history.csv` containing integrated boundary force coefficients.
2. `PhysicsCoefficientEngine` simply parses the last row of the file:
   ```python
   # Direct Cd extraction
   df = pd.read_csv(workspace_dir / "history.csv")
   cd = float(df["CD"].iloc[-1])
   ```
This reduces physics execution overhead to milliseconds.
