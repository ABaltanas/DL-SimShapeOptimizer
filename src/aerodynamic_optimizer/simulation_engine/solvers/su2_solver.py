import csv
import os
import shutil
import urllib.request
import zipfile
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union
import numpy as np

from aerodynamic_optimizer.contracts import SimulationOutput
from aerodynamic_optimizer.paths import SU2_BIN_DIR
from ..interfaces import BaseSimulationSolver

class SU2Solver(BaseSimulationSolver):
    """Concrete implementation of the simulation solver wrapper for SU2.

    Parameters
    ----------
    bin_dir : Path, optional
        Directory where local SU2 binaries will be downloaded/stored.
    """

    def __init__(self, bin_dir: Optional[Path] = None):
        self.local_bin_dir = Path(bin_dir) if bin_dir else SU2_BIN_DIR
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
            local_exe = self.local_bin_dir / "bin" / self.exe_name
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
        """Parse domain parameters (xlength, ylength, imax, jmax) from the SU2 template .cfg file."""
        # Standard configuration defaults
        bounds = {"xlength": 10.0, "ylength": 2.0, "imax": 100, "jmax": 20}
        
        if not template_path.exists():
            return bounds
            
        with open(template_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.split("%")[0].strip()  # Ignore comments
                if "=" in line:
                    key, val = line.split("=", 1)
                    key = key.strip()
                    val = val.strip()
                    if key == "GRID_LENGTH":
                        bounds["xlength"] = float(val)
                    elif key == "GRID_HEIGHT":
                        bounds["ylength"] = float(val)
                    elif key == "IMAX":
                        bounds["imax"] = int(val)
                    elif key == "JMAX":
                        bounds["jmax"] = int(val)
        return bounds

    def prepare_case(
        self,
        workspace_dir: Path,
        template_path: Path,
        geometry_mask: np.ndarray,
        geometry_filename: str
    ) -> Path:
        """Prepare the SU2 simulation workspace, generate the mesh, and write case.cfg.

        Parameters
        ----------
        workspace_dir : Path
            Target run directory.
        template_path : Path
            Base configuration template.
        geometry_mask : np.ndarray
            Generic binary mask (1 for solid, 0 for fluid) from GeometryEngine.
        geometry_filename : str
            Requested name for the geometry input file (ignored for SU2 since we write mesh.su2).

        Returns
        -------
        Path
            Path to the prepared case.cfg file.
        """
        workspace_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. Clean output files (history.csv, etc.)
        history_file = workspace_dir / "history.csv"
        if history_file.exists():
            history_file.unlink()

        # 2. Parse bounds from template to scale mesh
        bounds = self.parse_domain_bounds(template_path)
        xlength = bounds["xlength"]
        ylength = bounds["ylength"]

        # 3. Generate structured SU2 mesh (.su2 format)
        mesh_filename = "mesh.su2"
        mesh_path = workspace_dir / mesh_filename
        self._generate_su2_mesh(mesh_path, geometry_mask, xlength, ylength)

        # 4. Read template configuration and set MESH_FILENAME
        lines = template_path.read_text(encoding="utf-8").splitlines()
        prepared_lines = []
        replaced_mesh = False

        for line in lines:
            stripped = line.strip()
            if stripped and not stripped.startswith("%"):
                if stripped.split("=")[0].strip() == "MESH_FILENAME":
                    prepared_lines.append(f"MESH_FILENAME= {mesh_filename}")
                    replaced_mesh = True
                    continue
            prepared_lines.append(line)

        if not replaced_mesh:
            prepared_lines.append(f"MESH_FILENAME= {mesh_filename}")

        # 5. Write prepared case .cfg file
        case_file = workspace_dir / "case.cfg"
        case_file.write_text("\n".join(prepared_lines) + "\n", encoding="utf-8")

        return case_file

    def get_progress(self, workspace_dir: Path, case_file: Path) -> float:
        """Calculate simulation completion progress (0.0 to 1.0) dynamically from history.csv."""
        history_file = workspace_dir / "history.csv"
        if not history_file.exists():
            return 0.0
        try:
            with open(history_file, "r", encoding="utf-8") as f:
                # Count non-empty lines in history file minus the header row
                lines = [line for line in f if line.strip()]
            current_iter = max(0, len(lines) - 1)
            
            # Find max iterations from case_file .cfg
            max_iter = 200  # Default fallback
            if case_file.exists():
                with open(case_file, "r") as f:
                    for line in f:
                        line = line.split("%")[0].strip()
                        if "=" in line:
                            key, val = line.split("=", 1)
                            if key.strip() == "ITER":
                                max_iter = int(val.strip())
                                break
            
            return min(1.0, current_iter / max_iter) if max_iter > 0 else 0.0
        except Exception:
            return 0.0

    def get_output_dir(self, workspace_dir: Path, case_file: Path) -> Path:
        """Return the directory containing output results (e.g. history.csv)."""
        return workspace_dir

    def get_case_file_pattern(self) -> str:
        """Return glob pattern for SU2 case configuration files."""
        return "*.cfg"

    def has_valid_output(self, workspace_dir: Path, case_file: Path) -> bool:
        """Return True when a non-empty SU2 history.csv file exists."""
        history_file = workspace_dir / "history.csv"
        return history_file.is_file() and history_file.stat().st_size > 0

    def get_input_patterns(self) -> List[str]:
        return ["*.cfg", "*.su2"]

    @staticmethod
    def parse_history_file(file_path: Union[str, Path]) -> np.ndarray:
        """Parse iteration drag coefficient history from an SU2 ``history.csv`` file."""
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"SU2 history file not found: {file_path}")

        with open(path, "r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            try:
                raw_headers = next(reader)
            except StopIteration as exc:
                raise ValueError(f"SU2 history file is empty: {file_path}") from exc

            headers = [h.strip().strip('"').upper() for h in raw_headers]
            cd_idx: Optional[int] = None
            for candidate in ("CD", "DRAG"):
                if candidate in headers:
                    cd_idx = headers.index(candidate)
                    break

            if cd_idx is None:
                raise ValueError(
                    f"Neither 'CD' nor 'DRAG' column found in {file_path}. "
                    f"Available columns: {headers}"
                )

            cd_values: List[float] = []
            for row in reader:
                if not row or len(row) <= cd_idx:
                    continue
                val_str = row[cd_idx].strip()
                if not val_str:
                    continue
                cd_values.append(float(val_str))

        if not cd_values:
            raise ValueError(f"No data rows found in SU2 history file: {file_path}")

        return np.asarray(cd_values, dtype=np.float64)

    def read_results(
        self,
        output_dir: Path,
        time_slice_start: float = 0.85,
        time_slice_end: float = 1.00,
        last_only: bool = False,
    ) -> SimulationOutput:
        """Read SU2 ``history.csv`` steady-state Cd tail into ``SimulationOutput``."""
        out_path = Path(output_dir)
        if not out_path.exists():
            raise FileNotFoundError(
                f"Simulation output directory not found: {out_path}"
            )

        cd_history = self.parse_history_file(out_path / "history.csv")
        num_items = len(cd_history)
        if last_only:
            sliced_cd = cd_history[-1:]
        else:
            start_idx = max(0, min(int(time_slice_start * num_items), num_items - 1))
            end_idx = max(start_idx + 1, min(int(time_slice_end * num_items), num_items))
            sliced_cd = cd_history[start_idx:end_idx]

        diverged = bool(
            len(sliced_cd) == 0
            or np.isnan(sliced_cd).any()
            or np.isinf(sliced_cd).any()
        )
        return SimulationOutput(
            status="success",
            output_dir=out_path,
            cd_series=sliced_cd,
            diverged=diverged,
        )


    def _download_and_extract_su2(self):
        """Download and extract pre-compiled SU2 release for Linux into local repo folder."""
        self.local_bin_dir.mkdir(parents=True, exist_ok=True)
        
        # URL of precompiled SU2 v8.0.1 for Linux
        url = "https://github.com/su2code/SU2/releases/download/v8.0.1/SU2-v8.0.1-linux64.zip"
        archive_path = self.local_bin_dir / "su2.zip"
        
        print(f"Downloading {url}...")
        urllib.request.urlretrieve(url, archive_path)
        
        print("Extracting SU2 archive...")
        with zipfile.ZipFile(archive_path, 'r') as zip_ref:
            zip_ref.extractall(self.local_bin_dir)
            
        archive_path.unlink()
        
        # Ensure execution permissions on bin executables
        bin_path = self.local_bin_dir / "bin"
        if bin_path.exists():
            for item in bin_path.iterdir():
                if item.is_file():
                    item.chmod(item.stat().st_mode | 0o111)

    def _generate_su2_mesh(self, mesh_path: Path, geometry_mask: np.ndarray, xlength: float, ylength: float):
        """Generate structured 2D quad mesh in .su2 format from the binary geometry mask."""
        ny, nx = geometry_mask.shape
        dx = xlength / nx
        dy = ylength / ny

        # 1. Identify which cells are fluid (0)
        # Cells are indexed (cx, cy) where 0 <= cx < nx and 0 <= cy < ny
        fluid_cells = []
        for cy in range(ny):
            for cx in range(nx):
                if geometry_mask[cy, cx] == 0:
                    fluid_cells.append((cx, cy))

        # 2. Collect all active nodes (corners of fluid cells) and map them to sequential IDs
        # Node key is (nx_idx, ny_idx) where 0 <= nx_idx <= nx and 0 <= ny_idx <= ny
        active_nodes = sorted(list({
            (cx + ox, cy + oy)
            for cx, cy in fluid_cells
            for ox in (0, 1)
            for oy in (0, 1)
        }))
        node_to_id = {node: i for i, node in enumerate(active_nodes)}

        # 3. Classify edges to extract boundary tags
        # An edge is represented as a sorted tuple of two node keys
        # We count occurrences of edges across all fluid cells to identify boundary edges (count == 1)
        edge_to_cells = {}
        for cx, cy in fluid_cells:
            # 4 corner nodes of this cell
            n0 = (cx, cy)
            n1 = (cx + 1, cy)
            n2 = (cx + 1, cy + 1)
            n3 = (cx, cy + 1)
            
            cell_edges = [
                (n0, n1),
                (n1, n2),
                (n2, n3),
                (n3, n0)
            ]
            for edge in cell_edges:
                sorted_edge = tuple(sorted(edge))
                if sorted_edge not in edge_to_cells:
                    edge_to_cells[sorted_edge] = []
                edge_to_cells[sorted_edge].append((cx, cy))

        # Filter for boundary edges (shared by exactly 1 fluid cell)
        boundary_edges = [edge for edge, cells in edge_to_cells.items() if len(cells) == 1]

        # Group boundary edges by SU2 marker tags
        markers: Dict[str, Set[Tuple[Tuple[int, int], Tuple[int, int]]]] = {
            "inlet": set(),
            "outlet": set(),
            "top_wall": set(),
            "bottom_wall": set(),
            "obstacle": set()
        }

        for edge in boundary_edges:
            n1, n2 = edge
            x1, y1 = n1
            x2, y2 = n2

            # Classify boundary edge based on physical coordinate bounds
            if x1 == 0 and x2 == 0:
                markers["inlet"].add(edge)
            elif x1 == nx and x2 == nx:
                markers["outlet"].add(edge)
            elif y1 == ny and y2 == ny:
                markers["top_wall"].add(edge)
            elif y1 == 0 and y2 == 0:
                markers["bottom_wall"].add(edge)
            else:
                markers["obstacle"].add(edge)

        # 4. Write .su2 mesh file
        with open(mesh_path, "w", encoding="utf-8") as f:
            # Dimension
            f.write("NDIME= 2\n")
            
            # Elements (quadrilaterals, type 9)
            f.write(f"NELEM= {len(fluid_cells)}\n")
            for idx, (cx, cy) in enumerate(fluid_cells):
                n0 = node_to_id[(cx, cy)]
                n1 = node_to_id[(cx + 1, cy)]
                n2 = node_to_id[(cx + 1, cy + 1)]
                n3 = node_to_id[(cx, cy + 1)]
                f.write(f"9 {n0} {n1} {n2} {n3} {idx}\n")

            # Points (coordinates)
            f.write(f"NPOIN= {len(active_nodes)}\n")
            for idx, (nx_idx, ny_idx) in enumerate(active_nodes):
                x_coord = nx_idx * dx
                y_coord = ny_idx * dy
                f.write(f"{x_coord:.6f} {y_coord:.6f} {idx}\n")

            # Markers (boundaries)
            # Remove any empty markers to avoid SU2 parsing issues
            active_markers = {k: v for k, v in markers.items() if len(v) > 0}
            f.write(f"NMARK= {len(active_markers)}\n")
            for tag, edges in active_markers.items():
                f.write(f"MARKER_TAG= {tag}\n")
                f.write(f"MARKER_ELEMS= {len(edges)}\n")
                # Write edge line element (type 3)
                for edge in edges:
                    n1 = node_to_id[edge[0]]
                    n2 = node_to_id[edge[1]]
                    f.write(f"3 {n1} {n2}\n")
