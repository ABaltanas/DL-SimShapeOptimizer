import os
import subprocess
from pathlib import Path
from typing import Dict, Union
import numpy as np
from ..interfaces import BaseSimulationSolver


class FluidchenSolver(BaseSimulationSolver):
    """Concrete implementation of the simulation solver wrapper for Fluidchen.

    Parameters
    ----------
    build_path : Path
        Directory where Fluidchen should be compiled.
    source_path : Path
        Directory containing Fluidchen source code.
    """

    def __init__(self, build_path: Path, source_path: Path):
        self.build_path = Path(build_path).resolve()
        self.source_path = Path(source_path).resolve()

    def build_solver(self) -> bool:
        """Compile Fluidchen C++ solver using CMake and make.

        Returns
        -------
        bool
            True if successfully compiled, False otherwise.
        """
        exe_path = self.build_path / "fluidchen"
        if exe_path.exists() and os.access(exe_path, os.X_OK):
            return True

        self.build_path.mkdir(parents=True, exist_ok=True)
        try:
            # 1. Run CMake configuration
            subprocess.run(
                ["cmake", "-DCMAKE_BUILD_TYPE=RELEASE", str(self.source_path)],
                cwd=str(self.build_path),
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            # 2. Run Make build
            subprocess.run(
                ["make", "-j"],
                cwd=str(self.build_path),
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return exe_path.exists() and os.access(exe_path, os.X_OK)
        except subprocess.SubprocessError:
            return False

    def run_simulation(self, case_file: Path) -> int:
        """Execute the Fluidchen solver binary with the specified case file.

        Parameters
        ----------
        case_file : Path
            Path to the .dat case configuration file.

        Returns
        -------
        int
            Subprocess return code (0 for success).
        """
        exe_path = self.build_path / "fluidchen"
        if not exe_path.exists():
            raise FileNotFoundError(
                f"Fluidchen executable not found at {exe_path}. Build it first."
            )

        try:
            result = subprocess.run(
                [str(exe_path), str(case_file)],
                cwd=str(case_file.parent),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return result.returncode
        except subprocess.SubprocessError:
            return -1

    def parse_domain_bounds(self, template_path: Path) -> Dict[str, Union[float, int]]:
        """Parse domain parameters (xlength, ylength, imax, jmax) from a case template.

        Parameters
        ----------
        template_path : Path
            Path to the template configuration file or directory.

        Returns
        -------
        Dict[str, Union[float, int]]
            Dictionary with keys: 'xlength', 'ylength', 'imax', 'jmax'.
        """
        bounds = {}
        if not template_path.exists():
            return {"xlength": 10.0, "ylength": 2.0, "imax": 100, "jmax": 20}
        with open(template_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) >= 2:
                    key = parts[0].strip().replace(":", "")
                    val = parts[1].strip()
                    if key in {"xlength", "ylength"}:
                        bounds[key] = float(val)
                    elif key in {"imax", "jmax"}:
                        bounds[key] = int(val)
        required = {"xlength", "ylength", "imax", "jmax"}
        missing = required - set(bounds.keys())
        if missing:
            return {"xlength": 10.0, "ylength": 2.0, "imax": 100, "jmax": 20}
        return bounds

    def prepare_case(
        self,
        workspace_dir: Path,
        template_path: Path,
        geometry_mask: np.ndarray,
        geometry_filename: str
    ) -> Path:
        """Prepare the simulation workspace, format and write the geometry,
        and copy/configure case files.

        Parameters
        ----------
        workspace_dir : Path
            Target run directory.
        template_path : Path
            Base configuration template.
        geometry_mask : np.ndarray
            Generic binary mask (1 for solid, 0 for fluid) from GeometryEngine.
        geometry_filename : str
            Requested name for the geometry input file (e.g. 'geometry.pgm').

        Returns
        -------
        Path
            Path to the prepared case file or main directory to pass to run_simulation.
        """
        # 1. Clean the workspace directory for output files
        case_name = "fluidchen"
        out_dir = workspace_dir / f"{case_name}_Output"
        if out_dir.exists():
            for item in out_dir.iterdir():
                if item.is_file():
                    item.unlink()
        else:
            out_dir.mkdir(parents=True, exist_ok=True)

        # 2. Convert and write the geometry mask to Fluidchen format (.pgm)
        ny, nx = geometry_mask.shape
        fluidchen_mask = np.zeros((ny, nx), dtype=np.uint8)
        
        # Obstacle/fairing cells
        fluidchen_mask[geometry_mask == 1] = 3
        # Top and bottom walls
        fluidchen_mask[0, :] = 3
        fluidchen_mask[-1, :] = 3
        # Left inflow (excluding corners)
        fluidchen_mask[1:-1, 0] = 1
        # Right outflow (excluding corners)
        fluidchen_mask[1:-1, -1] = 2

        geometry_path = workspace_dir / geometry_filename
        with open(geometry_path, 'w', encoding="utf-8") as f:
            f.write("P2\n")
            f.write("# Geometry file generated by FluidchenSolver wrapper\n")
            f.write(f"{nx} {ny}\n")
            f.write("3\n")
            for row in fluidchen_mask:
                line = " ".join(str(int(val)) for val in row)
                f.write(line + "\n")
            f.write("\n# Legend:\n# 0  Fluid\n# 1  Inflow\n# 2  Outflow\n# 3  Wall/Obstacle\n")

        # 3. Read template and replace geo_file with the geometry name
        lines = template_path.read_text(encoding="utf-8").splitlines()
        prepared_lines = []
        replaced_geo_file = False

        for line in lines:
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                parts = stripped.split()
                if parts[0] == "geo_file":
                    prepared_lines.append(f"geo_file     {geometry_filename}")
                    replaced_geo_file = True
                    continue
            prepared_lines.append(line)

        if not replaced_geo_file:
            prepared_lines.insert(0, f"geo_file     {geometry_filename}")

        # 4. Write prepared case .dat file
        case_file = workspace_dir / f"{case_name}.dat"
        case_file.write_text("\n".join(prepared_lines) + "\n", encoding="utf-8")

        return case_file

    def _parse_case_params(self, case_file: Path) -> Dict[str, str]:
        """Parse configuration parameters from .dat case file."""
        params = {}
        try:
            with open(case_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    parts = line.split()
                    if len(parts) >= 2:
                        params[parts[0]] = parts[1]
        except Exception:
            pass
        return params

    def get_progress(self, workspace_dir: Path, case_file: Path) -> float:
        """Calculate simulation completion progress (0.0 to 1.0) dynamically.

        Parameters
        ----------
        workspace_dir : Path
            Target run directory.
        case_file : Path
            The main case path.

        Returns
        -------
        float
            Progress value between 0.0 and 1.0.
        """
        case_name = case_file.stem
        out_dir = workspace_dir / f"{case_name}_Output"
        if not out_dir.exists():
            return 0.0

        params = self._parse_case_params(case_file)
        try:
            t_end = float(params.get("t_end", 0.0))
            dt_value = float(params.get("dt_value", 1.0))
            expected = int(t_end / dt_value) + 1 if dt_value > 0 else 1
        except (ValueError, TypeError):
            expected = 20  # default fallback

        try:
            vtk_count = len(list(out_dir.glob("*.vtk")))
            return vtk_count / expected
        except Exception:
            return 0.0

    def get_output_dir(self, workspace_dir: Path, case_file: Path) -> Path:
        """Get the directory containing output results (VTK, CSV, etc.) for drag calculation.

        Parameters
        ----------
        workspace_dir : Path
            Target run directory.
        case_file : Path
            The main case path.

        Returns
        -------
        Path
            Directory containing simulation output files.
        """
        case_name = case_file.stem
        return workspace_dir / f"{case_name}_Output"
