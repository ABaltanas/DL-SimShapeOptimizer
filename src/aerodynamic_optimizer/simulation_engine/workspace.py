import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import List, Optional
from .interfaces import BaseSimulationSolver, BaseWorkspaceManager


class LocalWorkspaceManager(BaseWorkspaceManager):
    """Concrete workspace manager handling workspace synchronization checks.

    Parameters
    ----------
    sync_filename : str, default "sync_status.json"
        Filename of the synchronization tracking file.
    input_patterns : List[str], optional
        List of glob patterns for input files to track. Defaults to ["*.dat", "*.pgm"].
    """

    def __init__(self, sync_filename: str = "sync_status.json", input_patterns: List[str] = None):
        self.sync_filename = sync_filename
        self.input_patterns = input_patterns or ["*.dat", "*.pgm"]

    def scan_workspaces(self, base_path: Path) -> List[Path]:
        """Find directories matching `run_*` pattern inside `base_path`.

        Parameters
        ----------
        base_path : Path
            Base directory containing run directories.

        Returns
        -------
        List[Path]
            List of absolute paths to workspaces, sorted alphabetically/numerically.
        """
        base = Path(base_path)
        if not base.exists() or not base.is_dir():
            return []

        workspaces = [
            p for p in base.iterdir() if p.is_dir() and p.name.startswith("run_")
        ]
        return sorted(workspaces, key=lambda p: p.name)

    def compute_inputs_hash(self, workspace_dir: Path) -> str:
        """Compute SHA-256 hash of all configured input files in the workspace.

        Parameters
        ----------
        workspace_dir : Path
            Path to the workspace directory.

        Returns
        -------
        str
            Calculated hex digest.
        """
        # Discover all files matching the configured input patterns
        files_set = set()
        for pattern in self.input_patterns:
            files_set.update(workspace_dir.glob(pattern))
        
        files = sorted(list(files_set))
        hasher = hashlib.sha256()
        for file_path in files:
            if file_path.is_file() and file_path.name != self.sync_filename:
                with open(file_path, "rb") as f:
                    for chunk in iter(lambda: f.read(4096), b""):
                        hasher.update(chunk)
        return hasher.hexdigest()

    def is_out_of_sync(
        self,
        workspace_dir: Path,
        solver: Optional[BaseSimulationSolver] = None,
    ) -> bool:
        """Verify if solver output artifacts align with current inputs.

        When ``solver`` is provided, output validity is delegated directly to
        ``solver.has_valid_output(workspace_dir, case_file)``.
        """
        case_files = []
        for pattern in self.input_patterns:
            if pattern.endswith((".dat", ".cfg", ".json")) or pattern == "*":
                case_files.extend(workspace_dir.glob(pattern))

        if not case_files:
            case_files = list(workspace_dir.glob("*.dat")) or list(
                workspace_dir.glob("*.cfg")
            )

        if not case_files:
            return True

        case_file = sorted(case_files)[0]
        if solver is not None and hasattr(solver, "has_valid_output"):
            valid = solver.has_valid_output(workspace_dir, case_file)
            if isinstance(valid, bool) and not valid:
                return True
        elif case_file.suffix == ".cfg":
            history_file = workspace_dir / "history.csv"
            if not history_file.is_file() or history_file.stat().st_size == 0:
                return True
        else:
            case_name = case_file.stem
            output_dir = workspace_dir / f"{case_name}_Output"
            if not output_dir.exists() or not output_dir.is_dir():
                return True
            if not any(output_dir.iterdir()):
                return True

        # Check sync file status
        sync_file = workspace_dir / self.sync_filename
        if not sync_file.exists():
            return True

        try:
            with open(sync_file, "r") as f:
                data = json.load(f)
            if data.get("status") != "success":
                return True

            current_hash = self.compute_inputs_hash(workspace_dir)
            return current_hash != data.get("input_hash")
        except (json.JSONDecodeError, IOError, KeyError):
            return True

    def update_sync_state(self, workspace_dir: Path, status: str) -> None:
        """Create or update the synchronization state JSON file.

        Parameters
        ----------
        workspace_dir : Path
            Path to the workspace directory.
        status : str
            Simulation status indicator.
        """
        sync_file = workspace_dir / self.sync_filename
        try:
            input_hash = self.compute_inputs_hash(workspace_dir)
        except Exception:
            input_hash = ""

        payload = {
            "input_hash": input_hash,
            "last_run_timestamp": datetime.now().isoformat(),
            "status": status,
        }
        with open(sync_file, "w") as f:
            json.dump(payload, f, indent=2)
