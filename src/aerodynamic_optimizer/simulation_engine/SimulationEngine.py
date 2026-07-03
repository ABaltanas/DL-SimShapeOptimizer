import hashlib
import json
import os
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional


class BaseSimulationSolver(ABC):
    """Abstract base class for simulation solvers."""

    @abstractmethod
    def build_solver(self) -> bool:
        """Compile/build the simulation solver executable.

        Returns
        -------
        bool
            True if the build was successful, False otherwise.
        """
        pass

    @abstractmethod
    def run_simulation(self, case_file: Path) -> int:
        """Run the simulation case.

        Parameters
        ----------
        case_file : Path
            Path to the .dat case configuration file.

        Returns
        -------
        int
            The return code of the execution process (0 for success).
        """
        pass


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


class BaseWorkspaceManager(ABC):
    """Abstract base class for workspace managers."""

    @abstractmethod
    def scan_workspaces(self, base_path: Path) -> List[Path]:
        """Scan base path to find all workspace directories.

        Parameters
        ----------
        base_path : Path
            The base folder path to search.

        Returns
        -------
        List[Path]
            Sorted list of workspace directories.
        """
        pass

    @abstractmethod
    def is_out_of_sync(self, workspace_dir: Path) -> bool:
        """Check if output files match the input files.

        Parameters
        ----------
        workspace_dir : Path
            Directory of the workspace to check.

        Returns
        -------
        bool
            True if out of sync, False if synced.
        """
        pass

    @abstractmethod
    def update_sync_state(self, workspace_dir: Path, status: str) -> None:
        """Update workspace sync state indicators.

        Parameters
        ----------
        workspace_dir : Path
            Directory of the workspace.
        status : str
            Simulation status ("success" or "failed").
        """
        pass


class LocalWorkspaceManager(BaseWorkspaceManager):
    """Concrete workspace manager handling workspace synchronization checks.

    Parameters
    ----------
    sync_filename : str, default "sync_status.json"
        Filename of the synchronization tracking file.
    """

    def __init__(self, sync_filename: str = "sync_status.json"):
        self.sync_filename = sync_filename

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
        """Compute SHA-256 hash of all input .dat and .pgm files in workspace.

        Parameters
        ----------
        workspace_dir : Path
            Path to the workspace directory.

        Returns
        -------
        str
            Calculated hex digest.
        """
        files = sorted(
            list(workspace_dir.glob("*.dat")) + list(workspace_dir.glob("*.pgm"))
        )
        hasher = hashlib.sha256()
        for file_path in files:
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hasher.update(chunk)
        return hasher.hexdigest()

    def is_out_of_sync(self, workspace_dir: Path) -> bool:
        """Verify if output VTK directory contents align with current inputs.

        Parameters
        ----------
        workspace_dir : Path
            Path to the workspace directory.

        Returns
        -------
        bool
            True if out of sync, False if synced.
        """
        # 1. Look for .dat file (must exist)
        dat_files = list(workspace_dir.glob("*.dat"))
        if not dat_files:
            return True

        case_file = dat_files[0]
        case_name = case_file.stem
        output_dir = workspace_dir / f"{case_name}_Output"

        # Output folder must exist and have at least one VTK file
        if not output_dir.exists() or not output_dir.is_dir():
            return True

        vtk_files = list(output_dir.glob("*.vtk"))
        if not vtk_files:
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


class BaseProgressPrinter(ABC):
    """Abstract base class for progress printers."""

    @abstractmethod
    def initialize_display(self, tasks: List[str]) -> None:
        """Set up initial UI layout for the task keys.

        Parameters
        ----------
        tasks : List[str]
            Identifiers of the tasks/runs to track.
        """
        pass

    @abstractmethod
    def update_progress(self, task_id: int, progress: float, status: str) -> None:
        """Update progress value and label of a specific task.

        Parameters
        ----------
        task_id : int
            Indices of the task.
        progress : float
            Value between 0.0 and 1.0.
        status : str
            State text description.
        """
        pass

    @abstractmethod
    def finalize_display(self) -> None:
        """Finalize UI layout updates."""
        pass


class MinimalistConsolePrinter(BaseProgressPrinter):
    """Concrete console printer using cursor manipulation for in-place updates."""

    def __init__(self):
        self.tasks: List[str] = []
        self._initialized: bool = False

    def initialize_display(self, tasks: List[str]) -> None:
        """Draw initial queued state lines.

        Parameters
        ----------
        tasks : List[str]
            Identifiers of the tasks/runs to track.
        """
        self.tasks = tasks
        for task in tasks:
            sys.stdout.write(f"[Case {task}]: [░░░░░░░░░░░░░░░░░░░░] 0% Queued...\n")
        sys.stdout.flush()
        self._initialized = True

    def update_progress(self, task_id: int, progress: float, status: str) -> None:
        """Rewrite dynamic line status.

        Parameters
        ----------
        task_id : int
            Index of the task.
        progress : float
            Value between 0.0 and 1.0.
        status : str
            State text description.
        """
        if not self._initialized:
            return

        lines_to_go_up = len(self.tasks) - task_id
        # Move up to target line and return to start
        sys.stdout.write(f"\033[{lines_to_go_up}A\r")

        # Construct status display elements
        pct = int(min(1.0, max(0.0, progress)) * 100)
        bar_len = int(min(1.0, max(0.0, progress)) * 20)
        bar = "█" * bar_len + "░" * (20 - bar_len)

        if status == "success":
            status_text = "Done ✓"
        elif status == "failed":
            status_text = "Failed ✗"
        else:
            status_text = status

        line_content = f"[Case {self.tasks[task_id]}]: [{bar}] {pct}% {status_text}"
        # Clear line from cursor, write content
        sys.stdout.write(f"\033[K{line_content}")

        # Return cursor back to bottom
        sys.stdout.write(f"\033[{lines_to_go_up}B\r")
        sys.stdout.flush()

    def finalize_display(self) -> None:
        """Add terminal line offset."""
        sys.stdout.flush()
        self._initialized = False


class SimulationEngine:
    """Orchestrator class managing compilation, execution, and tracking.

    Parameters
    ----------
    solver : BaseSimulationSolver
        Solver execution strategy.
    workspace_manager : BaseWorkspaceManager
        Directory state tracking strategy.
    progress_printer : BaseProgressPrinter
        Status console reporting strategy.
    base_path : Path
        Root path containing run folders.
    max_workers : int
        Process Pool scaling constraints.
    """

    def __init__(
        self,
        solver: BaseSimulationSolver,
        workspace_manager: BaseWorkspaceManager,
        progress_printer: BaseProgressPrinter,
        base_path: Path,
        max_workers: int,
    ):
        self.solver = solver
        self.workspace_manager = workspace_manager
        self.progress_printer = progress_printer
        self.base_path = Path(base_path).resolve()
        self.max_workers = max_workers

    def check_all_simulations(self) -> Dict[str, str]:
        """Perform dry-run workspace status mapping without running solver.

        Returns
        -------
        Dict[str, str]
            Map of workspace path string to sync state status.
        """
        workspaces = self.workspace_manager.scan_workspaces(self.base_path)
        status_map = {}
        print("--- Simulation Sync Status Check (Dry-Run) ---")
        for ws in workspaces:
            dat_files = list(ws.glob("*.dat"))
            if not dat_files:
                state = "invalid (missing case .dat)"
            else:
                state = (
                    "synced"
                    if not self.workspace_manager.is_out_of_sync(ws)
                    else "out_of_sync"
                )
            status_map[str(ws)] = state
            print(f"Workspace {ws.name}: {state}")
        print("----------------------------------------------")
        return status_map

    def _parse_case_params(self, case_file: Path) -> Dict[str, str]:
        """Parse configuration parameters from .dat case file."""
        params = {}
        try:
            with open(case_file, "r") as f:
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

    def run_all_simulations(self) -> Dict[str, str]:
        """Compile solver and execute all out-of-sync case runs in parallel.

        Returns
        -------
        Dict[str, str]
            Mapping of workspace path strings to execution results.
        """
        # 1. Compile solver
        if not self.solver.build_solver():
            print("Error: Failed to build the simulation solver.")
            return {}

        # 2. Identify workspaces and status
        workspaces = self.workspace_manager.scan_workspaces(self.base_path)
        if not workspaces:
            return {}

        results_map = {}
        execution_queue: List[Path] = []
        task_names: List[str] = [ws.name for ws in workspaces]

        # Scan for out-of-sync workspaces
        for ws in workspaces:
            dat_files = list(ws.glob("*.dat"))
            if not dat_files:
                results_map[str(ws)] = "invalid"
            elif self.workspace_manager.is_out_of_sync(ws):
                execution_queue.append(ws)
                results_map[str(ws)] = "pending"
            else:
                results_map[str(ws)] = "skipped"

        # Initialize progress printer
        self.progress_printer.initialize_display(task_names)

        # Update initial skipping labels
        for idx, ws in enumerate(workspaces):
            if results_map[str(ws)] == "skipped":
                self.progress_printer.update_progress(idx, 1.0, "success")
            elif results_map[str(ws)] == "invalid":
                self.progress_printer.update_progress(idx, 0.0, "failed")

        if not execution_queue:
            self.progress_printer.finalize_display()
            return results_map

        # Clear output directories for pending simulations
        expected_files_map = {}
        output_dirs_map = {}
        for ws in execution_queue:
            dat_file = list(ws.glob("*.dat"))[0]
            case_name = dat_file.stem
            out_dir = ws / f"{case_name}_Output"
            output_dirs_map[ws] = out_dir

            # Empty directory contents
            if out_dir.exists():
                for item in out_dir.iterdir():
                    if item.is_file():
                        item.unlink()
            else:
                out_dir.mkdir(parents=True, exist_ok=True)

            # Determine expected VTK files count
            params = self._parse_case_params(dat_file)
            try:
                t_end = float(params.get("t_end", 0.0))
                dt_value = float(params.get("dt_value", 1.0))
                expected = int(t_end / dt_value) + 1 if dt_value > 0 else 1
            except (ValueError, TypeError):
                expected = 20  # default fallback
            expected_files_map[ws] = expected

        # Run process pool for concurrent simulations
        futures = {}
        ws_to_task_idx = {ws.name: idx for idx, ws in enumerate(workspaces)}

        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            for ws in execution_queue:
                dat_file = list(ws.glob("*.dat"))[0]
                task_idx = ws_to_task_idx[ws.name]
                self.progress_printer.update_progress(task_idx, 0.05, "Starting...")
                # Submit simulation execution process
                future = executor.submit(self.solver.run_simulation, dat_file)
                futures[future] = (ws, task_idx)

            # Poll directories to update progress bars while tasks execute
            active_futures = list(futures.keys())
            while active_futures:
                next_active = []
                for fut in active_futures:
                    ws, task_idx = futures[fut]
                    if not fut.done():
                        next_active.append(fut)
                        out_dir = output_dirs_map[ws]
                        expected = expected_files_map[ws]
                        try:
                            vtk_count = len(list(out_dir.glob("*.vtk")))
                            progress = min(0.95, vtk_count / expected)
                            self.progress_printer.update_progress(
                                task_idx, progress, "Simulating..."
                            )
                        except Exception:
                            pass
                    else:
                        # Future just completed. Update sync state and progress printer immediately.
                        try:
                            return_code = fut.result()
                            if return_code == 0:
                                self.workspace_manager.update_sync_state(ws, "success")
                                self.progress_printer.update_progress(
                                    task_idx, 1.0, "success"
                                )
                                results_map[str(ws)] = "success"
                            else:
                                self.workspace_manager.update_sync_state(ws, "failed")
                                self.progress_printer.update_progress(task_idx, 0.0, "failed")
                                results_map[str(ws)] = "failed"
                        except Exception:
                            self.workspace_manager.update_sync_state(ws, "failed")
                            self.progress_printer.update_progress(task_idx, 0.0, "failed")
                            results_map[str(ws)] = "failed"
                time.sleep(0.2)
                active_futures = next_active

        self.progress_printer.finalize_display()
        return results_map
