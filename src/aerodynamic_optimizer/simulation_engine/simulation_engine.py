import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Union

from aerodynamic_optimizer.paths import FLUIDCHEN_BUILD_DIR, FLUIDCHEN_SOURCE_DIR

# Re-expose classes for backward compatibility
from .interfaces import (
    BaseProgressPrinter,
    BaseSimulationSolver,
    BaseTrainingMonitor,
    BaseWorkspaceManager,
)
from .printers import ConsoleMonitor, MinimalistConsolePrinter
from .workspace import LocalWorkspaceManager
from .solvers.fluidchen_solver import FluidchenSolver
from .solvers.su2_solver import SU2Solver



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
        progress_printer: Optional[BaseTrainingMonitor] = None,
        base_path: Union[str, Path] = "./",
        max_workers: int = 4,
        monitor: Optional[BaseTrainingMonitor] = None,
    ):
        self.solver = solver
        self.workspace_manager = workspace_manager
        self.monitor: BaseTrainingMonitor = (
            monitor or progress_printer or ConsoleMonitor()
        )
        self.progress_printer = self.monitor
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
        raw_pattern = self.solver.get_case_file_pattern()
        case_pattern = raw_pattern if isinstance(raw_pattern, str) else "*.dat"
        status_map = {}
        print("--- Simulation Sync Status Check (Dry-Run) ---")
        for ws in workspaces:
            case_files = sorted(ws.glob(case_pattern))
            if not case_files:
                state = "invalid (missing case config)"
            else:
                state = (
                    "synced"
                    if not self.workspace_manager.is_out_of_sync(ws, solver=self.solver)
                    else "out_of_sync"
                )
            status_map[str(ws)] = state
            print(f"Workspace {ws.name}: {state}")
        print("----------------------------------------------")
        return status_map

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
        raw_pattern = self.solver.get_case_file_pattern()
        case_pattern = raw_pattern if isinstance(raw_pattern, str) else "*.dat"
        case_files_by_ws: Dict[Path, Path] = {}

        # Scan for out-of-sync workspaces
        for ws in workspaces:
            case_files = sorted(ws.glob(case_pattern))
            if not case_files:
                results_map[str(ws)] = "invalid"
            else:
                case_files_by_ws[ws] = case_files[0]
                if self.workspace_manager.is_out_of_sync(ws, solver=self.solver):
                    execution_queue.append(ws)
                    results_map[str(ws)] = "pending"
                else:
                    results_map[str(ws)] = "skipped"

        # Initialize progress monitor
        self.monitor.on_sim_start(task_names)

        # Update initial skipping labels
        for idx, ws in enumerate(workspaces):
            if results_map[str(ws)] == "skipped":
                self.monitor.on_sim_progress(idx, 1.0, "success")
            elif results_map[str(ws)] == "invalid":
                self.monitor.on_sim_progress(idx, 0.0, "failed")

        if not execution_queue:
            self.monitor.on_sim_finish()
            return results_map

        # Map each workspace to its case file
        case_files_map = {ws: case_files_by_ws[ws] for ws in execution_queue}

        # Run process pool for concurrent simulations
        futures = {}
        ws_to_task_idx = {ws.name: idx for idx, ws in enumerate(workspaces)}

        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            for ws in execution_queue:
                case_file = case_files_map[ws]
                task_idx = ws_to_task_idx[ws.name]
                self.monitor.on_sim_progress(task_idx, 0.05, "Starting...")
                # Submit simulation execution process
                future = executor.submit(self.solver.run_simulation, case_file)
                futures[future] = (ws, task_idx, case_file)

            # Poll directories to update progress bars while tasks execute
            active_futures = list(futures.keys())
            while active_futures:
                next_active = []
                for fut in active_futures:
                    ws, task_idx, case_file = futures[fut]
                    if not fut.done():
                        next_active.append(fut)
                        try:
                            if hasattr(self.solver, "get_progress"):
                                progress = self.solver.get_progress(ws, case_file)
                            else:
                                progress = 0.5
                            progress = min(0.95, max(0.0, progress))
                            self.monitor.on_sim_progress(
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
                                self.monitor.on_sim_progress(
                                    task_idx, 1.0, "success"
                                )
                                results_map[str(ws)] = "success"
                            else:
                                self.workspace_manager.update_sync_state(ws, "failed")
                                self.monitor.on_sim_progress(task_idx, 0.0, "failed")
                                results_map[str(ws)] = "failed"
                        except Exception:
                            self.workspace_manager.update_sync_state(ws, "failed")
                            self.monitor.on_sim_progress(task_idx, 0.0, "failed")
                            results_map[str(ws)] = "failed"
                time.sleep(0.2)
                active_futures = next_active

        self.monitor.on_sim_finish()
        return results_map


def get_solver_for_study(study_dir: Path) -> BaseSimulationSolver:
    """Detect and instantiate the appropriate CFD solver for a weight study.

    Looks for *.cfg files inside the study's simulation directory to choose
    SU2Solver, falling back to FluidchenSolver otherwise.
    """
    study_path = Path(study_dir)
    simulation_dir = study_path / "simulation"
    cfg_files = list(simulation_dir.glob("*.cfg"))
    if not cfg_files:
        cfg_files = list(study_path.glob("*.cfg"))

    if cfg_files:
        return SU2Solver()
    return FluidchenSolver(
        build_path=FLUIDCHEN_BUILD_DIR,
        source_path=FLUIDCHEN_SOURCE_DIR,
    )

