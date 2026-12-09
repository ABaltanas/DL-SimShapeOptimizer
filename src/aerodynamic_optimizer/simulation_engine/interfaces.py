from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Union
import numpy as np

from aerodynamic_optimizer.contracts import SimulationOutput, TrainingSnapshot


class BaseSimulationSolver(ABC):
    """Abstract base class representing a generic CFD solver wrapper."""

    @abstractmethod
    def build_solver(self) -> bool:
        """Compile/build the simulation solver executable if necessary.

        Returns
        -------
        bool
            True if build successful (or binary ready), False otherwise.
        """
        pass

    @abstractmethod
    def run_simulation(self, case_file: Path) -> int:
        """Execute the simulation for a prepared case.

        Parameters
        ----------
        case_file : Path
            Path to the main case configuration file or folder.

        Returns
        -------
        int
            Return code (0 for success).
        """
        pass

    @abstractmethod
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
        pass

    @abstractmethod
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
        pass

    @abstractmethod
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
        pass

    @abstractmethod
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
        pass

    def get_case_file_pattern(self) -> str:
        """Get glob pattern used to locate the main case configuration file.

        Returns
        -------
        str
            Glob pattern (default ``"*.dat"``).
        """
        return "*.dat"

    def has_valid_output(self, workspace_dir: Path, case_file: Path) -> bool:
        """Check whether valid solver output exists for a prepared case.

        Parameters
        ----------
        workspace_dir : Path
            Target run directory.
        case_file : Path
            The main case configuration file path.

        Returns
        -------
        bool
            True if non-empty output artifacts exist, False otherwise.
        """
        out_dir = self.get_output_dir(workspace_dir, case_file)
        return out_dir.exists() and out_dir.is_dir() and any(out_dir.iterdir())

    def get_input_patterns(self) -> List[str]:
        """Get input file patterns for workspace sync tracking.

        Returns
        -------
        List[str]
            List of glob patterns.
        """
        return ["*.dat", "*.pgm"]

    def read_results(
        self,
        output_dir: Path,
        time_slice_start: float = 0.85,
        time_slice_end: float = 1.00,
        last_only: bool = False,
    ) -> SimulationOutput:
        """Read solver-native output files into a standardized ``SimulationOutput``."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement read_results()."
        )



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
    def is_out_of_sync(
        self,
        workspace_dir: Path,
        solver: Optional[BaseSimulationSolver] = None,
    ) -> bool:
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


class BaseTrainingMonitor(ABC):
    """Abstract unidirectional observer for simulation progress and training metrics."""

    @abstractmethod
    def on_sim_start(self, tasks: List[str]) -> None:
        """Initialize progress tracking for a batch of CFD workspaces."""
        pass

    @abstractmethod
    def on_sim_progress(self, task_id: int, progress: float, status: str) -> None:
        """Update progress for a single CFD workspace."""
        pass

    @abstractmethod
    def on_sim_finish(self) -> None:
        """Finalize display after a batch of CFD runs completes."""
        pass

    def on_training_update(self, snapshot: TrainingSnapshot) -> None:
        """Receive a read-only ``TrainingSnapshot`` from the orchestrator."""
        return None


class BaseProgressPrinter(BaseTrainingMonitor):
    """Backward-compatible progress printer interface mapping to ``BaseTrainingMonitor``."""

    @abstractmethod
    def initialize_display(self, tasks: List[str]) -> None:
        pass

    @abstractmethod
    def update_progress(self, task_id: int, progress: float, status: str) -> None:
        pass

    @abstractmethod
    def finalize_display(self) -> None:
        pass

    def on_sim_start(self, tasks: List[str]) -> None:
        self.initialize_display(tasks)

    def on_sim_progress(self, task_id: int, progress: float, status: str) -> None:
        self.update_progress(task_id, progress, status)

    def on_sim_finish(self) -> None:
        self.finalize_display()
