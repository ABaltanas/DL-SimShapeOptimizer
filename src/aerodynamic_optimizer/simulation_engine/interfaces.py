from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Union
import numpy as np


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
    def get_input_patterns(self) -> List[str]:
        """Get input file patterns for workspace sync tracking.

        Returns
        -------
        List[str]
            List of glob patterns.
        """
        return ["*.dat", "*.pgm"]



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
