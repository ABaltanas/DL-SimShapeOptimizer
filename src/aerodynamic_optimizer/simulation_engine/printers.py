import sys
from typing import List
from .interfaces import BaseProgressPrinter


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
