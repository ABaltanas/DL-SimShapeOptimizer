"""Console progress monitor implementation."""

import sys
from typing import List

from .interfaces import BaseTrainingMonitor


class ConsoleMonitor(BaseTrainingMonitor):
    """Lightweight ANSI console monitor for CFD simulation progress."""

    def __init__(self) -> None:
        self.tasks: List[str] = []
        self._initialized: bool = False

    def on_sim_start(self, tasks: List[str]) -> None:
        """Draw initial queued state lines."""
        self.tasks = tasks
        for task in tasks:
            sys.stdout.write(f"[Case {task}]: [░░░░░░░░░░░░░░░░░░░░] 0% Queued...\n")
        sys.stdout.flush()
        self._initialized = True

    def on_sim_progress(self, task_id: int, progress: float, status: str) -> None:
        """Rewrite dynamic line status in-place."""
        if not self._initialized:
            return

        lines_to_go_up = len(self.tasks) - task_id
        sys.stdout.write(f"\033[{lines_to_go_up}A\r")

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
        sys.stdout.write(f"\033[K{line_content}")
        sys.stdout.write(f"\033[{lines_to_go_up}B\r")
        sys.stdout.flush()

    def on_sim_finish(self) -> None:
        """Flush terminal output after batch completion."""
        sys.stdout.flush()
        self._initialized = False

    # Backward-compatible aliases
    initialize_display = on_sim_start
    update_progress = on_sim_progress
    finalize_display = on_sim_finish


MinimalistConsolePrinter = ConsoleMonitor
