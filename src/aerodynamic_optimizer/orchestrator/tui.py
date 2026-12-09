"""Rich terminal user interface progress printer for GNN training."""

import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

from aerodynamic_optimizer.contracts import TrainingSnapshot
from aerodynamic_optimizer.simulation_engine.interfaces import BaseTrainingMonitor


class NullWriter:
    """No-op stream wrapper used to silence stdout while Rich Live TUI is active."""

    def write(self, text: str) -> None:
        pass

    def flush(self) -> None:
        pass


class RichTUIMonitor(BaseTrainingMonitor):
    """Real-time Rich terminal UI receiving read-only ``TrainingSnapshot`` updates."""

    def __init__(self, orchestrator=None):
        del orchestrator  # Kept optional only for backward-compatible construction
        self._snapshot: TrainingSnapshot = TrainingSnapshot()
        self.tasks: List[str] = []
        self.progress_data = {}  # task_id -> (progress_val, status_str)
        self.live = None
        self.layout = None
        self._epoch_start_time = None
        self._terminal_stdout = sys.stdout

    def on_training_update(self, snapshot: TrainingSnapshot) -> None:
        """Receive a read-only ``TrainingSnapshot`` from ``OptimizationOrchestrator``."""
        self._snapshot = snapshot
        if self.live:
            self._update_layout()

    def on_sim_start(self, tasks: List[str]) -> None:
        self.tasks = tasks
        self.progress_data = {
            idx: (0.0, "Queued...") for idx in range(len(tasks))
        }
        if self._epoch_start_time is None:
            self._epoch_start_time = time.time()

        if not self._terminal_stdout.isatty():
            self.live = None
            return

        from rich.console import Console
        from rich.layout import Layout
        from rich.live import Live

        self.layout = Layout()
        self.layout.split(
            Layout(name="header", size=3),
            Layout(name="main", ratio=1),
        )
        self.layout["main"].split_row(
            Layout(name="left", ratio=2),
            Layout(name="right", ratio=3),
        )
        self.layout["left"].split(
            Layout(name="stats", size=15),
            Layout(name="geometry_preview", ratio=1),
        )
        self.layout["right"].split(
            Layout(name="dynamic", size=9),
            Layout(name="evolution_plot", ratio=1),
        )

        self.console = Console(file=self._terminal_stdout)
        self.live = Live(
            self.layout,
            console=self.console,
            auto_refresh=True,
            refresh_per_second=10,
        )
        self.live.start()
        self._update_layout()

    def on_sim_progress(self, task_id: int, progress: float, status: str) -> None:
        self.progress_data[task_id] = (progress, status)
        self._update_layout()

    def on_sim_finish(self) -> None:
        self._epoch_start_time = None
        if self.live:
            self._update_layout()
            self.live.stop()
            self.live = None

    # Backward-compatible method aliases
    initialize_display = on_sim_start
    update_progress = on_sim_progress
    finalize_display = on_sim_finish

    def _read_pgm_mask(self, pgm_path: Path) -> np.ndarray:
        if not pgm_path.exists():
            return np.zeros((0, 0), dtype=np.uint8)
        try:
            with open(pgm_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
            data = []
            for line in lines:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                data.extend(line.split())
            width = int(data[1])
            height = int(data[2])
            pixels = [int(x) for x in data[4:]]
            return np.array(pixels, dtype=np.uint8).reshape((height, width))
        except Exception:
            return np.zeros((0, 0), dtype=np.uint8)

    def _render_ascii_mask(
        self, mask: np.ndarray, width: int = 12, height: int = 4
    ) -> str:
        ny, nx = mask.shape
        if ny <= 2 or nx == 0:
            lines = [
                "[dim white]" + "░" * width + "[/dim white]" for _ in range(height)
            ]
            return "\n".join(lines)

        inner_mask = mask[1 : ny - 1, :]
        iny, inx = inner_mask.shape

        lines = []
        for r in reversed(range(height)):
            y_start = int(r * iny / height)
            y_end = max(y_start + 1, int((r + 1) * iny / height))
            row_str = ""
            for c in range(width):
                x_start = int(c * inx / width)
                x_end = max(x_start + 1, int((c + 1) * inx / width))

                block = inner_mask[y_start:y_end, x_start:x_end]
                if (block == 3).any():
                    row_str += "[bold yellow]█[/bold yellow]"
                else:
                    row_str += "[dim white]░[/dim white]"
            lines.append(row_str)
        return "\n".join(lines)

    def _render_ascii_plot(self, width: int = 40, height: int = 8) -> str:
        snap = self._snapshot
        generations = snap.history_generations
        mean_cds = snap.history_mean_cd
        best_cds = snap.history_best_cd

        if not generations:
            lines = [" " * width for _ in range(height)]
            lines[max(0, height // 2)] = "Waiting for first epoch to plot...".center(
                width
            )
            lines.append("       └──" + "─" * width)
            lines.append(" " * (width + 9))
            lines.append(
                "         Legend: [bold green]●[/bold green] Best Cd  "
                "[bold blue]x[/bold blue] Mean Cd"
            )
            return "\n".join(lines)

        all_valid = [val for val in (mean_cds + best_cds) if val < 5.0]
        if not all_valid:
            all_valid = [val for val in (mean_cds + best_cds) if val < 99.0]

        if not all_valid:
            ymin, ymax = 0.0, 1.0
        else:
            ymin = min(all_valid)
            ymax = max(all_valid)
            if ymin == ymax:
                ymin -= 0.1
                ymax += 0.1

        yrange = ymax - ymin
        ymin = max(0.0, ymin - 0.05 * yrange)
        ymax += 0.05 * yrange

        grid = [[(" ", "") for _ in range(width)] for _ in range(height)]

        def draw_line(x0, y0, x1, y1, char, style):
            dx = abs(x1 - x0)
            dy = abs(y1 - y0)
            sx = 1 if x0 < x1 else -1
            sy = 1 if y0 < y1 else -1
            err = dx - dy
            while True:
                if 0 <= x0 < width and 0 <= y0 < height:
                    grid[y0][x0] = (char, style)
                if x0 == x1 and y0 == y1:
                    break
                e2 = 2 * err
                if e2 > -dy:
                    err -= dy
                    x0 += sx
                if e2 < dx:
                    err += dx
                    y0 += sy

        def get_coords(idx, val):
            if len(generations) > 1:
                x = int(idx * (width - 1) / (len(generations) - 1))
            else:
                x = width // 2
            if ymax > ymin:
                y = int((val - ymin) / (ymax - ymin) * (height - 1))
                y = max(0, min(height - 1, y))
            else:
                y = height // 2
            return x, y

        coords_mean = [
            get_coords(idx, val) if val < 99.0 else None
            for idx, val in enumerate(mean_cds)
        ]
        for i in range(len(coords_mean) - 1):
            p1, p2 = coords_mean[i], coords_mean[i + 1]
            if p1 is not None and p2 is not None:
                draw_line(p1[0], p1[1], p2[0], p2[1], "·", "blue")
        for pt in coords_mean:
            if pt is not None:
                grid[pt[1]][pt[0]] = ("x", "bold blue")

        coords_best = [
            get_coords(idx, val) if val < 99.0 else None
            for idx, val in enumerate(best_cds)
        ]
        for i in range(len(coords_best) - 1):
            p1, p2 = coords_best[i], coords_best[i + 1]
            if p1 is not None and p2 is not None:
                draw_line(p1[0], p1[1], p2[0], p2[1], "─", "green")
        for pt in coords_best:
            if pt is not None:
                grid[pt[1]][pt[0]] = ("●", "bold green")

        lines = []
        for r in reversed(range(height)):
            y_val = ymin + r * (ymax - ymin) / (height - 1) if height > 1 else ymin
            row_str = f"[dim]{y_val:6.4f} │[/dim] "
            for c in range(width):
                char, style = grid[r][c]
                if style:
                    row_str += f"[{style}]{char}[/{style}]"
                else:
                    row_str += char
            lines.append(row_str)

        lines.append("[dim]" + " " * 7 + "└──" + "─" * width + "[/dim]")

        first_gen = generations[0]
        last_gen = generations[-1]
        label_start = f"Gen {first_gen}"
        label_end = f"Gen {last_gen}"
        padding_len = width - len(label_start) - len(label_end) + 2
        if padding_len > 0:
            x_labels = (
                "[dim]" + " " * 9 + label_start + " " * padding_len + label_end + "[/dim]"
            )
        else:
            x_labels = (
                "[dim]" + " " * 9 + f"Gen {first_gen} ... {last_gen}" + "[/dim]"
            )
        lines.append(x_labels)
        lines.append(
            "         Legend: [bold green]●[/bold green] Best Cd  "
            "[bold blue]x[/bold blue] Mean Cd"
        )
        return "\n".join(lines)

    def _update_layout(self) -> None:
        if not self.live:
            return

        from rich.panel import Panel
        from rich.table import Table

        snap = self._snapshot
        cuda_info = "CUDA (Active)" if torch.cuda.is_available() else "CPU"
        self.layout["header"].update(
            Panel(
                f"[bold cyan]GNN AERODYNAMIC DESIGN OPTIMIZER[/bold cyan] | "
                f"Hardware: [green]{cuda_info}[/green] | "
                f"Spline Nodes: [yellow]{snap.num_nodes}[/yellow]",
                style="bold white",
            )
        )

        total_epochs = snap.max_generations if snap.max_generations > 0 else "N/A"
        epoch_str = f"{snap.epoch}/{total_epochs}"

        total_candidates = snap.batch_size if snap.batch_size > 0 else "N/A"
        candidate_str = (
            f"{snap.candidate_idx + 1}/{total_candidates}"
            if snap.batch_size > 0
            else "N/A"
        )
        study_dir_name = snap.study_dir.name if snap.study_dir is not None else "N/A"
        sigma_val = f"{snap.sigma:.6f}" if snap.sigma > 0 else "N/A"

        elapsed_epoch = "--"
        if self._epoch_start_time is not None:
            elapsed_epoch = f"{time.time() - self._epoch_start_time:.1f}s"

        cand_times = snap.candidate_times
        if cand_times:
            cand_time_str = (
                f"{np.mean(cand_times):.1f}s (var: {np.var(cand_times):.2f}s²)"
            )
        else:
            cand_time_str = "Waiting..."

        epoch_times = snap.epoch_times
        if epoch_times:
            epoch_time_str = (
                f"{np.mean(epoch_times):.1f}s (var: {np.var(epoch_times):.2f}s²)"
            )
        else:
            epoch_time_str = "Waiting..."

        eta_str = "Estimating..."
        if isinstance(total_epochs, int) and isinstance(total_candidates, int):
            curr_epoch = snap.epoch
            curr_cand = snap.candidate_idx
            completed_cands_prev_epochs = max(0, curr_epoch - 1) * total_candidates
            total_cands_overall = total_epochs * total_candidates
            cands_so_far = completed_cands_prev_epochs + curr_cand
            remaining_cands = max(0, total_cands_overall - cands_so_far)

            if cand_times:
                avg_cand = np.mean(cand_times)
                if epoch_times:
                    avg_epoch = np.mean(epoch_times)
                    epoch_overhead = max(0.0, avg_epoch - total_candidates * avg_cand)
                else:
                    epoch_overhead = 0.0

                remaining_epochs = max(0, total_epochs - (curr_epoch - 1))
                total_eta_seconds = (
                    remaining_cands * avg_cand + remaining_epochs * epoch_overhead
                )

                def format_time(seconds: float) -> str:
                    if seconds < 0:
                        return "0s"
                    if seconds < 60:
                        return f"{seconds:.1f}s"
                    minutes = int(seconds // 60)
                    sec = seconds % 60
                    if minutes < 60:
                        return f"{minutes}m {int(sec)}s"
                    hours = int(minutes // 60)
                    minutes = minutes % 60
                    return f"{hours}h {minutes}m {int(sec)}s"

                eta_str = format_time(total_eta_seconds)

        best_cd_overall = f"{snap.best_cd:.6f}" if snap.best_cd < 99.0 else "N/A"
        last_gen_best_cd = (
            f"{snap.history_best_cd[-1]:.6f}" if snap.history_best_cd else "N/A"
        )
        last_gen_mean_cd = (
            f"{snap.history_mean_cd[-1]:.6f}" if snap.history_mean_cd else "N/A"
        )

        stats_table = Table.grid(padding=(0, 1))
        stats_table.add_column(style="bold cyan", justify="right")
        stats_table.add_column(style="white")
        stats_table.add_row("Study Folder:  ", study_dir_name)
        stats_table.add_row("Current Epoch:  ", epoch_str)
        stats_table.add_row("Active Candidate:  ", candidate_str)
        stats_table.add_row("CMA-ES Sigma (LR):  ", sigma_val)
        stats_table.add_row("Epoch Duration:  ", elapsed_epoch)
        stats_table.add_row("Avg Candidate Time:  ", cand_time_str)
        stats_table.add_row("Avg Epoch Time:  ", epoch_time_str)
        stats_table.add_row("Est. Time Remaining:  ", eta_str)
        stats_table.add_row("Best Drag (Cd) Overall:  ", best_cd_overall)
        stats_table.add_row("Last Gen Best Cd:  ", last_gen_best_cd)
        stats_table.add_row("Last Gen Mean Cd:  ", last_gen_mean_cd)

        self.layout["stats"].update(
            Panel(
                stats_table,
                title="[bold yellow]Optimization Stats[/bold yellow]",
                border_style="yellow",
            )
        )

        term_height = 24
        if hasattr(self, "console") and self.console:
            term_height = self.console.height

        panel_width = 32
        if hasattr(self, "console") and self.console:
            panel_width = self.console.width * 2 // 5

        dataset_size = snap.num_cases if snap.num_cases > 0 else 4
        self.layout["dynamic"].size = min(10, dataset_size + 3)

        xlength = 10.0
        ylength = 2.0
        if snap.domain_bounds is not None:
            xlength = float(snap.domain_bounds.xlength)
            ylength = float(snap.domain_bounds.ylength)
        ar_physical = xlength / ylength

        char_ar = 0.5
        max_case_w = max(12, panel_width - 4)

        best_w = max_case_w
        best_h = 4
        min_ar_diff = float("inf")

        for h in [3, 4, 5]:
            ideal_w = int(h * ar_physical / char_ar)
            if ideal_w <= max_case_w:
                ar_diff = abs((ideal_w / h) * char_ar - ar_physical)
                if ar_diff <= min_ar_diff:
                    min_ar_diff = ar_diff
                    best_w = ideal_w
                    best_h = h
            else:
                ar_diff = abs((max_case_w / h) * char_ar - ar_physical)
                if ar_diff <= min_ar_diff:
                    min_ar_diff = ar_diff
                    best_w = max_case_w
                    best_h = h

        case_w = best_w
        case_height = best_h

        avail_height = term_height - 20
        row_height = case_height + 2
        cases_per_page = max(1, avail_height // row_height)
        num_pages = (dataset_size + cases_per_page - 1) // cases_per_page

        current_page = 0
        if num_pages > 1:
            current_page = int(time.time() / 4) % num_pages

        start_idx = current_page * cases_per_page
        end_idx = min(dataset_size, start_idx + cases_per_page)

        geom_table = Table(box=None, padding=(0, 0), show_header=False)
        geom_table.add_column(justify="center")

        for i in range(start_idx, end_idx):
            if snap.workspace_base is not None:
                pgm_path = snap.workspace_base / f"run_{i}" / "geometry.pgm"
                mask = self._read_pgm_mask(pgm_path)
            else:
                mask = np.zeros((22, 102))
            renderable = self._render_ascii_mask(
                mask, width=case_w, height=case_height
            )
            geom_table.add_row(f"[bold cyan]Case {i + 1}[/bold cyan]")
            geom_table.add_row(renderable)
            geom_table.add_row("")

        title_str = "[bold cyan]Geometry Previews (Best / Active)[/bold cyan]"
        if num_pages > 1:
            title_str = (
                f"[bold cyan]Geometry Previews (Page {current_page + 1}/{num_pages}) "
                f"(Best / Active)[/bold cyan]"
            )

        self.layout["geometry_preview"].update(
            Panel(geom_table, title=title_str, border_style="cyan")
        )

        dynamic_table = Table(box=None, header_style="bold magenta")
        dynamic_table.add_column("Case ID", style="bold white")
        dynamic_table.add_column("Status", justify="center")
        dynamic_table.add_column("Progress Bar", ratio=2)
        dynamic_table.add_column("Percentage", justify="right")

        for task_idx, task_name in enumerate(self.tasks):
            progress_val, status_str = self.progress_data.get(
                task_idx, (0.0, "Queued...")
            )

            if status_str == "success":
                status_formatted = "[green]● SUCCESS[/green]"
            elif status_str == "failed":
                status_formatted = "[red]● FAILED[/red]"
            elif "Simulating" in status_str:
                status_formatted = "[yellow]○ RUNNING[/yellow]"
            else:
                status_formatted = f"[blue]◌ {status_str}[/blue]"

            pct = int(progress_val * 100)
            bar_cols = 15
            filled_cols = int(progress_val * bar_cols)
            bar_str = "█" * filled_cols + "░" * (bar_cols - filled_cols)
            progress_bar = f"[cyan]{bar_str}[/cyan]"

            dynamic_table.add_row(
                task_name, status_formatted, progress_bar, f"{pct}%"
            )

        self.layout["dynamic"].update(
            Panel(
                dynamic_table,
                title="[bold magenta]Live Simulation Monitor[/bold magenta]",
                border_style="magenta",
            )
        )

        term_width = 80
        term_height = 24
        if hasattr(self, "console") and self.console:
            term_width = self.console.width
            term_height = self.console.height

        plot_width = max(30, (term_width * 3 // 5) - 15)
        plot_height = max(5, min(12, term_height - 3 - 9 - 6))
        plot_content = self._render_ascii_plot(width=plot_width, height=plot_height)

        self.layout["evolution_plot"].update(
            Panel(
                plot_content,
                title="[bold green]Drag Coefficient Evolution (Mean & Best)[/bold green]",
                border_style="green",
            )
        )


RichTUIPrinter = RichTUIMonitor
