"""Training visualization plots for generated geometries and CMA-ES KPIs."""

from pathlib import Path
from typing import List, Optional, Union

import numpy as np


def plot_geometry_case(
    study_dir: Path,
    case_idx: int,
    engine,
    final_mask: np.ndarray,
    predicted_radii: Optional[np.ndarray] = None,
    epoch: int = 1,
    candidate: Union[int, str] = 1,
) -> Path:
    """Save a diagnostic geometry plot for a training case and candidate."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.colors as mcolors
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    plots_dir = Path(study_dir) / "plots" / "geometry" / f"case_{case_idx + 1}"
    plots_dir.mkdir(parents=True, exist_ok=True)

    ny, nx = final_mask.shape
    plt.figure(figsize=(12, 4))

    cmap = mcolors.ListedColormap(["white", "lightblue", "lightgreen", "dimgray"])
    bounds = [-0.5, 0.5, 1.5, 2.5, 3.5]
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    plt.imshow(final_mask, cmap=cmap, norm=norm, origin="upper")

    plt.grid(which="major", color="black", linestyle="-", linewidth=0.1, alpha=0.3)
    plt.xticks(np.arange(-0.5, nx, 10), labels=[])
    plt.yticks(np.arange(-0.5, ny, 5), labels=[])

    margin_x = nx * 0.03
    margin_y = ny * 0.15
    plt.xlim(-0.5 - margin_x, nx - 0.5 + margin_x)
    plt.ylim(ny - 0.5 + margin_y, -0.5 - margin_y)

    plt.scatter(
        engine.centroid_x,
        engine.centroid_y,
        color="red",
        marker="X",
        s=100,
        label="Payload Centroid",
        zorder=5,
    )

    y_idx, x_idx = np.where(engine.payload_mask == 1)
    if len(y_idx) > 0:
        min_x, max_x = np.min(x_idx), np.max(x_idx)
        min_y, max_y = np.min(y_idx), np.max(y_idx)
        rect = patches.Rectangle(
            (min_x - 0.5, min_y - 0.5),
            max_x - min_x + 1,
            max_y - min_y + 1,
            linewidth=2,
            edgecolor="red",
            facecolor="none",
            hatch="////",
            label="Payload Zone",
            zorder=5,
        )
        plt.gca().add_patch(rect)

    cy_idx, cx_idx = np.where(engine.domain_mask == 1)
    if len(cy_idx) > 0:
        c_min_x, c_max_x = np.min(cx_idx), np.max(cx_idx)
        c_min_y, c_max_y = np.min(cy_idx), np.max(cy_idx)
        constraint_rect = patches.Rectangle(
            (c_min_x - 0.5, c_min_y - 0.5),
            c_max_x - c_min_x + 1,
            c_max_y - c_min_y + 1,
            linewidth=2.5,
            edgecolor="green",
            facecolor="none",
            linestyle="--",
            label="Constraint Volume",
            zorder=5,
        )
        plt.gca().add_patch(constraint_rect)

    ctrl_x = getattr(engine, "ctrl_x", getattr(engine, "last_x_coords", None))
    ctrl_y = getattr(engine, "ctrl_y", getattr(engine, "last_y_coords", None))
    spline_x = getattr(engine, "spline_x", getattr(engine, "last_x_spline", None))
    spline_y = getattr(engine, "spline_y", getattr(engine, "last_y_spline", None))

    if predicted_radii is not None:
        radii_arr = np.asarray(predicted_radii, dtype=float)
        raw_x = engine.centroid_x + radii_arr * np.cos(engine.angles)
        raw_y = engine.centroid_y + radii_arr * np.sin(engine.angles)
        exceeded = radii_arr > engine.r_max

        for i in range(len(radii_arr)):
            if exceeded[i] and ctrl_x is not None and ctrl_y is not None:
                plt.plot(
                    [raw_x[i], ctrl_x[i]],
                    [raw_y[i], ctrl_y[i]],
                    color="darkorange",
                    linestyle=":",
                    linewidth=1.2,
                    zorder=4,
                )
        if np.any(exceeded):
            plt.scatter(
                raw_x[exceeded],
                raw_y[exceeded],
                marker="^",
                s=140,
                color="red",
                edgecolor="black",
                linewidth=0.8,
                label="Predicted (Exceeded Constraint)",
                zorder=6,
            )
        if np.any(~exceeded):
            plt.scatter(
                raw_x[~exceeded],
                raw_y[~exceeded],
                marker="^",
                s=90,
                color="limegreen",
                edgecolor="black",
                linewidth=0.8,
                label="Predicted (Within Constraint)",
                zorder=6,
            )

    if ctrl_x is not None and ctrl_y is not None:
        plt.scatter(
            ctrl_x,
            ctrl_y,
            color="blue",
            s=20,
            label="Control Points",
            zorder=4,
        )
    if spline_x is not None and spline_y is not None:
        plt.plot(
            spline_x,
            spline_y,
            color="magenta",
            linewidth=2,
            label="B-Spline",
            zorder=3,
        )

    plt.title(f"Case {case_idx + 1} Geometry (Epoch {epoch}, Candidate {candidate})")
    plt.legend(loc="upper right", bbox_to_anchor=(1.25, 1))

    plot_path = plots_dir / f"epochs{epoch}_candidate{candidate}.png"
    plt.savefig(plot_path, bbox_inches="tight", dpi=150)
    plt.close()
    return plot_path


def plot_results_evolution(
    study_dir: Path,
    history_generations: List[int],
    history_best_cd: List[float],
    history_mean_cd: List[float],
    history_sigma: List[float],
) -> None:
    """Save drag coefficient and CMA-ES sigma evolution plots."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots_dir = Path(study_dir) / "plots" / "results"
    plots_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(
        history_generations,
        history_best_cd,
        label="Best Cd",
        color="green",
        marker="o",
    )
    plt.plot(
        history_generations,
        history_mean_cd,
        label="Mean Cd",
        color="blue",
        linestyle="--",
        marker="x",
    )
    plt.xlabel("Generation")
    plt.ylabel("Drag Coefficient (Cd)")
    plt.title("GNN Training: Drag Coefficient Evolution")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "drag_evolution.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(
        history_generations,
        history_sigma,
        label="Sigma (Learning Rate)",
        color="purple",
        marker="s",
    )
    plt.xlabel("Generation")
    plt.ylabel("Sigma")
    plt.title("CMA-ES Optimization Step Size (Sigma)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "cmaes_sigma.png", dpi=150)
    plt.close()
