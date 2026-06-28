"""Script to run a sample forward inference pass through the predictor."""

import os
import shutil
from typing import Tuple

import numpy as np
import torch

from src.aerodynamic_optimizer.control_parameters_predictor import (
    ControlParametersPredictor,
)


def execute_inference() -> None:
    """Instantiates the model, prepares inputs, and executes a forward pass."""
    # 1. Define dummy physical geometry coordinates [4, 2]
    payload_coords: np.ndarray = np.array(
        [[0.4, 0.6], [0.6, 0.6], [0.6, 0.4], [0.4, 0.4]]
    )

    constraint_coords: np.ndarray = np.array(
        [[0.2, 0.8], [0.8, 0.8], [0.8, 0.2], [0.2, 0.2]]
    )

    # Tunnel height span is 1.5, length is 3.0
    boundary_coords: np.ndarray = np.array(
        [[0.0, 1.5], [3.0, 1.5], [3.0, 0.0], [0.0, 0.0]]
    )

    # 2. Define the target study directory and ensure it exists
    study_dir = "data/DeepLearning/weight_study_1"
    os.makedirs(study_dir, exist_ok=True)

    # 3. Initialize model in learning mode to set up directory structure and weights
    temp_predictor = ControlParametersPredictor(
        weights_path=study_dir,
        mode="learning",
    )
    temp_predictor.save_weights()
    print(f"Study directory successfully established at: {temp_predictor.study_dir}")

    # Copy Fluidchen .dat file directly to simulation/ directory
    dat_source = "data/Fluidchen/Example/ChannelWithObstacle_C1/input/ChannelWithObstacle.dat"
    dat_destination = os.path.join(temp_predictor.simulation_dir, "ChannelWithObstacle.dat")
    shutil.copy(dat_source, dat_destination)
    print(f"Copied Fluidchen configuration file to: {dat_destination}")

    # Set up geometry ID for this sample run
    geometry_id = 1

    # 1.5. Plot and save geometry distribution inside the resolved study's plots/geometry directory
    try:
        import matplotlib
        matplotlib.use("Agg")  # Use non-GUI backend to prevent crashes on headless servers
        import matplotlib.pyplot as plt

        # Calculate height for relative scaling in plot coordinates and labels
        y_max = np.max(boundary_coords[:, 1])
        y_min = np.min(boundary_coords[:, 1])
        height = y_max - y_min

        plt.figure(figsize=(8, 5))
        for name, coords, color, style, start_idx in [
            ("Boundary (Tunnel)", boundary_coords, "black", "-", 8),
            ("Constraint Box", constraint_coords, "red", "--", 4),
            ("Payload", payload_coords, "blue", "-", 0),
        ]:
            # Scale coordinates relative to boundary height for plotting
            rel_coords = coords / height
            closed_coords = np.vstack([rel_coords, rel_coords[0]])
            plt.plot(closed_coords[:, 0], closed_coords[:, 1], style, color=color, label=name, linewidth=2)
            plt.scatter(rel_coords[:, 0], rel_coords[:, 1], color=color, s=50, zorder=5)
            # Add relative coordinates and Node ID as labels for each node
            for i, pt in enumerate(rel_coords):
                node_id = start_idx + i
                plt.annotate(
                    f"ID: {node_id}\n({pt[0]:.2f}, {pt[1]:.2f})",
                    (pt[0], pt[1]),
                    textcoords="offset points",
                    xytext=(0, 8),
                    ha="center",
                    fontsize=8,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8, ec=color, lw=0.5),
                )
        plt.title("Physical Geometry Distribution (Relative Coordinates)")
        plt.xlabel("Relative X Coordinate (X / H)")
        plt.ylabel("Relative Y Coordinate (Y / H)")
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.legend()
        plt.axis("equal")
        plt.tight_layout()
        os.makedirs(temp_predictor.plots_geometry_dir, exist_ok=True)
        plot_path = os.path.join(temp_predictor.plots_geometry_dir, f"geometry_{geometry_id}.png")
        plt.savefig(plot_path)
        plt.close()
        print(f"Saved geometry distribution plot to: {plot_path}")
    except Exception as e:
        print(f"Visualization skipped: {e}")

    # 4. Instantiate model in execution mode using the resolved weights path
    predictor = ControlParametersPredictor(
        weights_path=temp_predictor.study_dir,
        mode="execution",
    )

    # 5. Convert inputs to scaled GNN node feature tensors
    # NOTE: prepare_graph_input dynamically normalizes coordinates relative to boundary height.
    # Consequently, passing raw coordinates (height = 1.5) or pre-scaled relative coordinates
    # (height = 1.0) is mathematically identical and yields the exact same graph representation.
    # 5. Run forward propagation and save predicted outputs internally
    predicted_radii = predictor.predicted_values(
        geometry_id=geometry_id,
        payload_coords=payload_coords,
        constraint_coords=constraint_coords,
        boundary_coords=boundary_coords,
    )

    print("--- Inference Completed Successfully ---")
    print(f"Output predicted radial parameters: {predicted_radii}")


if __name__ == "__main__":
    execute_inference()
