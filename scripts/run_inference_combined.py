#!/usr/bin/env python
import argparse
import re
import os
import sys
import shutil
import json
from typing import List, Dict, Any, Tuple, Optional, TextIO, Union
import numpy as np
import yaml
import torch
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.widgets import RectangleSelector, Button, RadioButtons
from matplotlib.patches import Rectangle, Polygon

# Add project root to Python path
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from src.aerodynamic_optimizer.control_parameters_predictor.CorrectionFactorToRadiusRangePredictor import CorrectionFactorToRadiusRangePredictor
from src.aerodynamic_optimizer.geometry_engine.GeometryEngine import GeometryEngine
from src.aerodynamic_optimizer.simulation_engine.SimulationEngine import (
    FluidchenSolver,
    LocalWorkspaceManager,
    SimulationEngine,
    MinimalistConsolePrinter,
)
from src.aerodynamic_optimizer.physics_coefficient_engine.PhysicsCoefficientEngine import (
    PhysicsCoefficientEngine,
    CustomASCIIParser,
    DragCoefficientEvaluator,
)
from src.aerodynamic_optimizer.weights_optimizer.cmaes_loop import CMAESOptimizer
from src.aerodynamic_optimizer.orchestrator import OptimizationOrchestrator


class GeometryEditor:
    def __init__(self, boundary_coords: Optional[List[List[float]]] = None) -> None:
        # Data storage initialization
        self.cases: List[Dict[str, Any]] = []
        self.current_id: int = 1
        self.current_payload: Optional[List[List[float]]] = None
        self.current_constraint: Optional[List[List[float]]] = None
        self.run_inference_triggered: bool = False

        if boundary_coords is None:
            self.boundary_coords = [[0.0, 0.0], [10.0, 0.0], [10.0, 2.0], [0.0, 2.0]]
        else:
            self.boundary_coords = boundary_coords

        # Matplotlib figure setup
        self.fig: plt.Figure
        self.ax: plt.Axes
        self.fig, self.ax = plt.subplots(figsize=(10, 5))
        plt.subplots_adjust(bottom=0.3)
        
        xs = [pt[0] for pt in self.boundary_coords]
        ys = [pt[1] for pt in self.boundary_coords]
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        
        self.ax.set_xlim(xmin - 0.2, xmax + 0.2)
        self.ax.set_ylim(ymin - 0.2, ymax + 0.2)
        self.ax.set_aspect('equal', adjustable='box')
        self.ax.set_title(f"Case {self.current_id}: Draw Payload and Constraint")
        self.ax.grid(True)

        # Draw static boundary box
        bound_poly: Polygon = Polygon(self.boundary_coords, closed=True, fill=False, edgecolor='black', linewidth=2)
        self.ax.add_patch(bound_poly)

        # GUI Elements configuration
        ax_radio: plt.Axes = plt.axes([0.05, 0.05, 0.25, 0.15])
        self.radio: RadioButtons = RadioButtons(ax_radio, ('Payload (Blue)', 'Constraint (Red)'))
        self.radio.on_clicked(self.toggle_selector)

        ax_next: plt.Axes = plt.axes([0.4, 0.05, 0.2, 0.1])
        self.btn_next: Button = Button(ax_next, 'Save Case & Next')
        self.btn_next.on_clicked(self.save_case)

        ax_export: plt.Axes = plt.axes([0.65, 0.05, 0.2, 0.1])
        self.btn_export: Button = Button(ax_export, 'Run Inference')
        self.btn_export.on_clicked(self.trigger_inference)

        # 1. Independent Payload Selector
        props_payload: Dict[str, Any] = dict(facecolor='blue', edgecolor='blue', alpha=0.3, fill=True)
        self.rs_payload: RectangleSelector = RectangleSelector(
            self.ax, self.on_select_payload,
            useblit=True, button=[1], minspanx=0.1, minspany=0.1,
            spancoords='data', interactive=True, props=props_payload
        )

        # 2. Independent Constraint Selector
        props_constraint: Dict[str, Any] = dict(facecolor='red', edgecolor='red', alpha=0.3, fill=True)
        self.rs_constraint: RectangleSelector = RectangleSelector(
            self.ax, self.on_select_constraint,
            useblit=True, button=[1], minspanx=0.1, minspany=0.1,
            spancoords='data', interactive=True, props=props_constraint
        )

        # Initialize state: Only Payload active at launch
        self.rs_constraint.set_active(False)
        plt.show()

    def toggle_selector(self, label: str) -> None:
        """Toggles the active state of the selectors based on the radio button."""
        if "Payload" in label:
            self.rs_payload.set_active(True)
            self.rs_constraint.set_active(False)
        else:
            self.rs_payload.set_active(False)
            self.rs_constraint.set_active(True)
        self.fig.canvas.draw_idle()

    def _extract_coords(self, eclick: Any, erelease: Any) -> List[List[float]]:
        """Helper method to parse corners strictly counter-clockwise starting bottom-left."""
        x1: float = float(eclick.xdata)
        y1: float = float(eclick.ydata)
        x2: float = float(erelease.xdata)
        y2: float = float(erelease.ydata)

        xmin: float = min(x1, x2)
        xmax: float = max(x1, x2)
        ymin: float = min(y1, y2)
        ymax: float = max(y1, y2)

        return [
            [round(xmin, 2), round(ymin, 2)],
            [round(xmax, 2), round(ymin, 2)],
            [round(xmax, 2), round(ymax, 2)],
            [round(xmin, 2), round(ymax, 2)]
        ]

    def on_select_payload(self, eclick: Any, erelease: Any) -> None:
        self.current_payload = self._extract_coords(eclick, erelease)

    def on_select_constraint(self, eclick: Any, erelease: Any) -> None:
        self.current_constraint = self._extract_coords(eclick, erelease)

    def save_case(self, event: Any) -> None:
        """Stores the geometries and cleanly resets the canvas for the next case."""
        if self.current_payload is None or self.current_constraint is None:
            print("[ERROR] You must draw both a Payload and a Constraint before saving.")
            return

        case_data: Dict[str, Any] = {
            "id": self.current_id,
            "input": {
                "payload_coords": self.current_payload,
                "constraint_coords": self.current_constraint,
                "boundary_coords": self.boundary_coords
            }
        }
        self.cases.append(case_data)
        print(f"[INFO] Case {self.current_id} saved successfully.")

        # Prepare for next iteration
        self.current_id += 1
        self.current_payload = None
        self.current_constraint = None
        
        # Clear the internal polygons of both selectors
        self.rs_payload.clear()
        self.rs_constraint.clear()
        
        # Reset UI to default state (Payload selected)
        self.radio.set_active(0) 
        self.rs_payload.set_active(True)
        self.rs_constraint.set_active(False)

        self.ax.set_title(f"Case {self.current_id}: Draw Payload and Constraint")
        self.fig.canvas.draw_idle()

    def trigger_inference(self, event: Any) -> None:
        """Saves current case if valid, dumps to custom_geometries.json and closes to run pipeline."""
        if self.current_payload is not None and self.current_constraint is not None:
            case_data: Dict[str, Any] = {
                "id": self.current_id,
                "input": {
                    "payload_coords": self.current_payload,
                    "constraint_coords": self.current_constraint,
                    "boundary_coords": self.boundary_coords
                }
            }
            self.cases.append(case_data)
            print(f"[INFO] Final Case {self.current_id} saved automatically.")

        if not self.cases:
            print("[ERROR] No cases to run inference on.")
            return

        out_file: str = "custom_geometries.json"
        try:
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(self.cases, f, indent=4)
            print(f"[SUCCESS] Exported {len(self.cases)} cases to {out_file}")
        except Exception as e:
            print(f"[WARNING] Failed to write custom geometries JSON: {e}")

        self.run_inference_triggered = True
        plt.close(self.fig)


class GeometryVisualizer:
    def __init__(self, json_path: str) -> None:
        # Load JSON data
        self.json_path: str = json_path
        self.cases: List[Dict[str, Any]] = []
        try:
            f: TextIO
            with open(self.json_path, "r", encoding="utf-8") as f:
                self.cases = json.load(f)
        except Exception as e:
            print(f"[ERROR] Failed to load JSON: {e}")
            sys.exit(1)

        if not self.cases:
            print("[ERROR] JSON file is empty or contains no cases.")
            sys.exit(1)

        self.current_index: int = 0
        self.total_cases: int = len(self.cases)

        # Matplotlib figure setup
        self.fig: plt.Figure
        self.ax: plt.Axes
        self.fig, self.ax = plt.subplots(figsize=(10, 5))
        plt.subplots_adjust(bottom=0.2)
        
        # Navigation Buttons
        ax_prev: plt.Axes = plt.axes([0.3, 0.05, 0.15, 0.075])
        self.btn_prev: Button = Button(ax_prev, 'Previous Case')
        self.btn_prev.on_clicked(self.prev_case)

        ax_next: plt.Axes = plt.axes([0.55, 0.05, 0.15, 0.075])
        self.btn_next: Button = Button(ax_next, 'Next Case')
        self.btn_next.on_clicked(self.next_case)

        # Initial Render
        self.draw_case(self.current_index)
        plt.show()

    def draw_case(self, index: int) -> None:
        """Renders the geometry polygons for a specific case index."""
        self.ax.clear()
        self.ax.grid(True)

        case_data: Dict[str, Any] = self.cases[index]
        case_id: int = case_data.get("id", index + 1)
        inputs: Dict[str, Any] = case_data.get("input", {})
        
        boundary_coords: List[List[float]] = inputs.get("boundary_coords", [])
        payload_coords: List[List[float]] = inputs.get("payload_coords", [])
        constraint_coords: List[List[float]] = inputs.get("constraint_coords", [])

        self.ax.set_title(f"Visualizing Case ID: {case_id} ({index + 1}/{self.total_cases})")

        # Set axes limits based on boundary coordinates
        if boundary_coords:
            xs = [pt[0] for pt in boundary_coords]
            ys = [pt[1] for pt in boundary_coords]
            self.ax.set_xlim(min(xs) - 0.2, max(xs) + 0.2)
            self.ax.set_ylim(min(ys) - 0.2, max(ys) + 0.2)
        else:
            self.ax.set_xlim(0.0, 10.0)
            self.ax.set_ylim(0.0, 2.0)
        self.ax.set_aspect('equal', adjustable='box')

        # Draw Boundary
        if boundary_coords:
            bound_poly: Polygon = Polygon(boundary_coords, closed=True, fill=False, edgecolor='black', linewidth=2)
            self.ax.add_patch(bound_poly)

        # Draw Constraint (Red)
        if constraint_coords:
            constraint_poly: Polygon = Polygon(constraint_coords, closed=True, fill=True, facecolor='red', alpha=0.3)
            self.ax.add_patch(constraint_poly)

        # Draw Payload (Blue)
        if payload_coords:
            payload_poly: Polygon = Polygon(payload_coords, closed=True, fill=True, facecolor='blue', alpha=0.6)
            self.ax.add_patch(payload_poly)

        self.fig.canvas.draw_idle()

    def next_case(self, event: Any) -> None:
        """Advances to the next case in the list."""
        if self.current_index < self.total_cases - 1:
            self.current_index += 1
            self.draw_case(self.current_index)
        else:
            print("[INFO] You are already at the last case.")

    def prev_case(self, event: Any) -> None:
        """Returns to the previous case in the list."""
        if self.current_index > 0:
            self.current_index -= 1
            self.draw_case(self.current_index)
        else:
            print("[INFO] You are already at the first case.")


def print_ascii_geometry(mask: np.ndarray, max_rows: int = 25, max_cols: int = 80) -> str:
    """Downsamples the 2D grid mask to print a visual ASCII representation in the terminal."""
    ny, nx = mask.shape
    step_y = max(1, ny // max_rows)
    step_x = max(1, nx // max_cols)

    lines = []
    for r in range(0, ny, step_y):
        line = []
        for c in range(0, nx, step_x):
            block = mask[r : r + step_y, c : c + step_x]
            val = np.max(block) if block.size > 0 else 0
            if val == 3:
                line.append("█")
            elif val == 1:
                line.append("<")
            elif val == 2:
                line.append(">")
            else:
                line.append(" ")
        lines.append("".join(line))
    return "\n".join(lines)


def generate_velocity_plot(vtk_path: Path, output_png_path: Path) -> bool:
    """Parses a structured grid VTK file and generates a PNG plot of velocity magnitude with geometry overlay."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import matplotlib.colors as mcolors

        with open(vtk_path, 'r') as f:
            tokens = f.read().split()

        if not tokens:
            return False

        dimensions = None
        cell_data = {}

        idx = 0
        num_tokens = len(tokens)
        while idx < num_tokens:
            token = tokens[idx]
            if token == "DIMENSIONS":
                dimensions = (int(tokens[idx + 1]), int(tokens[idx + 2]), int(tokens[idx + 3]))
                idx += 4
            elif token == "CELL_DATA":
                num_cells = int(tokens[idx + 1])
                idx += 2
                if idx < num_tokens and tokens[idx] == "FIELD":
                    num_fields = int(tokens[idx + 2])
                    idx += 3
                    for _ in range(num_fields):
                        if idx >= num_tokens:
                            break
                        f_name = tokens[idx]
                        f_comp = int(tokens[idx + 1])
                        f_elem = int(tokens[idx + 2])
                        idx += 4

                        expected = f_comp * f_elem
                        vals = []
                        for _ in range(expected):
                            if idx >= num_tokens:
                                break
                            vals.append(float(tokens[idx]))
                            idx += 1
                        cell_data[f_name] = np.array(vals)
            else:
                idx += 1

        if not dimensions or "geometry" not in cell_data or "velocity" not in cell_data:
            return False

        nx, ny = dimensions[0] - 1, dimensions[1] - 1
        geom = cell_data['geometry'].reshape((ny, nx))
        vel = cell_data['velocity'].reshape((ny, nx, 3))

        u = vel[:, :, 0]
        v = vel[:, :, 1]
        vel_mag = np.sqrt(u**2 + v**2)

        plt.figure(figsize=(12, 4))
        im = plt.imshow(vel_mag, cmap='jet', origin='lower', aspect='equal')
        plt.colorbar(im, label='Velocity Magnitude')

        geom_mask = np.where(geom > 0.5, 1.0, np.nan)
        plt.imshow(geom_mask, cmap=mcolors.ListedColormap(['#555555']), origin='lower', aspect='equal')

        plt.title(f"Velocity Field & Geometry ({vtk_path.name})")
        plt.xlabel("X cell index")
        plt.ylabel("Y cell index")
        plt.tight_layout()

        output_png_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_png_path, dpi=150)
        plt.close()
        print(f"[PLOT] Generated velocity plot: {output_png_path}")
        return True
    except Exception as e:
        print(f"[WARNING] Error generating velocity plot: {e}")
        return False


def plot_physical_geometry(
    payload: np.ndarray,
    constraint: np.ndarray,
    boundary: np.ndarray,
    result: dict,
    domain_bounds: dict,
    num_nodes: int,
    output_png_path: Path,
    payload_linewidth: float = 1.5,
    constraint_linewidth: float = 1.5,
    spline_linewidth: float = 2.5,
) -> None:
    """Reconstructs GeometryEngine in pixel space and maps coordinates to physical units for visualization."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches

        run_dir = Path("tmp/run_workspaces/inference/run_0")
        payload_pgm = run_dir / "_inference_payload.pgm"
        constraint_pgm = run_dir / "_inference_constraint.pgm"

        if not payload_pgm.exists() or not constraint_pgm.exists():
            print("[WARNING] Payload or constraint PGM not found, skipping physical plot.")
            return

        engine = GeometryEngine(
            payload_path=str(payload_pgm),
            domain_path=str(constraint_pgm),
            num_nodes=num_nodes,
        )

        dummy_path = run_dir / "dummy_plot.pgm"
        _ = engine.generate_geometry(result["radii"], str(dummy_path))
        if dummy_path.exists():
            dummy_path.unlink()

        xlength = float(domain_bounds["xlength"])
        ylength = float(domain_bounds["ylength"])
        imax = int(domain_bounds["imax"])
        jmax = int(domain_bounds["jmax"])

        scale_x = imax / xlength
        scale_y = jmax / ylength

        spline_x = (engine.last_x_spline - 1.0) / scale_x
        spline_y = (engine.last_y_spline - 1.0) / scale_y

        nodes_x = (engine.last_x_coords[:-1] - 1.0) / scale_x
        nodes_y = (engine.last_y_coords[:-1] - 1.0) / scale_y

        centroid_x = (engine.centroid_x - 1.0) / scale_x
        centroid_y = (engine.centroid_y - 1.0) / scale_y

        fig, ax = plt.subplots(figsize=(10, 6))

        # Tunnel Boundary
        closed_boundary = np.vstack([boundary, boundary[0]])
        ax.plot(closed_boundary[:, 0], closed_boundary[:, 1], color="black", linestyle="-", linewidth=2, label="Tunnel Boundary")

        # Constraint Box
        closed_constraint = np.vstack([constraint, constraint[0]])
        ax.plot(closed_constraint[:, 0], closed_constraint[:, 1], color="green", linestyle="--", linewidth=constraint_linewidth, label="Constraint Box")

        # Payload
        closed_payload = np.vstack([payload, payload[0]])
        ax.plot(closed_payload[:, 0], closed_payload[:, 1], color="red", linestyle="-", linewidth=payload_linewidth, label="Payload")
        payload_poly = patches.Polygon(payload, closed=True, facecolor="red", alpha=0.15, hatch="///", edgecolor="red")
        ax.add_patch(payload_poly)

        # Spline
        ax.plot(spline_x, spline_y, color="magenta", linestyle="-", linewidth=spline_linewidth, label="Predicted Fairing (B-Spline)")

        # Control Points
        ax.scatter(nodes_x, nodes_y, color="blue", s=60, zorder=5, label="Control Points")

        # Centroid
        ax.scatter(centroid_x, centroid_y, color="orange", marker="X", s=100, zorder=5, label="Centroid")

        ax.set_xlabel("X (m)", fontsize=11)
        ax.set_ylabel("Y (m)", fontsize=11)
        ax.set_title(f"Optimized Fairing Geometry (Cd: {result['drag_coefficient']:.5f})", fontsize=12, fontweight="bold")
        ax.legend(loc="upper right")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.set_aspect("equal")

        ax.set_xlim(-0.5, xlength + 0.5)
        ax.set_ylim(-0.5, ylength + 0.5)

        output_png_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_png_path, dpi=200)
        plt.close()
        print(f"[PLOT] Generated physical geometry plot: {output_png_path}")
    except Exception as e:
        print(f"[WARNING] Error generating physical geometry plot: {e}")


def parse_vtk_cell_data(vtk_path: Path) -> Dict[str, np.ndarray]:
    """Parses a structured grid VTK file and returns all cell data fields as numpy arrays."""
    cell_data = {}
    dimensions = None
    try:
        with open(vtk_path, 'r') as f:
            content = f.read()
            
        # Parse DIMENSIONS
        dim_match = re.search(r"DIMENSIONS\s+(\d+)\s+(\d+)\s+(\d+)", content)
        if dim_match:
            dimensions = (int(dim_match.group(1)), int(dim_match.group(2)), int(dim_match.group(3)))
            
        # Parse CELL_DATA section
        cell_data_match = re.search(r"CELL_DATA\s+(\d+)", content)
        if cell_data_match:
            cell_start = cell_data_match.start()
            cell_content = content[cell_start:]
            
            # Truncate cell_content at POINT_DATA if present to avoid reading point fields
            point_data_match = re.search(r"POINT_DATA", cell_content)
            if point_data_match:
                cell_content = cell_content[:point_data_match.start()]
            
            # Find fields (name component count double/float)
            field_headers = list(re.finditer(r"([a-zA-Z_0-9]+)\s+(\d+)\s+(\d+)\s+(double|float)", cell_content))
            
            for i, match in enumerate(field_headers):
                f_name = match.group(1)
                f_comp = int(match.group(2))
                f_count = int(match.group(3))
                
                data_start = match.end()
                if i + 1 < len(field_headers):
                    data_end = field_headers[i + 1].start()
                else:
                    data_end = len(cell_content)
                
                data_str = cell_content[data_start:data_end].strip()
                vals = np.fromstring(data_str, dtype=float, sep=' ')
                cell_data[f_name] = vals

        if not dimensions:
            return {}

        nx, ny = dimensions[0] - 1, dimensions[1] - 1
        reshaped_data = {}
        for f_name, vals in cell_data.items():
            if len(vals) == ny * nx:
                reshaped_data[f_name] = vals.reshape((ny, nx))
            elif len(vals) == ny * nx * 3:
                reshaped_data[f_name] = vals.reshape((ny, nx, 3))
        return reshaped_data
    except Exception as e:
        print(f"[WARNING] Error parsing VTK file {vtk_path}: {e}")
        return {}


def generate_interactive_html(
    payload: np.ndarray,
    constraint: np.ndarray,
    boundary: np.ndarray,
    result: dict,
    domain_bounds: dict,
    num_nodes: int,
    output_html_path: Path,
    payload_linewidth: float = 1.5,
    constraint_linewidth: float = 1.5,
    spline_linewidth: float = 2.5,
) -> None:
    """Generates an interactive HTML/JS viewer that contains physical geometry layer toggles and simulation results viewer."""
    try:
        run_dir = Path("tmp/run_workspaces/inference/run_0")
        payload_pgm = run_dir / "_inference_payload.pgm"
        constraint_pgm = run_dir / "_inference_constraint.pgm"

        if not payload_pgm.exists() or not constraint_pgm.exists():
            print("[WARNING] Payload or constraint PGM not found, skipping interactive HTML.")
            return

        engine = GeometryEngine(
            payload_path=str(payload_pgm),
            domain_path=str(constraint_pgm),
            num_nodes=num_nodes,
        )

        dummy_path = run_dir / "dummy_html_plot.pgm"
        _ = engine.generate_geometry(result["radii"], str(dummy_path))
        if dummy_path.exists():
            dummy_path.unlink()

        xlength = float(domain_bounds["xlength"])
        ylength = float(domain_bounds["ylength"])
        imax = int(domain_bounds["imax"])
        jmax = int(domain_bounds["jmax"])

        scale_x = imax / xlength
        scale_y = jmax / ylength

        payload_pixels = (1.0 + payload * [scale_x, scale_y]).tolist()
        constraint_pixels = (1.0 + constraint * [scale_x, scale_y]).tolist()
        boundary_pixels = (1.0 + boundary * [scale_x, scale_y]).tolist()

        data = {
            "nx": int(engine.nx),
            "ny": int(engine.ny),
            "imax": imax,
            "jmax": jmax,
            "xlength": xlength,
            "ylength": ylength,
            "drag_coefficient": float(result["drag_coefficient"]),
            "radii": [float(r) for r in result["radii"]],
            "centroid": [float(engine.centroid_x), float(engine.centroid_y)],
            "spline_x": [float(x) for x in engine.last_x_spline],
            "spline_y": [float(y) for y in engine.last_y_spline],
            "nodes_x": [float(x) for x in engine.last_x_coords[:-1]],
            "nodes_y": [float(y) for y in engine.last_y_coords[:-1]],
            "payload_pixels": payload_pixels,
            "constraint_pixels": constraint_pixels,
            "boundary_pixels": boundary_pixels,
            "mask": result["mask"].tolist(),
            "output_dir": str(output_html_path.parent.resolve()),
            "payload_linewidth": float(payload_linewidth),
            "constraint_linewidth": float(constraint_linewidth),
            "spline_linewidth": float(spline_linewidth),
        }

        # Extract VTK cell fields (velocity, pressure, temperature)
        vtk_dir = Path(result["vtk_output_dir"])
        vtk_files = []
        if vtk_dir.exists():
            vtk_files = sorted(list(vtk_dir.glob("*.vtk")))
            
        # Fallback: search tmp/ recursively for the most recently modified .vtk file
        if not vtk_files:
            tmp_dir = project_root / "tmp"
            if tmp_dir.exists():
                vtk_files = sorted(
                    list(tmp_dir.glob("**/*.vtk")), 
                    key=lambda p: p.stat().st_mtime
                )
                
        if vtk_files:
            latest_vtk = vtk_files[-1]
            print(f"[INFO] Parsing VTK file for HTML: {latest_vtk.relative_to(project_root)}")
            vtk_data = parse_vtk_cell_data(latest_vtk)
            
            if "velocity" in vtk_data:
                vel = vtk_data["velocity"]
                u = vel[:, :, 0]
                v = vel[:, :, 1]
                vel_mag = np.sqrt(u**2 + v**2)
                data["velocity_mag"] = vel_mag.tolist()
            if "pressure" in vtk_data:
                data["pressure"] = vtk_data["pressure"].tolist()
            if "temperature" in vtk_data:
                data["temperature"] = vtk_data["temperature"].tolist()

        html_template = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Interactive CFD Geometry & Flow Viewer</title>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-color: #f1f5f9;
            --panel-bg: #e2e8f0;
            --border-color: #cbd5e1;
            --text-color: #0f172a;
            --text-muted: #475569;
            --accent-primary: #ec4899;
            --accent-secondary: #16a34a;
            --accent-tertiary: #2563eb;
        }
        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }
        body {
            font-family: 'Outfit', sans-serif;
            background-color: var(--bg-color);
            color: var(--text-color);
            display: flex;
            height: 100vh;
            overflow: hidden;
        }
        .sidebar {
            width: 320px;
            background-color: var(--panel-bg);
            border-right: 1px solid var(--border-color);
            padding: 24px;
            display: flex;
            flex-direction: column;
            gap: 20px;
            overflow-y: auto;
            box-shadow: 4px 0 24px rgba(15, 23, 42, 0.08);
        }
        .logo-title {
            font-size: 20px;
            font-weight: 700;
            letter-spacing: -0.5px;
            background: linear-gradient(135deg, #db2777, #ec4899, #2563eb);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 8px;
        }
        .section-title {
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: 1px;
            color: var(--text-muted);
            margin-bottom: 12px;
            font-weight: 600;
        }
        .stats-card {
            background-color: rgba(255, 255, 255, 0.5);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 16px;
            display: flex;
            flex-direction: column;
            gap: 12px;
        }
        .stat-item {
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .stat-label {
            font-size: 14px;
            color: var(--text-muted);
        }
        .stat-value {
            font-size: 16px;
            font-weight: 600;
        }
        .stat-value.cd {
            color: #d97706;
            font-size: 18px;
        }
        .slider-group {
            display: flex;
            flex-direction: column;
            gap: 6px;
            margin-bottom: 8px;
        }
        .slider-label-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 14px;
            font-weight: 500;
        }
        .slider-val {
            font-size: 12px;
            color: var(--text-muted);
            font-weight: 600;
            background: rgba(255, 255, 255, 0.4);
            padding: 2px 6px;
            border-radius: 4px;
            border: 1px solid var(--border-color);
        }
        .range-input {
            -webkit-appearance: none;
            width: 100%;
            height: 6px;
            border-radius: 3px;
            background: var(--border-color);
            outline: none;
            margin: 4px 0;
        }
        .range-input::-webkit-slider-thumb {
            -webkit-appearance: none;
            appearance: none;
            width: 14px;
            height: 14px;
            border-radius: 50%;
            background: var(--accent-tertiary);
            cursor: pointer;
            transition: transform 0.1s;
        }
        .range-input::-webkit-slider-thumb:hover {
            transform: scale(1.2);
        }
        .controls-group {
            display: flex;
            flex-direction: column;
            gap: 8px;
        }
        .toggle-container {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 6px 0;
            border-bottom: 1px solid rgba(203, 213, 225, 0.6);
        }
        .toggle-label {
            font-size: 14px;
            font-weight: 500;
        }
        .switch {
            position: relative;
            display: inline-block;
            width: 44px;
            height: 24px;
        }
        .switch input {
            opacity: 0;
            width: 0;
            height: 0;
        }
        .slider {
            position: absolute;
            cursor: pointer;
            top: 0;
            left: 0;
            right: 0;
            bottom: 0;
            background-color: #cbd5e1;
            transition: .3s;
            border-radius: 24px;
        }
        .slider:before {
            position: absolute;
            content: "";
            height: 16px;
            width: 16px;
            left: 4px;
            bottom: 4px;
            background-color: white;
            transition: .3s;
            border-radius: 50%;
        }
        input:checked + .slider {
            background-color: var(--accent-tertiary);
        }
        input:checked + .slider:before {
            transform: translateX(20px);
        }
        .btn {
            background-color: #cbd5e1;
            color: var(--text-color);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 10px 16px;
            font-family: inherit;
            font-weight: 600;
            font-size: 14px;
            cursor: pointer;
            transition: 0.2s;
            width: 100%;
            text-align: center;
        }
        .btn:hover {
            background-color: #94a3b8;
            border-color: #94a3b8;
        }
        .btn.btn-primary {
            background-color: var(--accent-tertiary);
            border-color: var(--accent-tertiary);
            color: #ffffff;
        }
        .btn.btn-primary:hover {
            background-color: #1d4ed8;
        }
        
        .viewport {
            flex: 1;
            display: flex;
            flex-direction: column;
            position: relative;
            background-color: var(--bg-color);
        }
        .canvas-container {
            flex: 1;
            width: 100%;
            height: 100%;
            display: flex;
            align-items: center;
            justify-content: center;
            position: relative;
            cursor: grab;
        }
        .canvas-container:active {
            cursor: grabbing;
        }
        canvas {
            background-color: #f8fafc;
            box-shadow: 0 10px 30px rgba(15, 23, 42, 0.05);
            border: 1px solid var(--border-color);
            border-radius: 8px;
        }
        .instructions {
            position: absolute;
            bottom: 16px;
            left: 50%;
            transform: translateX(-50%);
            background-color: rgba(241, 245, 249, 0.85);
            border: 1px solid var(--border-color);
            padding: 8px 16px;
            border-radius: 20px;
            font-size: 12px;
            color: var(--text-muted);
            pointer-events: none;
            backdrop-filter: blur(8px);
        }
        .radii-list {
            font-family: monospace;
            font-size: 12px;
            background: #f8fafc;
            border: 1px solid var(--border-color);
            padding: 8px;
            border-radius: 6px;
            color: #0284c7;
            max-height: 100px;
            overflow-y: auto;
            word-break: break-all;
        }

        /* Simulation field buttons styling */
        .sim-btn-group {
            display: flex;
            flex-direction: column;
            gap: 6px;
        }
        .sim-btn {
            background-color: rgba(255, 255, 255, 0.5);
            color: var(--text-color);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 8px 12px;
            font-family: inherit;
            font-weight: 500;
            font-size: 13px;
            cursor: pointer;
            transition: all 0.2s ease;
            text-align: left;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        .sim-btn:hover {
            background-color: #cbd5e1;
        }
        .sim-btn.active {
            background-color: var(--accent-tertiary);
            color: white;
            border-color: var(--accent-tertiary);
            font-weight: 600;
        }
    </style>
</head>
<body>
    <div class="sidebar">
        <div>
            <div class="logo-title">CFD Flow Viewer</div>
            <div style="font-size: 12px; color: var(--text-muted)">Interactive Shape Optimization & Flow Fields</div>
        </div>

        <hr style="border: 0; border-top: 1px solid var(--border-color)">

        <div>
            <div class="section-title">Inference Folder</div>
            <div style="font-size: 11px; font-family: monospace; word-break: break-all; background-color: rgba(255, 255, 255, 0.4); border: 1px solid var(--border-color); border-radius: 8px; padding: 10px; color: var(--text-muted); line-height: 1.4;" id="inference-folder-path">
                Loading...
            </div>
        </div>

        <hr style="border: 0; border-top: 1px solid var(--border-color)">

        <div>
            <div class="section-title">Performance Metrics</div>
            <div class="stats-card">
                <div class="stat-item">
                    <span class="stat-label">Drag Coeff (Cd)</span>
                    <span class="stat-value cd" id="cd-val">0.000000</span>
                </div>
                <div class="stat-item">
                    <span class="stat-label">Grid Size</span>
                    <span class="stat-value" id="grid-size">102 x 102</span>
                </div>
                <div class="stat-item">
                    <span class="stat-label">Physical Size</span>
                    <span class="stat-value" id="domain-size">10.0m x 10.0m</span>
                </div>
            </div>
        </div>

        <div>
            <div class="section-title">Simulation Results</div>
            <div class="sim-btn-group">
                <button class="sim-btn active" id="btn-field-none" data-field="none">
                    <span>None (Geometry Mask)</span>
                </button>
                <button class="sim-btn" id="btn-field-velocity" data-field="velocity" style="display: none;">
                    <span>Velocity Magnitude</span>
                </button>
                <button class="sim-btn" id="btn-field-pressure" data-field="pressure" style="display: none;">
                    <span>Pressure Field</span>
                </button>
                <button class="sim-btn" id="btn-field-temperature" data-field="temperature" style="display: none;">
                    <span>Temperature Field</span>
                </button>
            </div>
        </div>

        <div>
            <div class="section-title">Predicted Radii</div>
            <div class="radii-list" id="radii-container">[]</div>
        </div>

        <div>
            <div class="section-title">Layers Visualizer</div>
            <div class="controls-group">
                <div class="toggle-container">
                    <span class="toggle-label">Grid Cells (B/W)</span>
                    <label class="switch">
                        <input type="checkbox" id="layer-cells" checked>
                        <span class="slider"></span>
                    </label>
                </div>
                <div class="toggle-container">
                    <span class="toggle-label">Grid Mesh Lines</span>
                    <label class="switch">
                        <input type="checkbox" id="layer-grid">
                        <span class="slider"></span>
                    </label>
                </div>
                <div class="toggle-container">
                    <span class="toggle-label">B-Spline Fairing</span>
                    <label class="switch">
                        <input type="checkbox" id="layer-spline" checked>
                        <span class="slider"></span>
                    </label>
                </div>
                <div class="toggle-container">
                    <span class="toggle-label">Control Nodes</span>
                    <label class="switch">
                        <input type="checkbox" id="layer-nodes" checked>
                        <span class="slider"></span>
                    </label>
                </div>
                <div class="toggle-container">
                    <span class="toggle-label">Solid Payload</span>
                    <label class="switch">
                        <input type="checkbox" id="layer-payload" checked>
                        <span class="slider"></span>
                    </label>
                </div>
                <div class="toggle-container">
                    <span class="toggle-label">Constraint Volume</span>
                    <label class="switch">
                        <input type="checkbox" id="layer-constraint" checked>
                        <span class="slider"></span>
                    </label>
                </div>
            </div>
        </div>

        <div style="margin-top: 16px;">
            <div class="section-title">Line Thickness</div>
            <div class="controls-group">
                <div class="slider-group">
                    <div class="slider-label-row">
                        <span>B-Spline Fairing</span>
                        <span class="slider-val" id="val-spline-thick">2.5</span>
                    </div>
                    <input type="range" class="range-input" id="thick-spline" min="0.5" max="10.0" step="0.5" value="2.5">
                </div>
                <div class="slider-group">
                    <div class="slider-label-row">
                        <span>Solid Payload</span>
                        <span class="slider-val" id="val-payload-thick">1.5</span>
                    </div>
                    <input type="range" class="range-input" id="thick-payload" min="0.5" max="10.0" step="0.5" value="1.5">
                </div>
                <div class="slider-group">
                    <div class="slider-label-row">
                        <span>Constraint Volume</span>
                        <span class="slider-val" id="val-constraint-thick">1.5</span>
                    </div>
                    <input type="range" class="range-input" id="thick-constraint" min="0.5" max="10.0" step="0.5" value="1.5">
                </div>
            </div>
        </div>

        <div style="margin-top: auto; display: flex; flex-direction: column; gap: 8px;">
            <button class="btn btn-primary" id="btn-reset">Reset View</button>
            <button class="btn" id="btn-fit">Fit to Boundary</button>
        </div>
    </div>

    <div class="viewport">
        <div class="canvas-container" id="canvas-container">
            <canvas id="viewer-canvas"></canvas>
            
            <!-- Legend overlay -->
            <div id="legend-card" style="display: none; position: absolute; bottom: 16px; right: 16px; background: rgba(255, 255, 255, 0.85); border: 1px solid var(--border-color); border-radius: 12px; padding: 12px; backdrop-filter: blur(8px); box-shadow: 0 4px 16px rgba(15, 23, 42, 0.08); width: 220px; z-index: 10; pointer-events: none;">
                <div id="legend-title" style="font-size: 13px; font-weight: 600; margin-bottom: 8px; color: var(--text-color);">Field</div>
                <div style="height: 14px; background: linear-gradient(to right, rgb(0,0,255), rgb(0,255,255), rgb(0,255,0), rgb(255,255,0), rgb(255,0,0)); border-radius: 4px; border: 1px solid rgba(0,0,0,0.1);"></div>
                <div style="display: flex; justify-content: space-between; font-size: 11px; margin-top: 4px; font-family: monospace; color: var(--text-muted); font-weight: 600;">
                    <span id="legend-min">0.00</span>
                    <span id="legend-max">1.00</span>
                </div>
            </div>
        </div>
        <div class="instructions">Drag to PAN | Wheel to ZOOM</div>
    </div>

    <script>
        const geometryData = __DATA__;

        document.getElementById('cd-val').innerText = geometryData.drag_coefficient.toFixed(6);
        document.getElementById('grid-size').innerText = `${geometryData.nx} x ${geometryData.ny}`;
        document.getElementById('domain-size').innerText = `${geometryData.xlength.toFixed(1)}m x ${geometryData.ylength.toFixed(1)}m`;
        document.getElementById('radii-container').innerText = JSON.stringify(geometryData.radii.map(r => Number(r.toFixed(3))));
        
        if (geometryData.output_dir) {
            document.getElementById('inference-folder-path').innerText = geometryData.output_dir;
        } else {
            document.getElementById('inference-folder-path').style.display = 'none';
        }

        const canvas = document.getElementById('viewer-canvas');
        const ctx = canvas.getContext('2d');
        const container = document.getElementById('canvas-container');

        const nx = geometryData.nx;
        const ny = geometryData.ny;
        
        let scale = 1.0;
        let translate = { x: 0, y: 0 };
        let isDragging = false;
        let dragStart = { x: 0, y: 0 };
        let activeField = 'none';

        const COLORS = {
            fluid: '#f8fafc',
            solid: '#475569',
            inlet: '#10b981',
            outlet: '#ef4444',
            payload: '#f87171',
            payloadStroke: '#dc2626',
            constraint: '#16a34a',
            spline: '#ec4899',
            nodes: '#2563eb',
            centroid: '#d97706'
        };

        // Initialize simulation buttons
        if (geometryData.velocity_mag) {
            document.getElementById('btn-field-velocity').style.display = 'block';
        }
        if (geometryData.pressure) {
            document.getElementById('btn-field-pressure').style.display = 'block';
        }
        if (geometryData.temperature) {
            document.getElementById('btn-field-temperature').style.display = 'block';
        }

        const fieldButtons = document.querySelectorAll('.sim-btn');
        fieldButtons.forEach(btn => {
            btn.addEventListener('click', (e) => {
                fieldButtons.forEach(b => b.classList.remove('active'));
                btn.classList.add('active');
                activeField = btn.getAttribute('data-field');
                draw();
            });
        });

        function resizeCanvas() {
            canvas.width = container.clientWidth - 40;
            canvas.height = container.clientHeight - 40;
            draw();
        }

        function resetView() {
            const scaleX = canvas.width / nx;
            const scaleY = canvas.height / ny;
            scale = Math.min(scaleX, scaleY) * 0.9;
            
            translate.x = (canvas.width - nx * scale) / 2;
            translate.y = (canvas.height - ny * scale) / 2;
            draw();
        }

        function fitToBoundary() {
            const margin = 5;
            const xIndices = [];
            geometryData.payload_pixels.forEach(p => xIndices.push(p[0]));
            geometryData.constraint_pixels.forEach(p => xIndices.push(p[0]));
            
            const minX = Math.max(0, Math.min(...xIndices) - margin);
            const maxX = Math.min(nx, Math.max(...xIndices) + margin);
            const minY = 0;
            const maxY = ny;
            
            const widthCells = maxX - minX;
            const heightCells = maxY - minY;
            
            scale = Math.min(canvas.width / widthCells, canvas.height / heightCells) * 0.95;
            translate.x = -minX * scale + (canvas.width - widthCells * scale) / 2;
            translate.y = -minY * scale + (canvas.height - heightCells * scale) / 2;
            draw();
        }

        function getMinMax2D(arr) {
            let min = Infinity;
            let max = -Infinity;
            if (!arr) return { min, max };
            for (let r = 0; r < arr.length; r++) {
                for (let c = 0; c < arr[r].length; c++) {
                    // Map VTK index (r, c) to mask index (r_mask, c_mask) to exclude solid cells
                    let r_mask = (geometryData.ny - 2) - r;
                    let c_mask = c + 1;
                    
                    // Clamp for safety
                    if (r_mask < 0) r_mask = 0;
                    if (r_mask >= geometryData.ny) r_mask = geometryData.ny - 1;
                    if (c_mask < 0) c_mask = 0;
                    if (c_mask >= geometryData.nx) c_mask = geometryData.nx - 1;

                    if (geometryData.mask[r_mask][c_mask] !== 3) {
                        const val = arr[r][c];
                        if (val < min) min = val;
                        if (val > max) max = val;
                    }
                }
            }
            if (min === Infinity) { min = 0; max = 0; }
            return { min, max };
        }

        function getJetColor(value, min, max) {
            if (max === min) return 'rgb(0, 0, 255)';
            let v = (value - min) / (max - min);
            v = Math.max(0, Math.min(1, v));
            let r = 0, g = 0, b = 0;
            if (v < 0.25) {
                r = 0;
                g = Math.round(v * 4.0 * 255);
                b = 255;
            } else if (v < 0.5) {
                r = 0;
                g = 255;
                b = Math.round((0.5 - v) * 4.0 * 255);
            } else if (v < 0.75) {
                r = Math.round((v - 0.5) * 4.0 * 255);
                g = 255;
                b = 0;
            } else {
                r = 255;
                g = Math.round((1.0 - v) * 4.0 * 255);
                b = 0;
            }
            return `rgb(${r}, ${g}, ${b})`;
        }

        function updateLegend(fieldName, min, max) {
            const card = document.getElementById('legend-card');
            const title = document.getElementById('legend-title');
            const minSpan = document.getElementById('legend-min');
            const maxSpan = document.getElementById('legend-max');
            
            let label = "";
            if (fieldName === 'velocity') label = "Velocity Magnitude (m/s)";
            else if (fieldName === 'pressure') label = "Pressure (Pa)";
            else if (fieldName === 'temperature') label = "Temperature (K)";
            
            title.innerText = label;
            minSpan.innerText = min.toFixed(4);
            maxSpan.innerText = max.toFixed(4);
            card.style.display = 'block';
        }
        
        function hideLegend() {
            document.getElementById('legend-card').style.display = 'none';
        }

        function draw() {
            ctx.setTransform(1, 0, 0, 1, 0, 0);
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            
            ctx.setTransform(scale, 0, 0, scale, translate.x, translate.y);

            const showCells = document.getElementById('layer-cells').checked;
            const showGrid = document.getElementById('layer-grid').checked;
            const showSpline = document.getElementById('layer-spline').checked;
            const showNodes = document.getElementById('layer-nodes').checked;
            const showPayload = document.getElementById('layer-payload').checked;
            const showConstraint = document.getElementById('layer-constraint').checked;

            const splineLineWidth = parseFloat(document.getElementById('thick-spline').value);
            const payloadLineWidth = parseFloat(document.getElementById('thick-payload').value);
            const constraintLineWidth = parseFloat(document.getElementById('thick-constraint').value);

            if (showCells) {
                let fieldData = null;
                let fieldMin = 0;
                let fieldMax = 0;
                
                if (activeField === 'velocity' && geometryData.velocity_mag) {
                    fieldData = geometryData.velocity_mag;
                } else if (activeField === 'pressure' && geometryData.pressure) {
                    fieldData = geometryData.pressure;
                } else if (activeField === 'temperature' && geometryData.temperature) {
                    fieldData = geometryData.temperature;
                }
                
                if (fieldData) {
                    const minMax = getMinMax2D(fieldData);
                    fieldMin = minMax.min;
                    fieldMax = minMax.max;
                    updateLegend(activeField, fieldMin, fieldMax);
                } else {
                    hideLegend();
                }

                for (let r = 0; r < ny; r++) {
                    for (let c = 0; c < nx; c++) {
                        const val = geometryData.mask[r][c];
                        if (val === 3) {
                            ctx.fillStyle = COLORS.solid;
                            ctx.fillRect(c, r, 1.02, 1.02);
                        } else {
                            if (fieldData) {
                                // Map canvas cell (r, c) to VTK cell index with Y inversion and safety clamping
                                let vtk_r = (fieldData.length - 1) - (r - 1);
                                if (vtk_r < 0) vtk_r = 0;
                                if (vtk_r >= fieldData.length) vtk_r = fieldData.length - 1;

                                let vtk_c = c - 1;
                                if (vtk_c < 0) vtk_c = 0;
                                if (vtk_c >= fieldData[vtk_r].length) vtk_c = fieldData[vtk_r].length - 1;

                                const cellVal = fieldData[vtk_r][vtk_c];
                                ctx.fillStyle = getJetColor(cellVal, fieldMin, fieldMax);
                            } else {
                                if (val === 1) {
                                    ctx.fillStyle = COLORS.inlet;
                                } else if (val === 2) {
                                    ctx.fillStyle = COLORS.outlet;
                                } else {
                                    ctx.fillStyle = COLORS.fluid;
                                }
                            }
                            ctx.fillRect(c, r, 1.02, 1.02);
                        }
                    }
                }
            } else {
                hideLegend();
            }

            if (showGrid) {
                ctx.lineWidth = 0.02;
                ctx.strokeStyle = 'rgba(15, 23, 42, 0.25)';
                ctx.beginPath();
                for (let x = 0; x <= nx; x++) {
                    ctx.moveTo(x, 0);
                    ctx.lineTo(x, ny);
                }
                for (let y = 0; y <= ny; y++) {
                    ctx.moveTo(0, y);
                    ctx.lineTo(nx, y);
                }
                ctx.stroke();
            }

            if (showConstraint) {
                ctx.lineWidth = constraintLineWidth * 0.1;
                ctx.strokeStyle = COLORS.constraint;
                ctx.setLineDash([0.3, 0.2]);
                ctx.beginPath();
                geometryData.constraint_pixels.forEach((p, idx) => {
                    if (idx === 0) ctx.moveTo(p[0], p[1]);
                    else ctx.lineTo(p[0], p[1]);
                });
                ctx.closePath();
                ctx.stroke();
                ctx.setLineDash([]);
            }

            if (showPayload) {
                ctx.lineWidth = payloadLineWidth * 0.1;
                ctx.strokeStyle = COLORS.payloadStroke;
                ctx.fillStyle = 'rgba(239, 68, 68, 0.15)';
                ctx.beginPath();
                geometryData.payload_pixels.forEach((p, idx) => {
                    if (idx === 0) ctx.moveTo(p[0], p[1]);
                    else ctx.lineTo(p[0], p[1]);
                });
                ctx.closePath();
                ctx.fill();
                ctx.stroke();
            }

            if (showSpline) {
                ctx.lineWidth = splineLineWidth * 0.1;
                ctx.strokeStyle = COLORS.spline;
                ctx.beginPath();
                geometryData.spline_x.forEach((xVal, idx) => {
                    const yVal = geometryData.spline_y[idx];
                    if (idx === 0) ctx.moveTo(xVal, yVal);
                    else ctx.lineTo(xVal, yVal);
                });
                ctx.stroke();
            }

            if (showNodes) {
                ctx.fillStyle = COLORS.nodes;
                geometryData.nodes_x.forEach((xVal, idx) => {
                    const yVal = geometryData.nodes_y[idx];
                    ctx.beginPath();
                    ctx.arc(xVal, yVal, 0.45, 0, 2 * Math.PI);
                    ctx.fill();
                });

                const cx = geometryData.centroid[0];
                const cy = geometryData.centroid[1];
                ctx.strokeStyle = COLORS.centroid;
                ctx.lineWidth = 0.18;
                ctx.beginPath();
                ctx.moveTo(cx - 0.6, cy - 0.6);
                ctx.lineTo(cx + 0.6, cy + 0.6);
                ctx.moveTo(cx + 0.6, cy - 0.6);
                ctx.lineTo(cx - 0.6, cy + 0.6);
                ctx.stroke();
            }
        }

        container.addEventListener('mousedown', (e) => {
            isDragging = true;
            dragStart.x = e.clientX - translate.x;
            dragStart.y = e.clientY - translate.y;
        });

        window.addEventListener('mousemove', (e) => {
            if (!isDragging) return;
            translate.x = e.clientX - dragStart.x;
            translate.y = e.clientY - dragStart.y;
            draw();
        });

        window.addEventListener('mouseup', () => {
            isDragging = false;
        });

        container.addEventListener('wheel', (e) => {
            e.preventDefault();
            const rect = canvas.getBoundingClientRect();
            const mouseX = e.clientX - rect.left;
            const mouseY = e.clientY - rect.top;
            const gridX = (mouseX - translate.x) / scale;
            const gridY = (mouseY - translate.y) / scale;
            
            const zoomFactor = e.deltaY < 0 ? 1.15 : 0.85;
            const newScale = Math.min(Math.max(scale * zoomFactor, 0.2), 100);
            
            translate.x = mouseX - gridX * newScale;
            translate.y = mouseY - gridY * newScale;
            scale = newScale;
            
            draw();
        }, { passive: false });

        const toggles = ['layer-cells', 'layer-grid', 'layer-spline', 'layer-nodes', 'layer-payload', 'layer-constraint'];
        toggles.forEach(id => {
            document.getElementById(id).addEventListener('change', draw);
        });

        // Initialize values from geometryData (which comes from Python)
        const initSplineThick = geometryData.spline_linewidth || 2.5;
        const initPayloadThick = geometryData.payload_linewidth || 1.5;
        const initConstraintThick = geometryData.constraint_linewidth || 1.5;

        // Set initial slider positions and text labels
        document.getElementById('thick-spline').value = initSplineThick;
        document.getElementById('val-spline-thick').innerText = initSplineThick.toFixed(1);
        document.getElementById('thick-payload').value = initPayloadThick;
        document.getElementById('val-payload-thick').innerText = initPayloadThick.toFixed(1);
        document.getElementById('thick-constraint').value = initConstraintThick;
        document.getElementById('val-constraint-thick').innerText = initConstraintThick.toFixed(1);

        // Add event listeners for thickness sliders
        ['thick-spline', 'thick-payload', 'thick-constraint'].forEach(id => {
            const input = document.getElementById(id);
            const valLabel = document.getElementById(`val-${id.replace('thick-', '')}-thick`);
            input.addEventListener('input', (e) => {
                const val = parseFloat(e.target.value);
                valLabel.innerText = val.toFixed(1);
                draw();
            });
        });

        document.getElementById('btn-reset').addEventListener('click', resetView);
        document.getElementById('btn-fit').addEventListener('click', fitToBoundary);

        window.addEventListener('resize', resizeCanvas);

        resizeCanvas();
        resetView();
    </script>
</body>
</html>"""

        html_content = html_template.replace("__DATA__", json.dumps(data))
        output_html_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_html_path, "w", encoding="utf-8") as f:
            f.write(html_content)
        print(f"[PLOT] Generated interactive HTML viewer: {output_html_path}")
        
        # Instantly open the generated HTML in default browser
        try:
            import webbrowser
            html_url = output_html_path.resolve().as_uri()
            print(f"[INFO] Instantly opening interactive HTML in browser: {html_url}")
            webbrowser.open(html_url)
        except Exception as e:
            print(f"[WARNING] Could not open browser automatically: {e}")
    except Exception as e:
        print(f"[WARNING] Error generating interactive HTML plot: {e}")


def run_single_inference(
    folder_name: str,
    payload_coords: np.ndarray,
    constraint_coords: np.ndarray,
    boundary_coords: np.ndarray,
    case_label: str,
    output_dir_str: str = None,
    payload_linewidth: float = 1.5,
    constraint_linewidth: float = 1.5,
    spline_linewidth: float = 2.5,
) -> dict:
    """Executes the full GNN inference and CFD simulation pipeline for a single input case."""
    study_path = Path(folder_name)
    if not study_path.exists():
        study_path = Path("data/DeepLearning") / folder_name

    if not study_path.exists() or not study_path.is_dir():
        print(f"Error: Model study directory not found: {folder_name}")
        sys.exit(1)

    study_path = study_path.resolve()

    config_yaml_path = study_path / "config.yaml"
    if not config_yaml_path.exists():
        print(f"Error: config.yaml not found at {config_yaml_path}")
        sys.exit(1)

    with open(config_yaml_path, "r") as f:
        try:
            config = yaml.safe_load(f)
        except Exception as e:
            print(f"Error reading config.yaml: {e}")
            sys.exit(1)

    try:
        num_nodes = config["architecture"]["mlp"]["output_features"]
    except KeyError:
        print("Error: Could not extract output_features from config.yaml")
        sys.exit(1)

    # Validate coordinates
    for name, arr in [("payload_coords", payload_coords), ("constraint_coords", constraint_coords), ("boundary_coords", boundary_coords)]:
        if arr.ndim != 2 or arr.shape[1] != 2:
            print(f"Error: {name} must have shape [N, 2], got {arr.shape}")
            sys.exit(1)

    if output_dir_str:
        output_dir = Path(output_dir_str).resolve()
    else:
        parent_dir = study_path / "plots" / "inference"
        parent_dir.mkdir(parents=True, exist_ok=True)
        max_idx = 0
        for item in parent_dir.iterdir():
            if item.is_dir():
                match = re.match(r"^inference_(\d+)$", item.name)
                if match:
                    idx = int(match.group(1))
                    if idx > max_idx:
                        max_idx = idx
        next_idx = max_idx + 1
        output_dir = parent_dir / f"inference_{next_idx}"

    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("                 CFD INFERENCE RUNNER & PIPELINE EMULATOR")
    print("=" * 70)
    print(f"Model Directory:   {study_path}")
    print(f"Config Nodes:      {num_nodes}")
    print(f"Target Input:      {case_label}")
    print(f"Output Plots Dir:  {output_dir}")

    workspaces_dir = project_root / "tmp" / "run_workspaces"
    print("\n=== Stage 0: Workspace hygiene ===")
    if workspaces_dir.exists():
        try:
            print(f"Cleaning existing run workspaces in {workspaces_dir}...")
            shutil.rmtree(workspaces_dir)
        except Exception as e:
            print(f"[WARNING] Could not clean {workspaces_dir}: {e}")
    workspaces_dir.mkdir(parents=True, exist_ok=True)

    predictor = CorrectionFactorToRadiusRangePredictor(
        weights_path=str(study_path),
        mode="learning",
    )
    optimizer = CMAESOptimizer(
        predictor_model=predictor,
        sigma0=0.1,
        popsize=2,
        penalty_score=100.0,
        seed=42,
    )
    solver = FluidchenSolver(
        build_path=project_root / "src" / "fluidchen_cpp" / "build",
        source_path=project_root / "src" / "fluidchen_cpp",
    )
    workspace_mgr = LocalWorkspaceManager(sync_filename="sync_status.json")
    simulation_engine = SimulationEngine(
        solver=solver,
        workspace_manager=workspace_mgr,
        progress_printer=MinimalistConsolePrinter(),
        base_path=workspaces_dir,
        max_workers=1,
    )
    physics_engine = PhysicsCoefficientEngine(CustomASCIIParser(), DragCoefficientEvaluator())

    orchestrator = OptimizationOrchestrator(
        study_dir=str(study_path),
        training_dataset=[(payload_coords, constraint_coords, boundary_coords)],
        predictor=predictor,
        simulation_engine=simulation_engine,
        physics_engine=physics_engine,
        optimizer=optimizer,
        num_nodes=num_nodes,
        seed=42,
    )

    print("\n=== Stage 1: Running Zero-Shot Inference ===")
    try:
        result = orchestrator.infer(
            unseen_payload_coords=payload_coords,
            unseen_constraint_coords=constraint_coords,
            unseen_boundary_coords=boundary_coords,
            output_pgm_path=str(output_dir / "predicted_fairing.pgm"),
            weights_path=str(study_path),
        )
    except Exception as e:
        print(f"\n[ERROR] Inference execution failed: {e}")
        raise e

    print("\n" + "=" * 70)
    print("                         INFERENCE PIPELINE RESULTS")
    print("=" * 70)
    print(f"Optimal Predicted Radii ({num_nodes} parameters):")
    formatted_radii = [round(float(r), 4) for r in result["radii"]]
    print(formatted_radii)
    print(f"\nDrag Coefficient (Cd): {result['drag_coefficient']:.6f}")
    print("\nASCII Geometry Grid Preview:")
    print(print_ascii_geometry(result["mask"]))
    print("=" * 70)

    print("\n=== Stage 2: Plot Generation ===")
    plot_physical_geometry(
        payload=payload_coords,
        constraint=constraint_coords,
        boundary=boundary_coords,
        result=result,
        domain_bounds=orchestrator.domain_bounds,
        num_nodes=num_nodes,
        output_png_path=output_dir / "geometry_inference.png",
        payload_linewidth=payload_linewidth,
        constraint_linewidth=constraint_linewidth,
        spline_linewidth=spline_linewidth,
    )

    vtk_dir = Path(result["vtk_output_dir"])
    vtk_files = sorted(list(vtk_dir.glob("*.vtk")))
    if vtk_files:
        latest_vtk = vtk_files[-1]
        generate_velocity_plot(latest_vtk, output_dir / "velocity_field.png")
    else:
        print("[WARNING] No VTK files found, skipping velocity field plot.")

    print("\n=== Stage 3: Interactive Plot Generation ===")
    generate_interactive_html(
        payload=payload_coords,
        constraint=constraint_coords,
        boundary=boundary_coords,
        result=result,
        domain_bounds=orchestrator.domain_bounds,
        num_nodes=num_nodes,
        output_html_path=output_dir / "interactive_plot.html",
        payload_linewidth=payload_linewidth,
        constraint_linewidth=constraint_linewidth,
        spline_linewidth=spline_linewidth,
    )

    print(f"\nInference execution and emulation completed successfully.")
    print(f"Result files and plots saved at: {output_dir}\n")
    return result


def extract_boundary_coords(folder_path: Path) -> List[List[float]]:
    """Extracts boundary_coords from geometry/geometries.json in the weight folder, or defaults if not found."""
    # Try geometry/geometries.json
    p = folder_path / "geometry" / "geometries.json"
    if p.exists():
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list) and len(data) > 0:
                    inputs = data[0].get("input", {})
                    if "boundary_coords" in inputs:
                        print(f"[INFO] Extracted boundary_coords from {p.relative_to(project_root)}")
                        return inputs["boundary_coords"]
        except Exception as e:
            print(f"[WARNING] Failed to parse boundary_coords from {p}: {e}")

    # Fallback to checking any json inside the folder
    for child in folder_path.glob("**/*.json"):
        try:
            with open(child, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list) and len(data) > 0:
                    inputs = data[0].get("input", {})
                    if "boundary_coords" in inputs:
                        print(f"[INFO] Extracted boundary_coords from {child.relative_to(project_root)}")
                        return inputs["boundary_coords"]
                elif isinstance(data, dict):
                    inputs = data.get("input", data)
                    if "boundary_coords" in inputs:
                        print(f"[INFO] Extracted boundary_coords from {child.relative_to(project_root)}")
                        return inputs["boundary_coords"]
        except Exception:
            continue

    print("[WARNING] Could not find boundary_coords in weight folder. Using default [[0.0, 0.0], [10.0, 0.0], [10.0, 2.0], [0.0, 2.0]].")
    return [[0.0, 0.0], [10.0, 0.0], [10.0, 2.0], [0.0, 2.0]]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Combined Geometry Editor & CFD Inference Pipeline"
    )
    parser.add_argument(
        "folder_name",
        type=str,
        nargs="?",
        default=None,
        help="Model directory name under data/DeepLearning/ or absolute path. If not specified, prompts the user."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory to save plots. Defaults to study_dir/plots/inference/inference_<N>."
    )
    parser.add_argument(
        "--payload-linewidth",
        type=float,
        default=1.5,
        help="Line width for the solid payload in plots (default: 1.5)"
    )
    parser.add_argument(
        "--constraint-linewidth",
        type=float,
        default=1.5,
        help="Line width for the constraint volume in plots (default: 1.5)"
    )
    parser.add_argument(
        "--spline-linewidth",
        type=float,
        default=2.5,
        help="Line width for the predicted B-spline fairing in plots (default: 2.5)"
    )
    args = parser.parse_args()

    # Determine weight folder
    study_path = None
    if args.folder_name:
        study_path = Path(args.folder_name)
        if not study_path.exists():
            study_path = Path("data/DeepLearning") / args.folder_name
        if not study_path.exists() or not study_path.is_dir():
            print(f"[ERROR] Model directory not found: {args.folder_name}")
            sys.exit(1)
        study_path = study_path.resolve()
    else:
        # Scan data/DeepLearning
        dl_dir = Path("data/DeepLearning")
        folders = []
        if dl_dir.exists() and dl_dir.is_dir():
            folders = sorted([
                d for d in dl_dir.iterdir() 
                if d.is_dir() and d.name != "old_not_important"
            ])
        
        if not folders:
            weights_input = input("Enter weights folder path (under data/DeepLearning/ or absolute): ").strip()
            study_path = Path(weights_input)
            if not study_path.exists():
                study_path = Path("data/DeepLearning") / weights_input
            if not study_path.exists() or not study_path.is_dir():
                print(f"[ERROR] Model directory not found: {weights_input}")
                sys.exit(1)
            study_path = study_path.resolve()
        else:
            print("\nAvailable weight folders:")
            for idx, folder in enumerate(folders):
                print(f"[{idx + 1}] {folder.name}")
            
            while True:
                choice = input(f"Select weight folder (1-{len(folders)}) or enter custom path: ").strip()
                if not choice:
                    continue
                if choice.isdigit():
                    val = int(choice)
                    if 1 <= val <= len(folders):
                        study_path = folders[val - 1].resolve()
                        break
                    else:
                        print(f"Please enter a number between 1 and {len(folders)}.")
                        continue
                study_path = Path(choice)
                if not study_path.exists():
                    study_path = Path("data/DeepLearning") / choice
                if not study_path.exists() or not study_path.is_dir():
                    print(f"Path does not exist or is not a directory: {choice}")
                    continue
                study_path = study_path.resolve()
                break

    print(f"\n[INFO] Selected model directory: {study_path}")

    # Extract boundary_coords
    boundary_coords = extract_boundary_coords(study_path)
    print(f"[INFO] Using Boundary Coordinates: {boundary_coords}")

    # Start Matplotlib editor
    print("\n[INIT] Starting Geometry Editor...")
    print("Instructions: Draw Payload (Blue) and Constraint (Red). Click 'Save Case & Next' to save a case. Click 'Run Inference' to start inference.")
    editor_app = GeometryEditor(boundary_coords=boundary_coords)

    # Check if inference was triggered
    if hasattr(editor_app, "run_inference_triggered") and editor_app.run_inference_triggered:
        cases = editor_app.cases
        if not cases:
            print("[INFO] No cases drawn/saved. Exiting.")
            sys.exit(0)

        print(f"\n[INFO] Running inference on {len(cases)} case(s)...")
        for idx, case in enumerate(cases):
            case_id = case["id"]
            case_label = f"custom_case_{case_id}"
            print(f"\n--- Processing {case_label} ({idx + 1}/{len(cases)}) ---")
            
            # Execute inference
            run_single_inference(
                folder_name=str(study_path),
                payload_coords=np.array(case["input"]["payload_coords"], dtype=float),
                constraint_coords=np.array(case["input"]["constraint_coords"], dtype=float),
                boundary_coords=np.array(case["input"]["boundary_coords"], dtype=float),
                case_label=case_label,
                output_dir_str=args.output_dir,
                payload_linewidth=args.payload_linewidth,
                constraint_linewidth=args.constraint_linewidth,
                spline_linewidth=args.spline_linewidth,
            )
    else:
        print("[INFO] Geometry Editor closed without running inference.")


if __name__ == "__main__":
    main()
