"""Interactive Matplotlib geometry editor and JSON case visualizer."""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.widgets import Button, RadioButtons, RectangleSelector

from aerodynamic_optimizer.paths import DEFAULT_CUSTOM_GEOMETRIES_PATH


class GeometryEditor:
    """Interactive Matplotlib canvas for drawing payload and constraint rectangles."""

    def __init__(
        self,
        boundary_coords: Optional[List[List[float]]] = None,
        output_path: Optional[Union[str, Path]] = None,
        action_label: str = "Run Inference",
    ) -> None:
        self.cases: List[Dict[str, Any]] = []
        self.current_id: int = 1
        self.current_payload: Optional[List[List[float]]] = None
        self.current_constraint: Optional[List[List[float]]] = None
        self.run_inference_triggered: bool = False
        self.output_path = Path(output_path or DEFAULT_CUSTOM_GEOMETRIES_PATH)

        if boundary_coords is None:
            self.boundary_coords = [[0.0, 0.0], [10.0, 0.0], [10.0, 2.0], [0.0, 2.0]]
        else:
            self.boundary_coords = boundary_coords

        self.fig, self.ax = plt.subplots(figsize=(10, 5))
        plt.subplots_adjust(bottom=0.3)

        xs = [pt[0] for pt in self.boundary_coords]
        ys = [pt[1] for pt in self.boundary_coords]
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)

        self.ax.set_xlim(xmin - 0.2, xmax + 0.2)
        self.ax.set_ylim(ymin - 0.2, ymax + 0.2)
        self.ax.set_aspect("equal", adjustable="box")
        self.ax.set_title(f"Case {self.current_id}: Draw Payload and Constraint")
        self.ax.grid(True)

        bound_poly = Polygon(
            self.boundary_coords,
            closed=True,
            fill=False,
            edgecolor="black",
            linewidth=2,
        )
        self.ax.add_patch(bound_poly)

        ax_radio = plt.axes([0.05, 0.05, 0.25, 0.15])
        self.radio = RadioButtons(ax_radio, ("Payload (Blue)", "Constraint (Red)"))
        self.radio.on_clicked(self.toggle_selector)

        ax_next = plt.axes([0.4, 0.05, 0.2, 0.1])
        self.btn_next = Button(ax_next, "Save Case & Next")
        self.btn_next.on_clicked(self.save_case)

        ax_export = plt.axes([0.65, 0.05, 0.2, 0.1])
        self.btn_export = Button(ax_export, action_label)
        self.btn_export.on_clicked(self.trigger_action)

        props_payload: Dict[str, Any] = {
            "facecolor": "blue",
            "edgecolor": "blue",
            "alpha": 0.3,
            "fill": True,
        }
        self.rs_payload = RectangleSelector(
            self.ax,
            self.on_select_payload,
            useblit=True,
            button=[1],
            minspanx=0.1,
            minspany=0.1,
            spancoords="data",
            interactive=True,
            props=props_payload,
        )

        props_constraint: Dict[str, Any] = {
            "facecolor": "red",
            "edgecolor": "red",
            "alpha": 0.3,
            "fill": True,
        }
        self.rs_constraint = RectangleSelector(
            self.ax,
            self.on_select_constraint,
            useblit=True,
            button=[1],
            minspanx=0.1,
            minspany=0.1,
            spancoords="data",
            interactive=True,
            props=props_constraint,
        )

        self.rs_constraint.set_active(False)
        plt.show()

    def toggle_selector(self, label: str) -> None:
        """Toggle active selector based on the selected radio option."""
        if "Payload" in label:
            self.rs_payload.set_active(True)
            self.rs_constraint.set_active(False)
        else:
            self.rs_payload.set_active(False)
            self.rs_constraint.set_active(True)
        self.fig.canvas.draw_idle()

    def _extract_coords(self, eclick: Any, erelease: Any) -> List[List[float]]:
        """Parse rectangle corners counter-clockwise starting bottom-left."""
        x1, y1 = float(eclick.xdata), float(eclick.ydata)
        x2, y2 = float(erelease.xdata), float(erelease.ydata)

        xmin, xmax = min(x1, x2), max(x1, x2)
        ymin, ymax = min(y1, y2), max(y1, y2)

        return [
            [round(xmin, 2), round(ymin, 2)],
            [round(xmax, 2), round(ymin, 2)],
            [round(xmax, 2), round(ymax, 2)],
            [round(xmin, 2), round(ymax, 2)],
        ]

    def on_select_payload(self, eclick: Any, erelease: Any) -> None:
        self.current_payload = self._extract_coords(eclick, erelease)

    def on_select_constraint(self, eclick: Any, erelease: Any) -> None:
        self.current_constraint = self._extract_coords(eclick, erelease)

    def save_case(self, event: Any) -> None:
        """Store current case geometry and reset the canvas for the next case."""
        if self.current_payload is None or self.current_constraint is None:
            print(
                "[ERROR] You must draw both a Payload and a Constraint before saving."
            )
            return

        case_data: Dict[str, Any] = {
            "id": self.current_id,
            "input": {
                "payload_coords": self.current_payload,
                "constraint_coords": self.current_constraint,
                "boundary_coords": self.boundary_coords,
            },
        }
        self.cases.append(case_data)
        print(f"[INFO] Case {self.current_id} saved successfully.")

        self.current_id += 1
        self.current_payload = None
        self.current_constraint = None

        self.rs_payload.clear()
        self.rs_constraint.clear()

        self.radio.set_active(0)
        self.rs_payload.set_active(True)
        self.rs_constraint.set_active(False)

        self.ax.set_title(f"Case {self.current_id}: Draw Payload and Constraint")
        self.fig.canvas.draw_idle()

    def trigger_action(self, event: Any) -> None:
        """Save current valid case, write cases to JSON, and close canvas."""
        if self.current_payload is not None and self.current_constraint is not None:
            case_data: Dict[str, Any] = {
                "id": self.current_id,
                "input": {
                    "payload_coords": self.current_payload,
                    "constraint_coords": self.current_constraint,
                    "boundary_coords": self.boundary_coords,
                },
            }
            self.cases.append(case_data)
            print(f"[INFO] Final Case {self.current_id} saved automatically.")

        if not self.cases:
            print("[ERROR] No cases to export or run inference on.")
            return

        try:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.output_path, "w", encoding="utf-8") as f:
                json.dump(self.cases, f, indent=4)
            print(f"[SUCCESS] Exported {len(self.cases)} cases to {self.output_path}")
        except Exception as exc:
            print(f"[WARNING] Failed to write custom geometries JSON: {exc}")

        self.run_inference_triggered = True
        plt.close(self.fig)


class GeometryVisualizer:
    """Interactive Matplotlib browser for viewing saved geometry JSON datasets."""

    def __init__(self, json_path: str) -> None:
        self.json_path = json_path
        self.cases: List[Dict[str, Any]] = []
        try:
            with open(self.json_path, "r", encoding="utf-8") as f:
                self.cases = json.load(f)
        except Exception as exc:
            print(f"[ERROR] Failed to load JSON: {exc}")
            sys.exit(1)

        if not self.cases:
            print("[ERROR] JSON file is empty or contains no cases.")
            sys.exit(1)

        self.current_index: int = 0
        self.total_cases: int = len(self.cases)

        self.fig, self.ax = plt.subplots(figsize=(10, 5))
        plt.subplots_adjust(bottom=0.2)

        ax_prev = plt.axes([0.3, 0.05, 0.15, 0.075])
        self.btn_prev = Button(ax_prev, "Previous Case")
        self.btn_prev.on_clicked(self.prev_case)

        ax_next = plt.axes([0.55, 0.05, 0.15, 0.075])
        self.btn_next = Button(ax_next, "Next Case")
        self.btn_next.on_clicked(self.next_case)

        self.draw_case(self.current_index)
        plt.show()

    def draw_case(self, index: int) -> None:
        """Render geometry polygons for the case at ``index``."""
        self.ax.clear()
        self.ax.grid(True)

        case_data = self.cases[index]
        case_id = case_data.get("id", index + 1)
        inputs = case_data.get("input", {})

        boundary_coords = inputs.get("boundary_coords", [])
        payload_coords = inputs.get("payload_coords", [])
        constraint_coords = inputs.get("constraint_coords", [])

        self.ax.set_title(
            f"Visualizing Case ID: {case_id} ({index + 1}/{self.total_cases})"
        )

        if boundary_coords:
            xs = [pt[0] for pt in boundary_coords]
            ys = [pt[1] for pt in boundary_coords]
            self.ax.set_xlim(min(xs) - 0.2, max(xs) + 0.2)
            self.ax.set_ylim(min(ys) - 0.2, max(ys) + 0.2)
        else:
            self.ax.set_xlim(0.0, 10.0)
            self.ax.set_ylim(0.0, 2.0)
        self.ax.set_aspect("equal", adjustable="box")

        if boundary_coords:
            self.ax.add_patch(
                Polygon(
                    boundary_coords,
                    closed=True,
                    fill=False,
                    edgecolor="black",
                    linewidth=2,
                )
            )
        if constraint_coords:
            self.ax.add_patch(
                Polygon(
                    constraint_coords,
                    closed=True,
                    fill=True,
                    facecolor="red",
                    alpha=0.3,
                )
            )
        if payload_coords:
            self.ax.add_patch(
                Polygon(
                    payload_coords,
                    closed=True,
                    fill=True,
                    facecolor="blue",
                    alpha=0.6,
                )
            )

        self.fig.canvas.draw_idle()

    def next_case(self, event: Any) -> None:
        """Advance to the next case."""
        if self.current_index < self.total_cases - 1:
            self.current_index += 1
            self.draw_case(self.current_index)
        else:
            print("[INFO] You are already at the last case.")

    def prev_case(self, event: Any) -> None:
        """Return to the previous case."""
        if self.current_index > 0:
            self.current_index -= 1
            self.draw_case(self.current_index)
        else:
            print("[INFO] You are already at the first case.")
