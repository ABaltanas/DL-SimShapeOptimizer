#!/usr/bin/env python
import os
import json
import sys
import matplotlib.pyplot as plt
from matplotlib.widgets import RectangleSelector, Button, RadioButtons
from matplotlib.patches import Rectangle, Polygon
from typing import List, Dict, Any, Optional, TextIO

class GeometryEditor:
    def __init__(self, boundary_coords: Optional[List[List[float]]] = None) -> None:
        # Data storage initialization
        self.cases: List[Dict[str, Any]] = []
        self.current_id: int = 1
        self.current_payload: Optional[List[List[float]]] = None
        self.current_constraint: Optional[List[List[float]]] = None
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
        
        self.ax.set_xlim(xmin, xmax)
        self.ax.set_ylim(ymin, ymax)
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
        self.btn_export: Button = Button(ax_export, 'Export JSON')
        self.btn_export.on_clicked(self.export_json)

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

    def export_json(self, event: Any) -> None:
        """Dumps all cases to JSON and exits the program."""
        if not self.cases:
            print("[ERROR] No cases to export.")
            return

        out_file: str = "custom_geometries.json"
        
        # Explicit type hinting for file handler
        f: TextIO
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(self.cases, f, indent=4)
            
        print(f"[SUCCESS] Exported {len(self.cases)} cases to {out_file}")
        sys.exit(0)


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
            self.ax.set_xlim(min(xs), max(xs))
            self.ax.set_ylim(min(ys), max(ys))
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


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Geometry Editor and Visualizer")
    parser.add_argument(
        "--mode",
        choices=["create", "visualize"],
        help="Operation mode: 'create' or 'visualize'. If not specified, prompts the user."
    )
    parser.add_argument(
        "--boundary-coords",
        type=str,
        help="Boundary coordinates. Can be a JSON list of coordinate pairs "
             "(e.g. '[[0.0,0.0],[10.0,0.0],[10.0,2.0],[0.0,2.0]]') or "
             "a space-separated list of x,y coordinates (e.g. '0,0 10,0 10,2 0,2')."
    )
    parser.add_argument(
        "--json-path",
        type=str,
        help="Path to the JSON file to visualize (for 'visualize' mode)."
    )
    
    args = parser.parse_args()

    # Parse boundary_coords if provided
    boundary_coords = None
    if args.boundary_coords:
        try:
            # Try to parse as JSON first
            boundary_coords = json.loads(args.boundary_coords)
            if not isinstance(boundary_coords, list) or not all(isinstance(pt, list) and len(pt) == 2 for pt in boundary_coords):
                raise ValueError("JSON must be a list of 2-element lists")
        except Exception:
            # Fallback to space-separated coordinates
            try:
                pairs = args.boundary_coords.strip().split()
                boundary_coords = []
                for p in pairs:
                    x, y = map(float, p.split(','))
                    boundary_coords.append([x, y])
            except Exception as e:
                print(f"[ERROR] Failed to parse boundary-coords: {e}")
                print("\nExamples of correct usage:")
                print("1. As a JSON list:")
                print("   python scripts/inputcase_generator.py --boundary-coords \"[[0.0,0.0],[10.0,0.0],[10.0,2.0],[0.0,2.0]]\"")
                print("2. As space-separated coordinate pairs (x,y):")
                print("   python scripts/inputcase_generator.py --boundary-coords \"0,0 10,0 10,2 0,2\"")
                sys.exit(1)

    # Determine mode
    mode = args.mode
    if not mode:
        mode = input("Do you want to 'create' new geometries or 'visualize' existing ones? (create/visualize): ").strip().lower()

    if mode == "create":
        print("[INIT] Starting Geometry Editor...")
        # Retain reference to prevent garbage collection of interactive widgets
        editor_app: GeometryEditor = GeometryEditor(boundary_coords=boundary_coords)
        
    elif mode == "visualize":
        json_path = args.json_path
        if not json_path:
            json_path = input("Enter the relative or absolute path to the JSON file: ").strip()
        if not os.path.exists(json_path):
            print(f"[ERROR] File not found at path: {json_path}")
            sys.exit(1)
            
        print(f"[INIT] Starting Geometry Visualizer for {json_path}...")
        visualizer_app: GeometryVisualizer = GeometryVisualizer(json_path)
        
    else:
        print("[ERROR] Invalid selection. Please restart and type either 'create' or 'visualize'.")
        sys.exit(1)

if __name__ == "__main__":
    main()