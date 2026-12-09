#!/usr/bin/env python
"""CLI wrapper for creating and inspecting geometry JSON datasets."""

import argparse
import json
import os
import sys

from aerodynamic_optimizer.paths import DEFAULT_CUSTOM_GEOMETRIES_PATH
from aerodynamic_optimizer.visualization import GeometryEditor, GeometryVisualizer


def _parse_boundary_coords(raw: str):
    """Parse JSON list or space-separated x,y pairs into coordinate list."""
    try:
        coords = json.loads(raw)
        if not isinstance(coords, list) or not all(
            isinstance(pt, list) and len(pt) == 2 for pt in coords
        ):
            raise ValueError("JSON must be a list of 2-element lists")
        return coords
    except Exception:
        pairs = raw.strip().split()
        return [[float(x), float(y)] for p in pairs for x, y in [p.split(",")]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Geometry Editor and Visualizer")
    parser.add_argument(
        "--mode",
        choices=["create", "visualize"],
        help="Operation mode: 'create' or 'visualize'.",
    )
    parser.add_argument(
        "--boundary-coords",
        type=str,
        help="Boundary coordinates as JSON or space-separated x,y pairs.",
    )
    parser.add_argument(
        "--json-path",
        type=str,
        help="Path to the JSON file to visualize (for 'visualize' mode).",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=str(DEFAULT_CUSTOM_GEOMETRIES_PATH),
        help="Output JSON file path for 'create' mode (default: tmp/custom_geometries.json).",
    )
    args = parser.parse_args()

    boundary_coords = None
    if args.boundary_coords:
        try:
            boundary_coords = _parse_boundary_coords(args.boundary_coords)
        except Exception as exc:
            print(f"[ERROR] Failed to parse --boundary-coords: {exc}")
            sys.exit(1)

    mode = args.mode or input(
        "Do you want to 'create' new geometries or 'visualize' existing ones? "
        "(create/visualize): "
    ).strip().lower()

    if mode == "create":
        print("[INIT] Starting Geometry Editor...")
        GeometryEditor(
            boundary_coords=boundary_coords,
            output_path=args.output_path,
            action_label="Export JSON",
        )
    elif mode == "visualize":
        json_path = args.json_path or input(
            "Enter the relative or absolute path to the JSON file: "
        ).strip()
        if not os.path.exists(json_path):
            print(f"[ERROR] File not found at path: {json_path}")
            sys.exit(1)
        print(f"[INIT] Starting Geometry Visualizer for {json_path}...")
        GeometryVisualizer(json_path)
    else:
        print("[ERROR] Invalid mode. Expected 'create' or 'visualize'.")
        sys.exit(1)


if __name__ == "__main__":
    main()
