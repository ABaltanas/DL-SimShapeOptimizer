"""Inference plotting, VTK flow visualization, and interactive HTML viewer."""

import json
import re
from pathlib import Path
from typing import Dict

import numpy as np

from aerodynamic_optimizer.geometry_engine import GeometryEngine
from aerodynamic_optimizer.paths import PROJECT_ROOT


def print_ascii_geometry(
    mask: np.ndarray, max_rows: int = 25, max_cols: int = 80
) -> str:
    """Downsample a 2D Fluidchen grid mask to render an ASCII preview."""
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


def parse_vtk_cell_data(vtk_path: Path) -> Dict[str, np.ndarray]:
    """Parse a structured grid VTK file and return reshaped cell data arrays."""
    cell_data: Dict[str, np.ndarray] = {}
    dimensions = None
    try:
        with open(vtk_path, "r", encoding="utf-8") as f:
            content = f.read()

        dim_match = re.search(r"DIMENSIONS\s+(\d+)\s+(\d+)\s+(\d+)", content)
        if dim_match:
            dimensions = (
                int(dim_match.group(1)),
                int(dim_match.group(2)),
                int(dim_match.group(3)),
            )

        cell_data_match = re.search(r"CELL_DATA\s+(\d+)", content)
        if cell_data_match:
            cell_content = content[cell_data_match.start() :]
            point_data_match = re.search(r"POINT_DATA", cell_content)
            if point_data_match:
                cell_content = cell_content[: point_data_match.start()]

            field_headers = list(
                re.finditer(
                    r"([a-zA-Z_0-9]+)\s+(\d+)\s+(\d+)\s+(double|float)", cell_content
                )
            )
            for i, match in enumerate(field_headers):
                f_name = match.group(1)
                data_start = match.end()
                data_end = (
                    field_headers[i + 1].start()
                    if i + 1 < len(field_headers)
                    else len(cell_content)
                )
                data_str = cell_content[data_start:data_end].strip()
                cell_data[f_name] = np.fromstring(data_str, dtype=float, sep=" ")

        if not dimensions:
            return {}

        nx, ny = dimensions[0] - 1, dimensions[1] - 1
        reshaped_data: Dict[str, np.ndarray] = {}
        for f_name, vals in cell_data.items():
            if len(vals) == ny * nx:
                reshaped_data[f_name] = vals.reshape((ny, nx))
            elif len(vals) == ny * nx * 3:
                reshaped_data[f_name] = vals.reshape((ny, nx, 3))
        return reshaped_data
    except Exception as exc:
        print(f"[WARNING] Error parsing VTK file {vtk_path}: {exc}")
        return {}


def generate_velocity_plot(vtk_path: Path, output_png_path: Path) -> bool:
    """Parse a structured grid VTK file and save a velocity magnitude PNG plot."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.colors as mcolors
        import matplotlib.pyplot as plt

        cell_data = parse_vtk_cell_data(vtk_path)
        if "geometry" not in cell_data or "velocity" not in cell_data:
            return False

        geom = cell_data["geometry"]
        vel = cell_data["velocity"]
        vel_mag = np.sqrt(vel[:, :, 0] ** 2 + vel[:, :, 1] ** 2)

        plt.figure(figsize=(12, 4))
        im = plt.imshow(vel_mag, cmap="jet", origin="lower", aspect="equal")
        plt.colorbar(im, label="Velocity Magnitude")

        geom_mask = np.where(geom > 0.5, 1.0, np.nan)
        plt.imshow(
            geom_mask,
            cmap=mcolors.ListedColormap(["#555555"]),
            origin="lower",
            aspect="equal",
        )

        plt.title(f"Velocity Field & Geometry ({vtk_path.name})")
        plt.xlabel("X cell index")
        plt.ylabel("Y cell index")
        plt.tight_layout()

        output_png_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_png_path, dpi=150)
        plt.close()
        print(f"[PLOT] Generated velocity plot: {output_png_path}")
        return True
    except Exception as exc:
        print(f"[WARNING] Error generating velocity plot: {exc}")
        return False


def _build_inmemory_engine(
    payload: np.ndarray,
    constraint: np.ndarray,
    radii: np.ndarray,
    domain_bounds: dict,
    num_nodes: int,
) -> GeometryEngine:
    """Build GeometryEngine and generate fairing coordinates purely in memory."""
    engine = GeometryEngine(
        payload_path=payload,
        domain_path=constraint,
        num_nodes=num_nodes,
        domain_bounds=domain_bounds,
    )
    engine.generate_geometry(radii, output_filename=None)
    return engine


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
    """Plot predicted B-spline fairing alongside payload and constraint polygons."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.patches as patches
        import matplotlib.pyplot as plt

        engine = _build_inmemory_engine(
            payload=payload,
            constraint=constraint,
            radii=result["radii"],
            domain_bounds=domain_bounds,
            num_nodes=num_nodes,
        )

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

        _, ax = plt.subplots(figsize=(10, 6))

        closed_boundary = np.vstack([boundary, boundary[0]])
        ax.plot(
            closed_boundary[:, 0],
            closed_boundary[:, 1],
            color="black",
            linestyle="-",
            linewidth=2,
            label="Tunnel Boundary",
        )

        closed_constraint = np.vstack([constraint, constraint[0]])
        ax.plot(
            closed_constraint[:, 0],
            closed_constraint[:, 1],
            color="green",
            linestyle="--",
            linewidth=constraint_linewidth,
            label="Constraint Box",
        )

        closed_payload = np.vstack([payload, payload[0]])
        ax.plot(
            closed_payload[:, 0],
            closed_payload[:, 1],
            color="red",
            linestyle="-",
            linewidth=payload_linewidth,
            label="Payload",
        )
        ax.add_patch(
            patches.Polygon(
                payload,
                closed=True,
                facecolor="red",
                alpha=0.15,
                hatch="///",
                edgecolor="red",
            )
        )

        ax.plot(
            spline_x,
            spline_y,
            color="magenta",
            linestyle="-",
            linewidth=spline_linewidth,
            label="Predicted Fairing (B-Spline)",
        )
        ax.scatter(
            nodes_x, nodes_y, color="blue", s=60, zorder=5, label="Control Points"
        )
        ax.scatter(
            centroid_x,
            centroid_y,
            color="orange",
            marker="X",
            s=100,
            zorder=5,
            label="Centroid",
        )

        ax.set_xlabel("X (m)", fontsize=11)
        ax.set_ylabel("Y (m)", fontsize=11)
        ax.set_title(
            f"Optimized Fairing Geometry (Cd: {result['drag_coefficient']:.5f})",
            fontsize=12,
            fontweight="bold",
        )
        ax.legend(loc="upper right")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.set_aspect("equal")
        ax.set_xlim(-0.5, xlength + 0.5)
        ax.set_ylim(-0.5, ylength + 0.5)

        output_png_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_png_path, dpi=200)
        plt.close()
        print(f"[PLOT] Generated physical geometry plot: {output_png_path}")
    except Exception as exc:
        print(f"[WARNING] Error generating physical geometry plot: {exc}")


_INTERACTIVE_HTML_TEMPLATE = """<!DOCTYPE html>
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
        * { box-sizing: border-box; margin: 0; padding: 0; }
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
        .stat-item { display: flex; justify-content: space-between; align-items: center; }
        .stat-label { font-size: 14px; color: var(--text-muted); }
        .stat-value { font-size: 16px; font-weight: 600; }
        .stat-value.cd { color: #d97706; font-size: 18px; }
        .slider-group { display: flex; flex-direction: column; gap: 6px; margin-bottom: 8px; }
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
        .range-input::-webkit-slider-thumb:hover { transform: scale(1.2); }
        .controls-group { display: flex; flex-direction: column; gap: 8px; }
        .toggle-container {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 6px 0;
            border-bottom: 1px solid rgba(203, 213, 225, 0.6);
        }
        .toggle-label { font-size: 14px; font-weight: 500; }
        .switch { position: relative; display: inline-block; width: 44px; height: 24px; }
        .switch input { opacity: 0; width: 0; height: 0; }
        .slider {
            position: absolute;
            cursor: pointer;
            top: 0; left: 0; right: 0; bottom: 0;
            background-color: #cbd5e1;
            transition: .3s;
            border-radius: 24px;
        }
        .slider:before {
            position: absolute;
            content: "";
            height: 16px; width: 16px; left: 4px; bottom: 4px;
            background-color: white;
            transition: .3s;
            border-radius: 50%;
        }
        input:checked + .slider { background-color: var(--accent-tertiary); }
        input:checked + .slider:before { transform: translateX(20px); }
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
        .btn:hover { background-color: #94a3b8; border-color: #94a3b8; }
        .btn.btn-primary {
            background-color: var(--accent-tertiary);
            border-color: var(--accent-tertiary);
            color: #ffffff;
        }
        .btn.btn-primary:hover { background-color: #1d4ed8; }
        .viewport { flex: 1; display: flex; flex-direction: column; position: relative; background-color: var(--bg-color); }
        .canvas-container {
            flex: 1; width: 100%; height: 100%;
            display: flex; align-items: center; justify-content: center;
            position: relative; cursor: grab;
        }
        .canvas-container:active { cursor: grabbing; }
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
        .sim-btn-group { display: flex; flex-direction: column; gap: 6px; }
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
        .sim-btn:hover { background-color: #cbd5e1; }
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
                <div class="stat-item"><span class="stat-label">Drag Coeff (Cd)</span><span class="stat-value cd" id="cd-val">0.000000</span></div>
                <div class="stat-item"><span class="stat-label">Grid Size</span><span class="stat-value" id="grid-size">102 x 102</span></div>
                <div class="stat-item"><span class="stat-label">Physical Size</span><span class="stat-value" id="domain-size">10.0m x 10.0m</span></div>
            </div>
        </div>
        <div>
            <div class="section-title">Simulation Results</div>
            <div class="sim-btn-group">
                <button class="sim-btn active" id="btn-field-none" data-field="none"><span>None (Geometry Mask)</span></button>
                <button class="sim-btn" id="btn-field-velocity" data-field="velocity" style="display: none;"><span>Velocity Magnitude</span></button>
                <button class="sim-btn" id="btn-field-pressure" data-field="pressure" style="display: none;"><span>Pressure Field</span></button>
                <button class="sim-btn" id="btn-field-temperature" data-field="temperature" style="display: none;"><span>Temperature Field</span></button>
            </div>
        </div>
        <div>
            <div class="section-title">Predicted Radii</div>
            <div class="radii-list" id="radii-container">[]</div>
        </div>
        <div>
            <div class="section-title">Layers Visualizer</div>
            <div class="controls-group">
                <div class="toggle-container"><span class="toggle-label">Grid Cells (B/W)</span><label class="switch"><input type="checkbox" id="layer-cells" checked><span class="slider"></span></label></div>
                <div class="toggle-container"><span class="toggle-label">Grid Mesh Lines</span><label class="switch"><input type="checkbox" id="layer-grid"><span class="slider"></span></label></div>
                <div class="toggle-container"><span class="toggle-label">B-Spline Fairing</span><label class="switch"><input type="checkbox" id="layer-spline" checked><span class="slider"></span></label></div>
                <div class="toggle-container"><span class="toggle-label">Control Nodes</span><label class="switch"><input type="checkbox" id="layer-nodes" checked><span class="slider"></span></label></div>
                <div class="toggle-container"><span class="toggle-label">Solid Payload</span><label class="switch"><input type="checkbox" id="layer-payload" checked><span class="slider"></span></label></div>
                <div class="toggle-container"><span class="toggle-label">Constraint Volume</span><label class="switch"><input type="checkbox" id="layer-constraint" checked><span class="slider"></span></label></div>
            </div>
        </div>
        <div style="margin-top: 16px;">
            <div class="section-title">Line Thickness</div>
            <div class="controls-group">
                <div class="slider-group">
                    <div class="slider-label-row"><span>B-Spline Fairing</span><span class="slider-val" id="val-spline-thick">2.5</span></div>
                    <input type="range" class="range-input" id="thick-spline" min="0.5" max="10.0" step="0.5" value="2.5">
                </div>
                <div class="slider-group">
                    <div class="slider-label-row"><span>Solid Payload</span><span class="slider-val" id="val-payload-thick">1.5</span></div>
                    <input type="range" class="range-input" id="thick-payload" min="0.5" max="10.0" step="0.5" value="1.5">
                </div>
                <div class="slider-group">
                    <div class="slider-label-row"><span>Constraint Volume</span><span class="slider-val" id="val-constraint-thick">1.5</span></div>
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
        let scale = 1.0, translate = { x: 0, y: 0 }, isDragging = false, dragStart = { x: 0, y: 0 }, activeField = 'none';
        const COLORS = {
            fluid: '#f8fafc', solid: '#475569', inlet: '#10b981', outlet: '#ef4444',
            payload: '#f87171', payloadStroke: '#dc2626', constraint: '#16a34a',
            spline: '#ec4899', nodes: '#2563eb', centroid: '#d97706'
        };
        if (geometryData.velocity_mag) document.getElementById('btn-field-velocity').style.display = 'block';
        if (geometryData.pressure) document.getElementById('btn-field-pressure').style.display = 'block';
        if (geometryData.temperature) document.getElementById('btn-field-temperature').style.display = 'block';
        const fieldButtons = document.querySelectorAll('.sim-btn');
        fieldButtons.forEach(btn => {
            btn.addEventListener('click', () => {
                fieldButtons.forEach(b => b.classList.remove('active'));
                btn.classList.add('active');
                activeField = btn.getAttribute('data-field');
                draw();
            });
        });
        function resizeCanvas() { canvas.width = container.clientWidth - 40; canvas.height = container.clientHeight - 40; draw(); }
        function resetView() {
            scale = Math.min(canvas.width / nx, canvas.height / ny) * 0.9;
            translate.x = (canvas.width - nx * scale) / 2;
            translate.y = (canvas.height - ny * scale) / 2;
            draw();
        }
        function fitToBoundary() {
            const margin = 5, xIndices = [];
            geometryData.payload_pixels.forEach(p => xIndices.push(p[0]));
            geometryData.constraint_pixels.forEach(p => xIndices.push(p[0]));
            const minX = Math.max(0, Math.min(...xIndices) - margin);
            const maxX = Math.min(nx, Math.max(...xIndices) + margin);
            const widthCells = maxX - minX, heightCells = ny;
            scale = Math.min(canvas.width / widthCells, canvas.height / heightCells) * 0.95;
            translate.x = -minX * scale + (canvas.width - widthCells * scale) / 2;
            translate.y = (canvas.height - heightCells * scale) / 2;
            draw();
        }
        function getMinMax2D(arr) {
            let min = Infinity, max = -Infinity;
            if (!arr) return { min, max };
            for (let r = 0; r < arr.length; r++) {
                for (let c = 0; c < arr[r].length; c++) {
                    let r_mask = Math.max(0, Math.min(geometryData.ny - 1, (geometryData.ny - 2) - r));
                    let c_mask = Math.max(0, Math.min(geometryData.nx - 1, c + 1));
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
            let v = Math.max(0, Math.min(1, (value - min) / (max - min)));
            let r = 0, g = 0, b = 0;
            if (v < 0.25) { g = Math.round(v * 4.0 * 255); b = 255; }
            else if (v < 0.5) { g = 255; b = Math.round((0.5 - v) * 4.0 * 255); }
            else if (v < 0.75) { r = Math.round((v - 0.5) * 4.0 * 255); g = 255; }
            else { r = 255; g = Math.round((1.0 - v) * 4.0 * 255); }
            return `rgb(${r}, ${g}, ${b})`;
        }
        function updateLegend(fieldName, min, max) {
            const labels = { velocity: "Velocity Magnitude (m/s)", pressure: "Pressure (Pa)", temperature: "Temperature (K)" };
            document.getElementById('legend-title').innerText = labels[fieldName] || "";
            document.getElementById('legend-min').innerText = min.toFixed(4);
            document.getElementById('legend-max').innerText = max.toFixed(4);
            document.getElementById('legend-card').style.display = 'block';
        }
        function hideLegend() { document.getElementById('legend-card').style.display = 'none'; }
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
                let fieldData = null, fieldMin = 0, fieldMax = 0;
                if (activeField === 'velocity' && geometryData.velocity_mag) fieldData = geometryData.velocity_mag;
                else if (activeField === 'pressure' && geometryData.pressure) fieldData = geometryData.pressure;
                else if (activeField === 'temperature' && geometryData.temperature) fieldData = geometryData.temperature;
                if (fieldData) {
                    const mm = getMinMax2D(fieldData);
                    fieldMin = mm.min; fieldMax = mm.max;
                    updateLegend(activeField, fieldMin, fieldMax);
                } else { hideLegend(); }
                for (let r = 0; r < ny; r++) {
                    for (let c = 0; c < nx; c++) {
                        const val = geometryData.mask[r][c];
                        if (val === 3) { ctx.fillStyle = COLORS.solid; }
                        else if (fieldData) {
                            let vtk_r = Math.max(0, Math.min(fieldData.length - 1, (fieldData.length - 1) - (r - 1)));
                            let vtk_c = Math.max(0, Math.min(fieldData[vtk_r].length - 1, c - 1));
                            ctx.fillStyle = getJetColor(fieldData[vtk_r][vtk_c], fieldMin, fieldMax);
                        } else {
                            ctx.fillStyle = val === 1 ? COLORS.inlet : (val === 2 ? COLORS.outlet : COLORS.fluid);
                        }
                        ctx.fillRect(c, r, 1.02, 1.02);
                    }
                }
            } else { hideLegend(); }
            if (showGrid) {
                ctx.lineWidth = 0.02; ctx.strokeStyle = 'rgba(15, 23, 42, 0.25)'; ctx.beginPath();
                for (let x = 0; x <= nx; x++) { ctx.moveTo(x, 0); ctx.lineTo(x, ny); }
                for (let y = 0; y <= ny; y++) { ctx.moveTo(0, y); ctx.lineTo(nx, y); }
                ctx.stroke();
            }
            if (showConstraint) {
                ctx.lineWidth = constraintLineWidth * 0.1; ctx.strokeStyle = COLORS.constraint; ctx.setLineDash([0.3, 0.2]); ctx.beginPath();
                geometryData.constraint_pixels.forEach((p, idx) => idx === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1]));
                ctx.closePath(); ctx.stroke(); ctx.setLineDash([]);
            }
            if (showPayload) {
                ctx.lineWidth = payloadLineWidth * 0.1; ctx.strokeStyle = COLORS.payloadStroke; ctx.fillStyle = 'rgba(239, 68, 68, 0.15)'; ctx.beginPath();
                geometryData.payload_pixels.forEach((p, idx) => idx === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1]));
                ctx.closePath(); ctx.fill(); ctx.stroke();
            }
            if (showSpline) {
                ctx.lineWidth = splineLineWidth * 0.1; ctx.strokeStyle = COLORS.spline; ctx.beginPath();
                geometryData.spline_x.forEach((xVal, idx) => idx === 0 ? ctx.moveTo(xVal, geometryData.spline_y[idx]) : ctx.lineTo(xVal, geometryData.spline_y[idx]));
                ctx.stroke();
            }
            if (showNodes) {
                ctx.fillStyle = COLORS.nodes;
                geometryData.nodes_x.forEach((xVal, idx) => { ctx.beginPath(); ctx.arc(xVal, geometryData.nodes_y[idx], 0.45, 0, 2 * Math.PI); ctx.fill(); });
                const cx = geometryData.centroid[0], cy = geometryData.centroid[1];
                ctx.strokeStyle = COLORS.centroid; ctx.lineWidth = 0.18; ctx.beginPath();
                ctx.moveTo(cx - 0.6, cy - 0.6); ctx.lineTo(cx + 0.6, cy + 0.6);
                ctx.moveTo(cx + 0.6, cy - 0.6); ctx.lineTo(cx - 0.6, cy + 0.6);
                ctx.stroke();
            }
        }
        container.addEventListener('mousedown', (e) => { isDragging = true; dragStart.x = e.clientX - translate.x; dragStart.y = e.clientY - translate.y; });
        window.addEventListener('mousemove', (e) => { if (!isDragging) return; translate.x = e.clientX - dragStart.x; translate.y = e.clientY - dragStart.y; draw(); });
        window.addEventListener('mouseup', () => { isDragging = false; });
        container.addEventListener('wheel', (e) => {
            e.preventDefault();
            const rect = canvas.getBoundingClientRect();
            const mouseX = e.clientX - rect.left, mouseY = e.clientY - rect.top;
            const gridX = (mouseX - translate.x) / scale, gridY = (mouseY - translate.y) / scale;
            const newScale = Math.min(Math.max(scale * (e.deltaY < 0 ? 1.15 : 0.85), 0.2), 100);
            translate.x = mouseX - gridX * newScale; translate.y = mouseY - gridY * newScale; scale = newScale; draw();
        }, { passive: false });
        ['layer-cells', 'layer-grid', 'layer-spline', 'layer-nodes', 'layer-payload', 'layer-constraint'].forEach(id => {
            document.getElementById(id).addEventListener('change', draw);
        });
        document.getElementById('thick-spline').value = geometryData.spline_linewidth || 2.5;
        document.getElementById('val-spline-thick').innerText = (geometryData.spline_linewidth || 2.5).toFixed(1);
        document.getElementById('thick-payload').value = geometryData.payload_linewidth || 1.5;
        document.getElementById('val-payload-thick').innerText = (geometryData.payload_linewidth || 1.5).toFixed(1);
        document.getElementById('thick-constraint').value = geometryData.constraint_linewidth || 1.5;
        document.getElementById('val-constraint-thick').innerText = (geometryData.constraint_linewidth || 1.5).toFixed(1);
        ['thick-spline', 'thick-payload', 'thick-constraint'].forEach(id => {
            const input = document.getElementById(id);
            const valLabel = document.getElementById(`val-${id.replace('thick-', '')}-thick`);
            input.addEventListener('input', (e) => { valLabel.innerText = parseFloat(e.target.value).toFixed(1); draw(); });
        });
        document.getElementById('btn-reset').addEventListener('click', resetView);
        document.getElementById('btn-fit').addEventListener('click', fitToBoundary);
        window.addEventListener('resize', resizeCanvas);
        resizeCanvas();
        resetView();
    </script>
</body>
</html>"""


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
    """Generate an interactive HTML/JS viewer for geometry layers and CFD fields."""
    try:
        engine = _build_inmemory_engine(
            payload=payload,
            constraint=constraint,
            radii=result["radii"],
            domain_bounds=domain_bounds,
            num_nodes=num_nodes,
        )

        xlength = float(domain_bounds["xlength"])
        ylength = float(domain_bounds["ylength"])
        imax = int(domain_bounds["imax"])
        jmax = int(domain_bounds["jmax"])

        scale_x = imax / xlength
        scale_y = jmax / ylength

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
            "payload_pixels": (1.0 + payload * [scale_x, scale_y]).tolist(),
            "constraint_pixels": (1.0 + constraint * [scale_x, scale_y]).tolist(),
            "boundary_pixels": (1.0 + boundary * [scale_x, scale_y]).tolist(),
            "mask": result["mask"].tolist(),
            "output_dir": str(output_html_path.parent.resolve()),
            "payload_linewidth": float(payload_linewidth),
            "constraint_linewidth": float(constraint_linewidth),
            "spline_linewidth": float(spline_linewidth),
        }

        vtk_dir = Path(result["vtk_output_dir"])
        vtk_files = sorted(vtk_dir.glob("*.vtk")) if vtk_dir.exists() else []
        if not vtk_files:
            tmp_dir = PROJECT_ROOT / "tmp"
            if tmp_dir.exists():
                vtk_files = sorted(
                    tmp_dir.glob("**/*.vtk"), key=lambda p: p.stat().st_mtime
                )

        if vtk_files:
            latest_vtk = vtk_files[-1]
            vtk_data = parse_vtk_cell_data(latest_vtk)
            if "velocity" in vtk_data:
                vel = vtk_data["velocity"]
                data["velocity_mag"] = np.sqrt(
                    vel[:, :, 0] ** 2 + vel[:, :, 1] ** 2
                ).tolist()
            if "pressure" in vtk_data:
                data["pressure"] = vtk_data["pressure"].tolist()
            if "temperature" in vtk_data:
                data["temperature"] = vtk_data["temperature"].tolist()

        html_content = _INTERACTIVE_HTML_TEMPLATE.replace("__DATA__", json.dumps(data))
        output_html_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_html_path, "w", encoding="utf-8") as f:
            f.write(html_content)
        print(f"[PLOT] Generated interactive HTML viewer: {output_html_path}")

        try:
            import webbrowser

            webbrowser.open(output_html_path.resolve().as_uri())
        except Exception as exc:
            print(f"[WARNING] Could not open browser automatically: {exc}")
    except Exception as exc:
        print(f"[WARNING] Error generating interactive HTML plot: {exc}")
