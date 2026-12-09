#!/usr/bin/env python3
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from matplotlib.animation import FuncAnimation, PillowWriter

from aerodynamic_optimizer.paths import PROJECT_ROOT

# Ensure the output directory exists
OUTPUT_DIR = str(
    PROJECT_ROOT
    / "docs"
    / "architecture"
    / "control_parameters_predictor"
    / "correction_factor_to_radius_range"
    / "visual"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------
# Geometry Settings (Matching the CFD optimizer setup)
# ---------------------------------------------------------
# Centroid is at (0, 0)
# Payload Box: X in [-0.5, 0.5], Y in [-0.4, 0.4]
PAYLOAD_X_MIN, PAYLOAD_X_MAX = -0.5, 0.5
PAYLOAD_Y_MIN, PAYLOAD_Y_MAX = -0.4, 0.4

# Constraint Box: X in [-1.2, 1.2], Y in [-0.9, 0.9]
CONSTRAINT_X_MIN, CONSTRAINT_X_MAX = -1.2, 1.2
CONSTRAINT_Y_MIN, CONSTRAINT_Y_MAX = -0.9, 0.9

# 6 control node angles (equidistantly distributed)
NUM_NODES = 6
ANGLES = np.linspace(0, 2 * np.pi, NUM_NODES, endpoint=False)

def get_ray_box_intersection(angle, x_min, x_max, y_min, y_max):
    """Calculates the positive ray-box intersection distance from (0,0)."""
    cos_theta = np.cos(angle)
    sin_theta = np.sin(angle)
    
    t_candidates = []
    
    # Check vertical boundary walls
    if abs(cos_theta) > 1e-9:
        t1 = x_max / cos_theta
        t2 = x_min / cos_theta
        if t1 > 0: t_candidates.append(t1)
        if t2 > 0: t_candidates.append(t2)
            
    # Check horizontal boundary walls
    if abs(sin_theta) > 1e-9:
        t3 = y_max / sin_theta
        t4 = y_min / sin_theta
        if t3 > 0: t_candidates.append(t3)
        if t4 > 0: t_candidates.append(t4)
            
    return min(t_candidates)

# Compute r_min and r_max for all 6 angles
R_MIN = np.array([get_ray_box_intersection(a, PAYLOAD_X_MIN, PAYLOAD_X_MAX, PAYLOAD_Y_MIN, PAYLOAD_Y_MAX) for a in ANGLES])
R_MAX = np.array([get_ray_box_intersection(a, CONSTRAINT_X_MIN, CONSTRAINT_X_MAX, CONSTRAINT_Y_MIN, CONSTRAINT_Y_MAX) for a in ANGLES])

def get_fairing_points(factors):
    """Computes (x, y) coordinates for the fairing nodes given factors in [0, 1]."""
    radii = R_MIN + factors * (R_MAX - R_MIN)
    x = radii * np.cos(ANGLES)
    y = radii * np.sin(ANGLES)
    # Close the loop for plotting
    x_closed = np.append(x, x[0])
    y_closed = np.append(y, y[0])
    return x, y, x_closed, y_closed

# ---------------------------------------------------------
# Helper to draw the static diagram (Dark/Light mode)
# ---------------------------------------------------------
def draw_static_diagram(dark_mode=True):
    # Visual Palette
    if dark_mode:
        bg_color = "#0f172a"      # Slate 900
        card_bg = "#1e293b"       # Slate 800
        text_color = "#f8fafc"    # Slate 50
        grid_color = "#334155"    # Slate 700
        payload_face = "#ef4444"  # Translucent Red
        payload_edge = "#f87171"
        constraint_face = "#3b82f6"  # Translucent Blue
        constraint_edge = "#60a5fa"
        ray_color = "#64748b"
        fairing_color = "#10b981" # Emerald Green
        fairing_glow = "#34d399"
        math_box_bg = "#1e293b"
    else:
        bg_color = "#ffffff"
        card_bg = "#f1f5f9"
        text_color = "#0f172a"
        grid_color = "#e2e8f0"
        payload_face = "#ef4444"
        payload_edge = "#dc2626"
        constraint_face = "#3b82f6"
        constraint_edge = "#2563eb"
        ray_color = "#94a3b8"
        fairing_color = "#059669"
        fairing_glow = "#10b981"
        math_box_bg = "#f1f5f9"

    fig, ax = plt.subplots(figsize=(10, 8.5), dpi=300)
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)

    # 1. Draw grid lines
    ax.grid(True, color=grid_color, linestyle="--", alpha=0.5, zorder=0)

    # 2. Draw Constraint Volume (r_max outer bound)
    constraint_patch = Rectangle(
        (CONSTRAINT_X_MIN, CONSTRAINT_Y_MIN),
        CONSTRAINT_X_MAX - CONSTRAINT_X_MIN,
        CONSTRAINT_Y_MAX - CONSTRAINT_Y_MIN,
        facecolor=constraint_face,
        edgecolor=constraint_edge,
        linewidth=2.5,
        linestyle="--",
        alpha=0.15 if dark_mode else 0.1,
        label="Constraint Bounding Box (r_max)",
        zorder=1
    )
    ax.add_patch(constraint_patch)
    # Add border line manually for glow or high visibility
    ax.plot(
        [CONSTRAINT_X_MIN, CONSTRAINT_X_MAX, CONSTRAINT_X_MAX, CONSTRAINT_X_MIN, CONSTRAINT_X_MIN],
        [CONSTRAINT_Y_MIN, CONSTRAINT_Y_MIN, CONSTRAINT_Y_MAX, CONSTRAINT_Y_MAX, CONSTRAINT_Y_MIN],
        color=constraint_edge, linestyle="--", linewidth=2, zorder=2
    )

    # 3. Draw Payload Box (r_min solid bound)
    payload_patch = Rectangle(
        (PAYLOAD_X_MIN, PAYLOAD_Y_MIN),
        PAYLOAD_X_MAX - PAYLOAD_X_MIN,
        PAYLOAD_Y_MAX - PAYLOAD_Y_MIN,
        facecolor=payload_face,
        edgecolor=payload_edge,
        linewidth=2.5,
        alpha=0.25 if dark_mode else 0.2,
        label="Solid Payload Box (r_min)",
        zorder=3
    )
    ax.add_patch(payload_patch)
    ax.plot(
        [PAYLOAD_X_MIN, PAYLOAD_X_MAX, PAYLOAD_X_MAX, PAYLOAD_X_MIN, PAYLOAD_X_MIN],
        [PAYLOAD_Y_MIN, PAYLOAD_Y_MIN, PAYLOAD_Y_MAX, PAYLOAD_Y_MAX, PAYLOAD_Y_MIN],
        color=payload_edge, linewidth=2, zorder=4
    )

    # 4. Draw Centroid
    ax.scatter([0], [0], color=text_color, s=120, edgecolors=bg_color, linewidth=2, zorder=10, label="Centroid (0,0)")
    # Draw simple crosshair
    ax.axhline(0, color=ray_color, linestyle=":", alpha=0.3, zorder=1)
    ax.axvline(0, color=ray_color, linestyle=":", alpha=0.3, zorder=1)

    # 5. Draw Rays & Nodes
    # Use preset correction factors to define a nice shape (aerodynamic curve)
    # Front-facing nodes (right side: index 0 is 0 deg, index 1 is 60 deg, index 5 is 300 deg)
    # Let's create a beautiful teardrop shape
    # Factors f_i for angles [0, 60, 120, 180, 240, 300] deg
    factors = np.array([0.75, 0.45, 0.20, 0.15, 0.20, 0.45])
    x_nodes, y_nodes, x_fairing, y_fairing = get_fairing_points(factors)

    # Draw rays
    for i, angle in enumerate(ANGLES):
        # Ray line from centroid to constraint boundary
        ax.plot([0, R_MAX[i]*np.cos(angle)], [0, R_MAX[i]*np.sin(angle)], color=ray_color, linestyle=":", alpha=0.6, zorder=2)
        
        # Draw min and max boundary intersection dots
        ax.scatter([R_MIN[i]*np.cos(angle)], [R_MIN[i]*np.sin(angle)], color=payload_edge, s=40, zorder=6, edgecolors=bg_color)
        ax.scatter([R_MAX[i]*np.cos(angle)], [R_MAX[i]*np.sin(angle)], color=constraint_edge, s=40, zorder=6, edgecolors=bg_color)

    # 6. Draw Fairing Shape (connecting r_i points)
    # Plot the line with a bit of glow (thicker semi-transparent line behind)
    ax.plot(x_fairing, y_fairing, color=fairing_glow, linewidth=6, alpha=0.3, zorder=7)
    ax.plot(x_fairing, y_fairing, color=fairing_color, linewidth=3, zorder=8, label="Generated Fairing (r_i)")
    
    # Plot the predicted nodes (r_i points)
    ax.scatter(x_nodes, y_nodes, color=fairing_glow, s=90, zorder=9, edgecolors=bg_color, linewidth=1.5, label="Predicted Node")

    # 7. Highlight detail on ONE specific ray (e.g., angle = 60 degrees, index 1)
    idx = 1
    ang = ANGLES[idx]
    rmin_p = np.array([R_MIN[idx]*np.cos(ang), R_MIN[idx]*np.sin(ang)])
    rmax_p = np.array([R_MAX[idx]*np.cos(ang), R_MAX[idx]*np.sin(ang)])
    r_p = np.array([x_nodes[idx], y_nodes[idx]])
    
    # Draw thicker highlighted line segment for the active range
    ax.plot([rmin_p[0], rmax_p[0]], [rmin_p[1], rmax_p[1]], color="#fbbf24", linewidth=3.5, zorder=5, label="Active Range [r_min, r_max]")
    
    # Annotations & Callouts
    arrow_props = dict(arrowstyle="->", color=text_color, lw=1.2)
    bbox_props = dict(boxstyle="round,pad=0.4", fc=math_box_bg, ec=grid_color, lw=1, alpha=0.95)
    
    # Payload bound callout (r_min)
    ax.annotate(
        r"$r_{min,i}$" + "\n(Payload Limit)",
        xy=rmin_p,
        xytext=rmin_p + np.array([-0.25, 0.15]),
        color=payload_edge,
        fontweight="bold",
        fontsize=10,
        ha="center",
        bbox=bbox_props,
        arrowprops=dict(arrowstyle="->", color=payload_edge, lw=1.2),
        zorder=12
    )

    # Constraint bound callout (r_max)
    ax.annotate(
        r"$r_{max,i}$" + "\n(Max Constraint)",
        xy=rmax_p,
        xytext=rmax_p + np.array([0.25, 0.2]),
        color=constraint_edge,
        fontweight="bold",
        fontsize=10,
        ha="center",
        bbox=bbox_props,
        arrowprops=dict(arrowstyle="->", color=constraint_edge, lw=1.2),
        zorder=12
    )

    # Predicted node callout (r_i = r_min + f_i * (r_max - r_min))
    math_expr = (
        r"$\mathbf{r_i = r_{min,i} + f_i \times (r_{max,i} - r_{min,i})}$" + "\n" +
        f"GNN Output: $f_i = {factors[idx]:.2f}$"
    )
    ax.annotate(
        math_expr,
        xy=r_p,
        xytext=r_p + np.array([0.45, -0.22]),
        color=fairing_color,
        fontweight="bold",
        fontsize=11,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.5", fc=math_box_bg, ec=fairing_color, lw=1.5, alpha=0.98),
        arrowprops=dict(arrowstyle="-|>", color=fairing_color, lw=1.5, mutation_scale=15),
        zorder=12
    )

    # Label the angles on other nodes
    for i, angle in enumerate(ANGLES):
        deg = int(np.degrees(angle))
        # Place angle text slightly outside r_max
        tx = (R_MAX[i] + 0.12) * np.cos(angle)
        ty = (R_MAX[i] + 0.12) * np.sin(angle)
        # Adjust alignment
        ha = "left" if np.cos(angle) >= 0 else "right"
        va = "bottom" if np.sin(angle) >= 0 else "top"
        if abs(np.cos(angle)) < 0.1: ha = "center"
        
        ax.text(tx, ty, f"{deg}°", color=ray_color, fontsize=10, ha=ha, va=va, fontweight="semibold")

    # Title & Text Block
    ax.set_title("Correction Factor Mapping to Radius Range", color=text_color, fontsize=16, fontweight="bold", pad=20)
    
    # Equation display card at bottom-left
    eq_text = (
        "Correction Logic:\n"
        "1. Predict factor $f_i \\in [0, 1]$ using GNN (Sigmoid Output)\n"
        "2. Compute intersection radii: $r_{min,i}$ (payload) & $r_{max,i}$ (constraint)\n"
        "3. Map: $r_i = r_{min,i} + f_i \\times (r_{max,i} - r_{min,i})$\n"
        "★ Guaranteed Collision-Free & Bounds-Compliant!"
    )
    
    fig.text(
        0.15, 0.15, eq_text,
        color=text_color,
        fontsize=10.5,
        fontfamily="sans-serif",
        linespacing=1.4,
        bbox=dict(boxstyle="round,pad=0.8", fc=math_box_bg, ec=grid_color, lw=1, alpha=0.9)
    )

    # Adjust axis limits and clean up
    ax.set_xlim(-1.5, 1.7)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect("equal")
    
    # Remove spines
    for spine in ["top", "right", "left", "bottom"]:
        ax.spines[spine].set_visible(False)
    
    ax.tick_params(colors=ray_color, labelsize=9)
    leg = ax.legend(loc="upper right", facecolor=math_box_bg, edgecolor=grid_color, framealpha=0.9, fontsize=9.5)
    for text in leg.get_texts():
        text.set_color(text_color)
    
    plt.tight_layout()
    
    suffix = "dark" if dark_mode else "light"
    fig.savefig(os.path.join(OUTPUT_DIR, f"correction_concept_{suffix}.png"), facecolor=bg_color, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved static diagram: correction_concept_{suffix}.png")

# ---------------------------------------------------------
# Generate Animated GIF Showing Morphing
# ---------------------------------------------------------
def generate_morphing_animation():
    bg_color = "#0f172a"      # Slate 900
    card_bg = "#1e293b"       # Slate 800
    text_color = "#f8fafc"    # Slate 50
    grid_color = "#334155"    # Slate 700
    payload_face = "#ef4444"  # Translucent Red
    payload_edge = "#f87171"
    constraint_face = "#3b82f6"  # Translucent Blue
    constraint_edge = "#60a5fa"
    ray_color = "#64748b"
    fairing_color = "#10b981" # Emerald Green
    fairing_glow = "#34d399"

    fig, ax = plt.subplots(figsize=(8, 7.5), dpi=150)
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)

    # Set up axis properties
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect("equal")
    for spine in ["top", "right", "left", "bottom"]:
        ax.spines[spine].set_visible(False)
    ax.grid(True, color=grid_color, linestyle="--", alpha=0.4, zorder=0)
    ax.tick_params(colors=ray_color, labelsize=9)

    # 1. Draw static bounds
    # Constraint Box
    constraint_patch = Rectangle(
        (CONSTRAINT_X_MIN, CONSTRAINT_Y_MIN),
        CONSTRAINT_X_MAX - CONSTRAINT_X_MIN,
        CONSTRAINT_Y_MAX - CONSTRAINT_Y_MIN,
        facecolor=constraint_face, edgecolor=constraint_edge,
        linewidth=2, linestyle="--", alpha=0.1, zorder=1
    )
    ax.add_patch(constraint_patch)
    ax.plot(
        [CONSTRAINT_X_MIN, CONSTRAINT_X_MAX, CONSTRAINT_X_MAX, CONSTRAINT_X_MIN, CONSTRAINT_X_MIN],
        [CONSTRAINT_Y_MIN, CONSTRAINT_Y_MIN, CONSTRAINT_Y_MAX, CONSTRAINT_Y_MAX, CONSTRAINT_Y_MIN],
        color=constraint_edge, linestyle="--", linewidth=1.5, zorder=2
    )

    # Payload Box
    payload_patch = Rectangle(
        (PAYLOAD_X_MIN, PAYLOAD_Y_MIN),
        PAYLOAD_X_MAX - PAYLOAD_X_MIN,
        PAYLOAD_Y_MAX - PAYLOAD_Y_MIN,
        facecolor=payload_face, edgecolor=payload_edge,
        linewidth=2, alpha=0.2, zorder=3
    )
    ax.add_patch(payload_patch)
    ax.plot(
        [PAYLOAD_X_MIN, PAYLOAD_X_MAX, PAYLOAD_X_MAX, PAYLOAD_X_MIN, PAYLOAD_X_MIN],
        [PAYLOAD_Y_MIN, PAYLOAD_Y_MIN, PAYLOAD_Y_MAX, PAYLOAD_Y_MAX, PAYLOAD_Y_MIN],
        color=payload_edge, linewidth=1.5, zorder=4
    )

    # Centroid
    ax.scatter([0], [0], color=text_color, s=80, edgecolors=bg_color, linewidth=1.5, zorder=10)
    
    # Ray line drawings
    for i, angle in enumerate(ANGLES):
        ax.plot([0, R_MAX[i]*np.cos(angle)], [0, R_MAX[i]*np.sin(angle)], color=ray_color, linestyle=":", alpha=0.5, zorder=2)
        ax.scatter([R_MIN[i]*np.cos(angle)], [R_MIN[i]*np.sin(angle)], color=payload_edge, s=25, zorder=6, edgecolors=bg_color)
        ax.scatter([R_MAX[i]*np.cos(angle)], [R_MAX[i]*np.sin(angle)], color=constraint_edge, s=25, zorder=6, edgecolors=bg_color)

    # Dynamic elements to update in animation
    glow_line, = ax.plot([], [], color=fairing_glow, linewidth=6, alpha=0.3, zorder=7)
    main_line, = ax.plot([], [], color=fairing_color, linewidth=3, zorder=8)
    nodes_scatter = ax.scatter([], [], color=fairing_glow, s=70, zorder=9, edgecolors=bg_color, linewidth=1)
    
    title_text = ax.text(0, 1.05, "", color=text_color, fontsize=12, fontweight="bold", ha="center")
    info_text = ax.text(-1.4, -1.05, "", color=text_color, fontsize=9.5, fontfamily="monospace",
                        bbox=dict(boxstyle="round,pad=0.5", fc=card_bg, ec=grid_color, lw=1, alpha=0.9))

    # Define frames: smoothly morph through different states
    # State 0: f_i = 0.0 (Fits payload perfectly)
    # State 1: f_i = 0.5 (Midpoint)
    # State 2: f_i = 1.0 (Fits constraint limits perfectly)
    # State 3: Beautiful teardrop (Aerodynamic optimized shape)
    # State 4: Waves (Dynamic fluctuations)
    
    num_frames = 120
    t = np.linspace(0, 4 * np.pi, num_frames)
    
    def update(frame):
        # Compute smooth factors for current frame
        ti = t[frame]
        
        # We divide the timeline into 4 phases:
        # Phase 1 (0 to 30): Morph from Payload (f=0) to Constraint (f=1)
        # Phase 2 (30 to 60): Morph from Constraint (f=1) to Midpoint (f=0.5)
        # Phase 3 (60 to 90): Morph from Midpoint to Optimised teardrop
        # Phase 4 (90 to 120): Wave oscillation showing continuous bounds safety
        
        if frame < 30:
            # f goes from 0.0 to 1.0
            p = frame / 30.0
            factors = np.full(NUM_NODES, p)
            desc = f"Scaling Shape: f_i = {p:.2f} (Uniform)\nAll nodes expanding outwards"
        elif frame < 60:
            # f goes from 1.0 to 0.5
            p = (frame - 30) / 30.0
            factors = np.full(NUM_NODES, 1.0 - 0.5 * p)
            desc = f"Scaling Shape: f_i = {1.0 - 0.5*p:.2f} (Uniform)\nAll nodes shrinking inwards"
        elif frame < 90:
            # f morphs from 0.5 to target teardrop: [0.75, 0.45, 0.20, 0.15, 0.20, 0.45]
            p = (frame - 60) / 30.0
            target = np.array([0.75, 0.45, 0.20, 0.15, 0.20, 0.45])
            factors = 0.5 + p * (target - 0.5)
            desc = f"GNN Optimization:\nCustom Aerodynamic Factors f_i\nf = [{', '.join(f'{f:.2f}' for f in factors)}]"
        else:
            # Wave oscillations around teardrop
            p = (frame - 90) / 30.0
            target = np.array([0.75, 0.45, 0.20, 0.15, 0.20, 0.45])
            # Add out-of-phase sine wave to factors
            wave = 0.15 * np.sin(2 * np.pi * p + np.arange(NUM_NODES) * (2*np.pi/NUM_NODES))
            factors = np.clip(target + wave, 0.0, 1.0)
            desc = f"Continuous Mutating Search (CMA-ES):\nFactors perturbed but bounded in [0, 1]\nf = [{', '.join(f'{f:.2f}' for f in factors)}]"

        x_n, y_n, x_f, y_f = get_fairing_points(factors)
        
        glow_line.set_data(x_f, y_f)
        main_line.set_data(x_f, y_f)
        nodes_scatter.set_offsets(np.column_stack((x_n, y_n)))
        
        title_text.set_text("Correction Factor Logic - Shape Generation")
        info_text.set_text(desc + "\n★ Bounds strictly respected at all times!")
        
        return glow_line, main_line, nodes_scatter, title_text, info_text

    anim = FuncAnimation(fig, update, frames=num_frames, blit=True)
    writer = PillowWriter(fps=15)
    gif_path = os.path.join(OUTPUT_DIR, "correction_concept.gif")
    anim.save(gif_path, writer=writer)
    plt.close(fig)
    print(f"Saved animated GIF: correction_concept.gif")

if __name__ == "__main__":
    draw_static_diagram(dark_mode=True)
    draw_static_diagram(dark_mode=False)
    generate_morphing_animation()
