"""Small end-to-end runner for the OptimizationOrchestrator.

Run from the repository root:

    python tests/orchestrator/test_orchestrator_integration.py \
  --mode both \
  --generations 2 \
  --popsize 2 \
  --study-dir studies/weight_study_m2_test1

This uses real CMA-ES, geometry generation, Fluidchen simulations, VTK
parsing, and drag evaluation. Keep the defaults small: one generation and
two candidates.
"""
import argparse
import csv
import shutil
from pathlib import Path

import numpy as np
import torch

from aerodynamic_optimizer.control_parameters_predictor import ControlParametersPredictor
from aerodynamic_optimizer.geometry_engine import GeometryEngine
from aerodynamic_optimizer.orchestrator import OptimizationOrchestrator, RichTUIPrinter
from aerodynamic_optimizer.paths import (
    DEFAULT_DAT_TEMPLATE,
    DEFAULT_WORKSPACE_DIR,
    FLUIDCHEN_BUILD_DIR,
    FLUIDCHEN_SOURCE_DIR,
    PROJECT_ROOT,
    STUDIES_DIR,
)
from aerodynamic_optimizer.physics_coefficient_engine import PhysicsCoefficientEngine
from aerodynamic_optimizer.simulation_engine import (
    FluidchenSolver,
    LocalWorkspaceManager,
    SimulationEngine,
)
from aerodynamic_optimizer.weights_optimizer import CMAESOptimizer

SCRIPT_DIR = Path(__file__).resolve().parent


DOMAIN_BOUNDS = {
    "xlength": 10.0,
    "ylength": 2.0,
    "imax": 100,
    "jmax": 20,
}

BOUNDARY = np.array(
    [[0.0, 2.0], [10.0, 2.0], [10.0, 0.0], [0.0, 0.0]],
    dtype=float,
)

CASES = [
    {
        "id": 0,
        "name": "large_square",
        "payload": np.array(
            [[2.4, 1.5], [3.6, 1.5], [3.6, 0.5], [2.4, 0.5]],
            dtype=float,
        ),
        "constraint": np.array(
            [[1.0, 1.8], [6.0, 1.8], [6.0, 0.2], [1.0, 0.2]],
            dtype=float,
        ),
        "boundary": BOUNDARY,
    },
    {
        "id": 1,
        "name": "wide_rectangle",
        "payload": np.array(
            [[2.1, 1.35], [4.1, 1.35], [4.1, 0.65], [2.1, 0.65]],
            dtype=float,
        ),
        "constraint": np.array(
            [[0.8, 1.85], [6.8, 1.85], [6.8, 0.15], [0.8, 0.15]],
            dtype=float,
        ),
        "boundary": BOUNDARY,
    },
]

TRAINING_DATASET = [
    (case["payload"], case["constraint"], case["boundary"])
    for case in CASES
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("train", "infer", "both"),
        default="both",
    )
    parser.add_argument("--generations", type=int, default=2)
    parser.add_argument("--popsize", type=int, default=2)
    parser.add_argument("--sigma0", type=float, default=0.2)
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument(
        "--study-dir",
        type=Path,
        default=STUDIES_DIR / "weight_study_m2",
    )
    parser.add_argument(
        "--workspace-dir",
        type=Path,
        default=DEFAULT_WORKSPACE_DIR,
    )
    parser.add_argument(
        "--dat-template",
        type=Path,
        default=DEFAULT_DAT_TEMPLATE,
    )
    parser.add_argument(
        "--fluidchen-source-dir",
        type=Path,
        default=FLUIDCHEN_SOURCE_DIR,
    )
    parser.add_argument(
        "--fluidchen-build-dir",
        type=Path,
        default=FLUIDCHEN_BUILD_DIR,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SCRIPT_DIR / "test_results" / "m2",
    )
    return parser.parse_args()


def initialize_output_radius(predictor, radius=12.0):
    """Use visible grid-scale radii for a fresh smoke-test model."""
    linear_layers = [
        layer
        for layer in predictor.mlp_layers
        if isinstance(layer, torch.nn.Linear)
    ]
    with torch.no_grad():
        linear_layers[-1].bias.fill_(radius)


def predict(predictor, case, epoch):
    return predictor.predictedValues(
        geometryID=case["id"],
        payload_coords=case["payload"],
        constraint_coords=case["constraint"],
        boundary_coords=case["boundary"],
        epoch=epoch,
    )


def make_geometry(orchestrator, case, radii, prefix, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    geometry_pgm = output_dir / f"{prefix}_geometry.pgm"
    engine = GeometryEngine(
        case["payload"],
        case["constraint"],
        num_nodes=6,
        domain_bounds=orchestrator.domain_bounds,
    )
    mask = engine.generate_geometry(radii, str(geometry_pgm))
    return engine, mask


def crop_to_solid(axis, mask, margin=4):
    rows, cols = np.where(mask == 3)
    interior = (
        (rows > 0)
        & (rows < mask.shape[0] - 1)
        & (cols > 0)
        & (cols < mask.shape[1] - 1)
    )
    rows, cols = rows[interior], cols[interior]
    axis.set_xlim(cols.min() - margin, cols.max() + margin)
    axis.set_ylim(rows.max() + margin, rows.min() - margin)


def plot_case(orchestrator, case, initial_radii, final_radii, output_root):
    import matplotlib.colors as colors
    import matplotlib.pyplot as plt

    case_dir = output_root / f"geometry_{case['id']}_{case['name']}"
    initial_engine, initial_mask = make_geometry(
        orchestrator,
        case,
        initial_radii,
        "initial",
        case_dir,
    )
    final_engine, final_mask = make_geometry(
        orchestrator,
        case,
        final_radii,
        "final",
        case_dir,
    )

    figure, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for axis, title, zoom in (
        (axes[0], "Full tunnel", False),
        (axes[1], "Design-region zoom", True),
    ):
        for label, coords, color, style in (
            ("Tunnel", case["boundary"], "black", "-"),
            ("Constraint", case["constraint"], "green", "--"),
            ("Payload", case["payload"], "red", "-"),
        ):
            closed = np.vstack([coords, coords[0]])
            axis.plot(
                closed[:, 0],
                closed[:, 1],
                color=color,
                linestyle=style,
                marker="o",
                label=label,
            )
        if zoom:
            x, y = case["constraint"][:, 0], case["constraint"][:, 1]
            axis.set_xlim(x.min() - 0.2, x.max() + 0.2)
            axis.set_ylim(y.min() - 0.1, y.max() + 0.1)
        axis.set_aspect("equal")
        axis.grid(alpha=0.25)
        axis.set_xlabel("x [m]")
        axis.set_ylabel("y [m]")
        axis.set_title(title)
    axes[0].legend()
    figure.suptitle(f"Input geometry {case['id']}: {case['name']}")
    figure.tight_layout()
    figure.savefig(case_dir / "input_geometry.png", dpi=180)
    plt.close(figure)

    cmap = colors.ListedColormap(
        ["white", "deepskyblue", "mediumseagreen", "dimgray"]
    )
    norm = colors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
    figure, axes = plt.subplots(2, 1, figsize=(11, 8))
    for axis, title, engine, mask, radii in (
        (axes[0], "Before training", initial_engine, initial_mask, initial_radii),
        (axes[1], "After training", final_engine, final_mask, final_radii),
    ):
        axis.imshow(mask, cmap=cmap, norm=norm, origin="upper")
        axis.scatter(
            engine.last_x_coords[:-1],
            engine.last_y_coords[:-1],
            color="blue",
            label="Nodes",
            zorder=4,
        )
        axis.plot(
            engine.last_x_spline,
            engine.last_y_spline,
            color="magenta",
            label="Spline",
        )
        crop_to_solid(axis, mask)
        axis.set_title(f"{title}: radii={np.round(radii, 2).tolist()}")
        axis.legend()
    figure.tight_layout()
    figure.savefig(case_dir / "initial_vs_final.png", dpi=180)
    plt.close(figure)


def save_metrics(history, weight_snapshots, output_dir):
    import matplotlib.pyplot as plt

    with (output_dir / "training_metrics.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    generations = [row["generation"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(
        generations,
        [row["best_cd"] for row in history],
        "o-",
        label="Best",
    )
    axes[0].plot(
        generations,
        [row["mean_cd"] for row in history],
        "o-",
        label="Mean",
    )
    axes[0].plot(
        generations,
        [row["worst_cd"] for row in history],
        "o-",
        label="Worst",
    )
    axes[0].set_title("Fitness averaged over M=2")
    axes[0].set_xlabel("Generation")
    axes[0].set_ylabel("Cd (lower is better)")
    axes[0].set_xticks(generations)
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    initial = weight_snapshots[0]
    axes[1].plot(
        range(len(weight_snapshots)),
        [
            np.linalg.norm(weights - initial)
            for weights in weight_snapshots
        ],
        "o-",
    )
    axes[1].set_xticks(
        range(len(weight_snapshots)),
        ["initial"] + [f"gen {i}" for i in generations],
        rotation=25,
    )
    axes[1].set_title("Best network-weight movement")
    axes[1].set_ylabel("L2 distance from initial weights")
    axes[1].grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_dir / "training_metrics_and_weights.png", dpi=180)
    plt.close(figure)

    np.save(
        output_dir / "best_weights_by_generation.npy",
        np.stack(weight_snapshots),
    )


def save_inference_plot(result, case, output_dir):
    import matplotlib.colors as colors
    import matplotlib.pyplot as plt

    case_dir = output_dir / f"geometry_{case['id']}_{case['name']}"
    cmap = colors.ListedColormap(
        ["white", "deepskyblue", "mediumseagreen", "dimgray"]
    )
    norm = colors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
    figure, axis = plt.subplots(figsize=(9, 4))
    axis.imshow(result["mask"], cmap=cmap, norm=norm, origin="upper")
    crop_to_solid(axis, result["mask"])
    axis.set_title(
        f"Final geometry {case['id']}: Cd={result['drag_coefficient']:.6g}"
    )
    figure.tight_layout()
    figure.savefig(case_dir / "inference_result.png", dpi=180)
    plt.close(figure)


def main():
    args = parse_args()
    checkpoint = args.study_dir / "weights" / "best_weights.pt"
    checkpoint_existed = checkpoint.exists()
    if args.mode == "infer" and not checkpoint_existed:
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    args.study_dir.mkdir(parents=True, exist_ok=True)
    args.workspace_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Copy template dat to the simulation folder so it can be dynamically discovered
    import shutil
    simulation_dir = args.study_dir / "simulation"
    simulation_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.dat_template, simulation_dir / args.dat_template.name)

    # 1. Instantiate the Brain (GNN)
    predictor = ControlParametersPredictor(
        weights_path=str(args.study_dir),
        mode="learning",
    )
    
    # 2. Initialize the Optimizer
    optimizer = CMAESOptimizer(
        predictor_model=predictor,
        sigma0=args.sigma0,
        popsize=args.popsize,
        penalty_score=100.0,
        seed=42,
    )
    
    # 3. Initialize the Runner (Simulation Engine)
    solver = FluidchenSolver(
        build_path=args.fluidchen_build_dir, 
        source_path=args.fluidchen_source_dir
    )
    workspace_mgr = LocalWorkspaceManager(sync_filename="sync_status.json")
    progress_printer = RichTUIPrinter(None)
    simulation_engine = SimulationEngine(
        solver=solver, 
        workspace_manager=workspace_mgr,
        progress_printer=progress_printer,
        base_path=args.workspace_dir,
        max_workers=args.max_workers
    )
    
    # 4. Initialize the Grader (Physics Coefficient Engine)
    physics_engine = PhysicsCoefficientEngine(solver=solver)

    orchestrator = OptimizationOrchestrator(
        study_dir=str(args.study_dir),
        training_dataset=TRAINING_DATASET,
        predictor=predictor,
        simulation_engine=simulation_engine,
        physics_engine=physics_engine,
        optimizer=optimizer,
        num_nodes=6,
        seed=42,
    )

    history = []
    weight_snapshots = []
    initial_radii = {}
    final_radii = {}

    if args.mode in {"train", "both"}:
        if checkpoint_existed:
            print("[WARNING] Continuing from an existing checkpoint.")
        else:
            initialize_output_radius(orchestrator.predictor)

        initial_weights = orchestrator.predictor.get_weights_vector().copy()
        weight_snapshots.append(initial_weights)
        for case in CASES:
            initial_radii[case["id"]] = predict(
                orchestrator.predictor,
                case,
                epoch=0,
            )

        original_evaluate = orchestrator._evaluate_batch_callback

        def tracked_evaluate(population, epoch=0):
            scores = original_evaluate(population, epoch)
            scores = np.asarray(scores, dtype=float)
            best_index = int(np.argmin(scores))
            best_weights = np.asarray(population[best_index]).copy()
            weight_snapshots.append(best_weights)
            history.append(
                {
                    "generation": len(history) + 1,
                    "best_cd": float(np.min(scores)),
                    "mean_cd": float(np.mean(scores)),
                    "worst_cd": float(np.max(scores)),
                    "std_cd": float(np.std(scores)),
                    "best_candidate": best_index,
                    "weight_change": float(
                        np.linalg.norm(best_weights - initial_weights)
                    ),
                }
            )
            return scores.tolist()

        orchestrator._evaluate_batch_callback = tracked_evaluate
        best_weights = orchestrator.train(
            max_generations=args.generations,
            popsize=args.popsize,
            sigma0=args.sigma0,
        )
        orchestrator.predictor.set_weights_vector(best_weights)

        for case in CASES:
            final_radii[case["id"]] = predict(
                orchestrator.predictor,
                case,
                epoch=args.generations + 1,
            )
            plot_case(
                orchestrator,
                case,
                initial_radii[case["id"]],
                final_radii[case["id"]],
                args.output_dir,
            )
        save_metrics(history, weight_snapshots, args.output_dir)

    inference_summary = []
    if args.mode in {"infer", "both"}:
        for case in CASES:
            case_dir = (
                args.output_dir
                / f"geometry_{case['id']}_{case['name']}"
            )
            case_dir.mkdir(parents=True, exist_ok=True)
            result = orchestrator.infer(
                unseen_payload_coords=case["payload"],
                unseen_constraint_coords=case["constraint"],
                unseen_boundary_coords=case["boundary"],
                output_pgm_path=str(case_dir / "predicted_fairing.pgm"),
                weights_path=str(args.study_dir),
            )
            save_inference_plot(result, case, args.output_dir)
            inference_summary.append(
                {
                    "geometry": case["name"],
                    "cd": result["drag_coefficient"],
                    "status": result["simulation_status"],
                }
            )

            inference_run = (
                args.workspace_dir / "inference" / "run_0"
            )
            for filename in ("fluidchen.dat", "geometry.pgm"):
                source = inference_run / filename
                if source.exists():
                    shutil.copy2(
                        source,
                        case_dir / f"inference_{filename}",
                    )

    report = [
        "Small OptimizationOrchestrator M=2 integration test",
        f"M: {len(TRAINING_DATASET)}",
        f"geometries: {[case['name'] for case in CASES]}",
        f"generations: {args.generations}",
        f"population: {args.popsize}",
        f"simulations_per_generation: {len(CASES) * args.popsize}",
        f"checkpoint_existed_before_run: {checkpoint_existed}",
        f"training_metrics: {history or 'not run'}",
        f"inference: {inference_summary or 'not run'}",
    ]
    (args.output_dir / "run_report.txt").write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )
    print(f"Results saved in: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
