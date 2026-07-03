"""
Integration test for OptimizationOrchestrator using a real
ChannelWithObstacle_C1-style geometry.

HOW TO RUN THIS TEST:
    python -m pytest tests/orchestrator/test_orchestrator.py -v -s

"""

import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as patches

from src.aerodynamic_optimizer.orchestrator import OptimizationOrchestrator, RichTUIPrinter
from src.aerodynamic_optimizer.geometry_engine.GeometryEngine import GeometryEngine
from src.aerodynamic_optimizer.control_parameters_predictor.ControlParametersPredictor import ControlParametersPredictor
from src.aerodynamic_optimizer.simulation_engine.SimulationEngine import (
    FluidchenSolver,
    LocalWorkspaceManager,
    SimulationEngine,
)
from src.aerodynamic_optimizer.physics_coefficient_engine.PhysicsCoefficientEngine import (
    PhysicsCoefficientEngine,
    CustomASCIIParser,
    DragCoefficientEvaluator,
)
from src.aerodynamic_optimizer.weights_optimizer.cmaes_loop import CMAESOptimizer


# ---------------------------------------------------------------------------
# ChannelWithObstacle_C1 reference geometry (physical units, metres)
# ---------------------------------------------------------------------------
# Matches the real ChannelWithObstacle.dat convention: xlength=10, ylength=2,
# imax=100, jmax=20 -> PGM grid is (imax+2) x (jmax+2) = 102 x 22.
DOMAIN_BOUNDS = {"xlength": 10.0, "ylength": 2.0, "imax": 100, "jmax": 20}

# Small rectangular payload positioned similarly to the obstacle in the real
# ChannelWithObstacle.pgm example.
PAYLOAD_COORDS = np.array([
    [2.8, 0.8],
    [3.2, 0.8],
    [3.2, 1.2],
    [2.8, 1.2],
])

# Constraint volume: a generous box around the payload, well inside the
# tunnel walls, leaving room for a fairing to grow.
CONSTRAINT_COORDS = np.array([
    [1.5, 0.3],
    [5.5, 0.3],
    [5.5, 1.7],
    [1.5, 1.7],
])

# Outer wind-tunnel boundary -- forwarded only to the predictor
# (prepare_graph_input uses this to compute the tunnel height for
# adimensional scaling); GeometryEngine never sees this directly.
BOUNDARY_COORDS = np.array([
    [0.0, 0.0],
    [10.0, 0.0],
    [10.0, 2.0],
    [0.0, 2.0],
])

TRAINING_DATASET = [(PAYLOAD_COORDS, CONSTRAINT_COORDS, BOUNDARY_COORDS)]


def _plot_channel_with_obstacle_case(engine, final_mask, plot_path):
    """
    Visual debug plot of the rasterized payload, constraint volume, and
    generated fairing for the ChannelWithObstacle_C1 case, in the same
    style as test_GeometryEngine.py's _plot_test_case: imshow of the final
    4-value mask, payload zone hatched rectangle, constraint volume dashed
    outline, centroid marker, control points, and the spline curve.
    """
    ny, nx = final_mask.shape
    plt.figure(figsize=(14, 4))

    cmap = mcolors.ListedColormap(['white', 'lightblue', 'lightgreen', 'dimgray'])
    bounds = [-0.5, 0.5, 1.5, 2.5, 3.5]
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    plt.imshow(final_mask, cmap=cmap, norm=norm, origin='upper')

    plt.grid(which='major', color='black', linestyle='-', linewidth=0.1, alpha=0.3)
    plt.xticks(np.arange(-0.5, nx, 10), labels=[])
    plt.yticks(np.arange(-0.5, ny, 5), labels=[])

    margin_x = nx * 0.03
    margin_y = ny * 0.15
    plt.xlim(-0.5 - margin_x, nx - 0.5 + margin_x)
    plt.ylim(ny - 0.5 + margin_y, -0.5 - margin_y)

    plt.scatter(engine.centroid_x, engine.centroid_y, color='red', marker='X',
                s=100, label='Payload Centroid', zorder=5)

    y_idx, x_idx = np.where(engine.payload_mask == 1)
    if len(y_idx) > 0:
        min_x, max_x = np.min(x_idx), np.max(x_idx)
        min_y, max_y = np.min(y_idx), np.max(y_idx)
        rect = patches.Rectangle(
            (min_x - 0.5, min_y - 0.5), max_x - min_x + 1, max_y - min_y + 1,
            linewidth=2, edgecolor='red', facecolor='none', hatch='////',
            label='Payload (ChannelWithObstacle_C1)', zorder=5,
        )
        plt.gca().add_patch(rect)

    cy_idx, cx_idx = np.where(engine.domain_mask == 1)
    if len(cy_idx) > 0:
        c_min_x, c_max_x = np.min(cx_idx), np.max(cx_idx)
        c_min_y, c_max_y = np.min(cy_idx), np.max(cy_idx)
        constraint_rect = patches.Rectangle(
            (c_min_x - 0.5, c_min_y - 0.5), c_max_x - c_min_x + 1, c_max_y - c_min_y + 1,
            linewidth=2.5, edgecolor='green', facecolor='none', linestyle='--',
            label='Constraint Volume', zorder=5,
        )
        plt.gca().add_patch(constraint_rect)

    plt.scatter(engine.last_x_coords, engine.last_y_coords, color='blue', s=20,
                label='Control Points', zorder=4)
    plt.plot(engine.last_x_spline, engine.last_y_spline, color='magenta',
              linewidth=2, label='Fairing Spline', zorder=3)

    plt.title("ChannelWithObstacle_C1: Rasterized Payload + Constraint Volume + Predicted Fairing")
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.25), ncol=4, fontsize=8)

    plt.savefig(plot_path, bbox_inches='tight', dpi=200)
    plt.close()
    print(f"\n[PLOT] Saved debug visualization to: {plot_path}")


@pytest.fixture
def orchestrator(tmp_path):
    """
    Builds a real OptimizationOrchestrator: real ControlParametersPredictor
    (real torch_geometric GCNConv forward pass) and real GeometryEngine.
    SimulationEngine / PhysicsCoefficientEngine come from this orchestrator
    module's own imports, and are patched per-test below where heavy
    execution would otherwise occur.
    """
    workspace_dir = tmp_path / "workspaces"
    study_dir = tmp_path / "study"
    study_dir.mkdir(parents=True, exist_ok=True)

    dummy_dat = tmp_path / "template.dat"
    dummy_dat.write_text("dummy fluidchen config\n")

    # Copy template dat to the simulation folder so it can be dynamically discovered
    import shutil
    simulation_dir = study_dir / "simulation"
    simulation_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(dummy_dat, simulation_dir / "template.dat")

    # 1. Instantiate the Brain (GNN)
    predictor = ControlParametersPredictor(
        weights_path=str(study_dir),
        mode="learning",
    )
    
    # 2. Initialize the Optimizer
    optimizer = CMAESOptimizer(
        predictor_model=predictor,
        sigma0=0.1,
        popsize=2,
        penalty_score=100.0,
        seed=42,
    )
    
    # 3. Initialize the Runner (Simulation Engine)
    solver = FluidchenSolver(
        build_path=Path(tmp_path / "fluidchen_build"), 
        source_path=Path(tmp_path / "fluidchen_src")
    )
    workspace_mgr = LocalWorkspaceManager(sync_filename="sync_status.json")
    progress_printer = RichTUIPrinter(None)
    simulation_engine = SimulationEngine(
        solver=solver, 
        workspace_manager=workspace_mgr,
        progress_printer=progress_printer,
        base_path=workspace_dir,
        max_workers=2
    )
    
    # 4. Initialize the Grader (Physics Coefficient Engine)
    parser = CustomASCIIParser()
    evaluator = DragCoefficientEvaluator()
    physics_engine = PhysicsCoefficientEngine(parser, evaluator)

    return OptimizationOrchestrator(
        study_dir=str(study_dir),
        training_dataset=TRAINING_DATASET,
        predictor=predictor,
        simulation_engine=simulation_engine,
        physics_engine=physics_engine,
        optimizer=optimizer,
        num_nodes=6,
        seed=42,
    )


class TestOrchestratorWiring:
    """Verifies the real predictor -> real GeometryEngine connection."""

    def test_predictor_constructs_in_learning_mode(self, orchestrator):
        assert orchestrator.predictor.mode == "learning"

    def test_predictor_weight_vector_is_nonempty(self, orchestrator):
        weights = orchestrator.predictor.get_weights_vector()
        assert weights.ndim == 1
        assert weights.shape[0] > 0

    def test_rasterized_grid_matches_imax_jmax_plus_ghost_border(self, orchestrator, tmp_path):
        """
        Confirms _rasterize_polygon_to_pgm uses the real xlength/ylength/
        imax/jmax schema rather than treating domain_bounds as raw pixel
        dimensions.
        """
        out_path = tmp_path / "check_payload.pgm"
        orchestrator._rasterize_polygon_to_pgm(PAYLOAD_COORDS, out_path)

        with open(out_path) as f:
            lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]
        nx, ny = map(int, lines[1].split())
        assert nx == DOMAIN_BOUNDS["imax"] + 2
        assert ny == DOMAIN_BOUNDS["jmax"] + 2

    def test_rasterized_payload_lands_inside_constraint_for_geometry_engine(
        self, orchestrator, tmp_path,
    ):
        """
        Reproduces GeometryEngine's own enclosure invariant: rasterizing
        PAYLOAD_COORDS / CONSTRAINT_COORDS with the orchestrator's real
        scaling must place the payload centroid inside the constraint mask,
        or GeometryEngine.__init__ would raise ValueError.
        """
        payload_path = tmp_path / "payload.pgm"
        domain_path = tmp_path / "domain.pgm"
        orchestrator._rasterize_polygon_to_pgm(PAYLOAD_COORDS, payload_path)
        orchestrator._rasterize_polygon_to_pgm(CONSTRAINT_COORDS, domain_path)

        # Should not raise.
        engine = GeometryEngine(str(payload_path), str(domain_path), num_nodes=6)
        assert engine.domain_mask[engine.centroid_y, engine.centroid_x] == 1


class TestEvaluateBatchCallbackMockedSolver:
    """
    Exercises _evaluate_batch_callback with the C++ solver and physics
    engine mocked, per testing_rules.md. Verifies the full Python chain
    (predictor -> rasterizer -> GeometryEngine -> .pgm -> fitness) connects
    correctly without ever invoking real Fluidchen.
    """

    def test_one_generation_two_candidates_connects_end_to_end(
        self, orchestrator, tmp_path,
    ):
        with patch.object(
            orchestrator.simulation_engine, "run_all_simulations"
        ) as mock_run_sims, patch.object(
            orchestrator.physics_engine, "calculate_coefficient", return_value=0.314
        ):
            mock_run_sims.return_value = {
                str(orchestrator.workspace_base / "run_0"): "success",
            }

            base_weights = orchestrator.predictor.get_weights_vector()
            population = [base_weights, base_weights + 0.01]

            fitness_scores = orchestrator._evaluate_batch_callback(population)

        assert len(fitness_scores) == 2
        assert all(np.isfinite(s) for s in fitness_scores)
        assert fitness_scores == [0.314, 0.314]

        # The single training case must have produced a real geometry.pgm
        # and fluidchen.dat inside the workspace directory run_0.
        run_dir = orchestrator.workspace_base / "run_0"
        assert (run_dir / "geometry.pgm").exists()
        assert (run_dir / "fluidchen.dat").exists()

    def test_candidate_fitness_is_mean_over_training_dataset(
        self, orchestrator,
    ):
        orchestrator.training_dataset = [
            TRAINING_DATASET[0],
            TRAINING_DATASET[0],
        ]
        run_0 = orchestrator.workspace_base / "run_0"
        run_1 = orchestrator.workspace_base / "run_1"

        with patch.object(
            orchestrator.simulation_engine,
            "run_all_simulations",
            return_value={
                str(run_0): "success",
                str(run_1): "success",
            },
        ), patch.object(
            orchestrator.physics_engine,
            "calculate_coefficient",
            side_effect=[0.2, 0.4],
        ):
            weights = orchestrator.predictor.get_weights_vector()
            fitness_scores = orchestrator._evaluate_batch_callback([weights])

        assert fitness_scores == pytest.approx([0.3])
        assert (run_0 / "geometry.pgm").exists()
        assert (run_1 / "geometry.pgm").exists()

    def test_failed_run_status_falls_back_to_penalty_score(self, orchestrator):
        with patch.object(
            orchestrator.simulation_engine, "run_all_simulations", return_value={}
        ):
            base_weights = orchestrator.predictor.get_weights_vector()
            fitness_scores = orchestrator._evaluate_batch_callback([base_weights])

        assert fitness_scores == [orchestrator.PENALTY_SCORE]

    def test_one_full_cma_es_generation_runs_with_mocked_solver(self, orchestrator):
        """
        End-to-end smoke test through train() itself -- one generation,
        popsize 2 -- confirming CMAESOptimizer, the predictor, and
        GeometryEngine all wire together through the real ask/evaluate/tell
        loop without needing a long training run.
        """
        with patch.object(
            orchestrator.simulation_engine, "run_all_simulations"
        ) as mock_run_sims, patch.object(
            orchestrator.physics_engine, "calculate_coefficient", return_value=0.5
        ):
            def fake_run_sims():
                run_dirs = sorted(orchestrator.workspace_base.glob("run_*"))
                return {str(d): "success" for d in run_dirs}

            mock_run_sims.side_effect = fake_run_sims

            best_weights = orchestrator.train(max_generations=1, popsize=2)

        assert best_weights is not None
        assert len(best_weights) == len(orchestrator.predictor.get_weights_vector())

    def test_tui_and_timing_metrics_after_training(self, orchestrator):
        """
        Tests that training records candidate_times and epoch_times,
        and that RichTUIPrinter compiles layout statistics (like mean, variance,
        ETA, study directory name, and formatted epoch/candidate counters) properly.
        """
        import time
        with patch.object(
            orchestrator.simulation_engine, "run_all_simulations"
        ) as mock_run_sims, patch.object(
            orchestrator.physics_engine, "calculate_coefficient", return_value=0.5
        ):
            def fake_run_sims():
                run_dirs = sorted(orchestrator.workspace_base.glob("run_*"))
                return {str(d): "success" for d in run_dirs}

            mock_run_sims.side_effect = fake_run_sims

            # Run 2 generations (epochs) with 3 candidates
            orchestrator.train(max_generations=2, popsize=3)

        assert orchestrator.max_generations == 2
        assert orchestrator.popsize == 3
        
        # Verify that candidate times and epoch times are populated and positive
        assert len(orchestrator.candidate_times) > 0
        assert all(t > 0 for t in orchestrator.candidate_times)
        
        assert len(orchestrator.epoch_times) > 0
        assert all(t > 0 for t in orchestrator.epoch_times)

        # Test RichTUIPrinter rendering and stats parsing
        tui = RichTUIPrinter(orchestrator)
        from rich.console import Console
        from rich.layout import Layout
        from unittest.mock import MagicMock
        
        tui.console = Console(width=80, height=24)
        tui.layout = Layout()
        tui.layout.split(
            Layout(name="header", size=3),
            Layout(name="main", ratio=1)
        )
        tui.layout["main"].split_row(
            Layout(name="left", ratio=2),
            Layout(name="right", ratio=3)
        )
        tui.layout["left"].split(
            Layout(name="stats", size=15),
            Layout(name="geometry_preview", ratio=1)
        )
        tui.layout["right"].split(
            Layout(name="dynamic", size=9),
            Layout(name="evolution_plot", ratio=1)
        )
        tui.tasks = ["run_0"]
        tui.progress_data = {0: (0.5, "Simulating...")}
        tui._epoch_start_time = time.time()
        tui.live = MagicMock() # Set live so _update_layout proceeds

        # Call layout updater to verify it constructs all widgets and computes ETA
        tui._update_layout()
        
        # Ensure layout panels contain rendered content
        assert tui.layout["stats"].renderable is not None
        assert tui.layout["header"].renderable is not None
        assert tui.layout["evolution_plot"].renderable is not None



class TestVisualDebugPlot:
    """
    Generates a visual debug plot of the ChannelWithObstacle_C1 payload,
    constraint volume, and a generated fairing inside the real domain --
    mirroring tests/geometry_engine/test_GeometryEngine.py's _plot_test_case
    style, but driven through the orchestrator's own rasterizer rather than
    hand-built dummy masks.
    """

    def test_plot_channel_with_obstacle_geometry(self, orchestrator, tmp_path):
        payload_path = tmp_path / "payload.pgm"
        domain_path = tmp_path / "domain.pgm"
        orchestrator._rasterize_polygon_to_pgm(PAYLOAD_COORDS, payload_path)
        orchestrator._rasterize_polygon_to_pgm(CONSTRAINT_COORDS, domain_path)

        engine = GeometryEngine(str(payload_path), str(domain_path), num_nodes=6)

        # A hand-picked, visually interesting (non-uniform) radii profile so
        # the spline isn't just a circle -- easier to eyeball clamping
        # behaviour at a glance.
        predicted_radii = np.array([18.0, 6.0, 5.0, 10.0, 5.0, 6.0])

        output_pgm = tmp_path / "channel_with_obstacle_fairing.pgm"
        final_mask = engine.generate_geometry(predicted_radii, str(output_pgm))

        results_dir = Path(__file__).parent / "test_results"
        results_dir.mkdir(parents=True, exist_ok=True)
        plot_path = results_dir / "plot_channel_with_obstacle_c1.png"
        _plot_channel_with_obstacle_case(engine, final_mask, str(plot_path))

        assert output_pgm.exists()
        assert plot_path.exists()
        # Payload must be fully enclosed in the final fairing-or-payload mask.
        payload_rows, payload_cols = np.where(engine.payload_mask == 1)
        assert np.all(final_mask[payload_rows, payload_cols] == 3)


class TestInferenceWithMockedSolver:
    """Verifies prediction, Fluidchen setup, and drag evaluation in infer()."""

    def test_inference_generates_simulates_and_returns_drag(
        self, orchestrator, tmp_path,
    ):
        orchestrator.predictor.save_weights()
        inference_run_dir = (
            orchestrator.workspace_base / "inference" / "run_0"
        ).resolve()

        with patch.object(
            SimulationEngine,
            "run_all_simulations",
            return_value={str(inference_run_dir): "success"},
        ), patch.object(
            orchestrator.physics_engine,
            "calculate_coefficient",
            return_value=0.271,
        ) as mock_calculate:
            output_path = tmp_path / "results" / "predicted_fairing.pgm"
            result = orchestrator.infer(
                unseen_payload_coords=PAYLOAD_COORDS,
                unseen_constraint_coords=CONSTRAINT_COORDS,
                unseen_boundary_coords=BOUNDARY_COORDS,
                output_pgm_path=str(output_path),
            )

        assert result["simulation_status"] == "success"
        assert result["drag_coefficient"] == 0.271
        assert result["pgm_path"] == str(output_path.resolve())
        assert output_path.exists()
        assert result["mask"].shape == (
            DOMAIN_BOUNDS["jmax"] + 2,
            DOMAIN_BOUNDS["imax"] + 2,
        )

        case_dat = inference_run_dir / "fluidchen.dat"
        geometry_pgm = inference_run_dir / "geometry.pgm"
        assert case_dat.exists()
        assert geometry_pgm.exists()
        assert "geo_file     geometry.pgm" in case_dat.read_text()

        mock_calculate.assert_called_once_with(
            str(inference_run_dir / "fluidchen_Output")
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
