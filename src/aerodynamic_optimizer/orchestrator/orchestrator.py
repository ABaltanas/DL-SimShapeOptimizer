"""Core pipeline orchestrator coordinating GNN training and zero-shot inference."""

import random
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from aerodynamic_optimizer.contracts import (
    DomainBounds,
    GeometryResult,
    TrainingSnapshot,
)
from aerodynamic_optimizer.geometry_engine import GeometryEngine
from aerodynamic_optimizer.paths import DEFAULT_DAT_TEMPLATE
from aerodynamic_optimizer.physics_coefficient_engine import PhysicsCoefficientEngine
from aerodynamic_optimizer.simulation_engine import (
    BaseTrainingMonitor,
    ConsoleMonitor,
    LocalWorkspaceManager,
    SimulationEngine,
)
from aerodynamic_optimizer.weights_optimizer import CMAESOptimizer

from .history_logger import log_geometry_prediction
from .plotting import plot_geometry_case, plot_results_evolution
from .tui import NullWriter


class OptimizationOrchestrator:
    """Master coordinator for zero-shot inverse aerodynamic design.

    Orchestrates the PyTorch GNN predictor, stateless ``GeometryEngine``,
    parallel ``SimulationEngine``, solver-agnostic ``PhysicsCoefficientEngine``,
    pure-NumPy ``CMAESOptimizer``, and unidirectional ``BaseTrainingMonitor``.
    """

    PENALTY_SCORE: float = 100.0

    def __init__(
        self,
        study_dir: str,
        training_dataset: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
        predictor: torch.nn.Module,
        simulation_engine: SimulationEngine,
        physics_engine: PhysicsCoefficientEngine,
        optimizer: CMAESOptimizer,
        num_nodes: int = 6,
        seed: int = 42,
        geometry_engine: Optional[GeometryEngine] = None,
        monitor: Optional[BaseTrainingMonitor] = None,
    ):
        print("\n[INIT] Orchestrator booting up...")
        self.seed = seed

        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        self.study_dir = Path(study_dir)
        self.training_dataset = training_dataset
        self.num_nodes = num_nodes
        self.best_cd = float("inf")
        self.current_epoch_mean_cd = 100.0
        self.history_generations: List[int] = []
        self.history_best_cd: List[float] = []
        self.history_mean_cd: List[float] = []
        self.history_sigma: List[float] = []
        self.candidate_times: List[float] = []
        self.epoch_times: List[float] = []
        self._current_epoch = 0
        self.max_generations = 0
        self.popsize = optimizer.popsize
        self.current_candidate = 0
        self._last_epoch_start_time: Optional[float] = None

        self.study_dir.mkdir(parents=True, exist_ok=True)

        self.predictor = predictor
        self.simulation_engine = simulation_engine
        self.physics_engine = physics_engine
        self.optimizer = optimizer
        self.monitor: BaseTrainingMonitor = monitor or self.simulation_engine.monitor

        self.workspace_base = Path(self.simulation_engine.base_path).resolve()
        self.max_workers = self.simulation_engine.max_workers

        # Dynamically locate template and domain bounds
        simulation_dir = self.study_dir / "simulation"
        template_files = list(simulation_dir.glob("*.cfg")) + list(
            simulation_dir.glob("*.dat")
        )
        if not template_files:
            template_files = list(self.study_dir.glob("*.cfg")) + list(
                self.study_dir.glob("*.dat")
            )
        if not template_files:
            template_files = list(self.workspace_base.glob("*.cfg")) + list(
                self.workspace_base.glob("*.dat")
            )

        if template_files:
            self.base_dat_template = template_files[0]
            raw_bounds = self.simulation_engine.solver.parse_domain_bounds(
                self.base_dat_template
            )
            self.domain_bounds = DomainBounds.from_dict(raw_bounds)
        else:
            self.base_dat_template = DEFAULT_DAT_TEMPLATE
            self.domain_bounds = DomainBounds(
                xlength=10.0,
                ylength=2.0,
                imax=100,
                jmax=20,
            )

        # Single stateless GeometryEngine shared across training and inference
        self.geometry_engine: GeometryEngine = geometry_engine or GeometryEngine(
            num_nodes=self.num_nodes,
            domain_bounds=self.domain_bounds,
        )
        if (
            hasattr(self.predictor, "geometry_engine")
            and self.predictor.geometry_engine is None
        ):
            self.predictor.geometry_engine = self.geometry_engine

        print("[INIT] Orchestrator successfully assembled all engines.\n")

    def _publish_snapshot(self, latest_mask: Optional[np.ndarray] = None) -> None:
        """Push a read-only ``TrainingSnapshot`` unidirectionally to the monitor."""
        if self.monitor is None:
            return
        sigma_val = (
            float(self.optimizer.es.sigma)
            if self.optimizer is not None and hasattr(self.optimizer, "es")
            else 0.0
        )
        snapshot = TrainingSnapshot(
            epoch=self._current_epoch,
            max_generations=self.max_generations,
            candidate_idx=self.current_candidate,
            batch_size=self.popsize,
            num_nodes=self.num_nodes,
            num_cases=len(self.training_dataset),
            best_cd=self.best_cd,
            current_epoch_mean_cd=self.current_epoch_mean_cd,
            sigma=sigma_val,
            history_generations=list(self.history_generations),
            history_best_cd=list(self.history_best_cd),
            history_mean_cd=list(self.history_mean_cd),
            history_sigma=list(self.history_sigma),
            epoch_times=list(self.epoch_times),
            candidate_times=list(self.candidate_times),
            domain_bounds=self.domain_bounds,
            workspace_base=self.workspace_base,
            study_dir=self.study_dir,
            latest_mask=latest_mask,
        )
        self.monitor.on_training_update(snapshot)

    # ==========================================
    # PHASE A: TRAINING MODE (OFF-LINE)
    # ==========================================
    def train(
        self,
        max_generations: int = 100,
        popsize: int = 16,
        sigma0: float = 0.1,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """Execute Phase A: the deep neuroevolution training loop."""
        if seed is None:
            seed = self.seed

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        is_interactive = sys.stdout.isatty()
        original_stdout = sys.stdout
        if is_interactive:
            sys.stdout = NullWriter()

        try:
            self._current_epoch = 0
            self.best_cd = float("inf")
            self.current_epoch_mean_cd = 100.0
            self.history_generations = []
            self.history_best_cd = []
            self.history_mean_cd = []
            self.history_sigma = []
            self.candidate_times = []
            self.epoch_times = []
            self.max_generations = max_generations
            self.popsize = popsize
            self._last_epoch_start_time = None

            def _epoch_counting_callback(
                weight_population: List[np.ndarray],
            ) -> List[float]:
                self._current_epoch += 1
                self._last_epoch_start_time = time.time()
                return self._evaluate_batch_callback(
                    weight_population, epoch=self._current_epoch
                )

            def log_generation_best(epoch_num: int, weights: np.ndarray) -> None:
                # Orchestrator is the sole owner of weight updates & checkpoints
                self.predictor.set_weights_vector(weights)
                self.predictor.save_weights()

                for geometry_idx, training_case in enumerate(self.training_dataset):
                    payload_coords, constraint_coords, boundary_coords = training_case
                    radii = self.predictor.predictedValues(
                        geometryID=geometry_idx + 1,
                        payload_coords=payload_coords,
                        constraint_coords=constraint_coords,
                        boundary_coords=boundary_coords,
                        domain_bounds=self.domain_bounds,
                        epoch=epoch_num,
                    )

                    geom_result = self.geometry_engine.build_fairing(
                        payload_coords=payload_coords,
                        constraint_coords=constraint_coords,
                        predicted_radii=radii,
                        output_filename=None,
                    )
                    self._plot_geometry_case(
                        geometry_idx,
                        geom_result,
                        geom_result.fluidchen_mask,
                        radii,
                        epoch_num,
                        "best",
                    )

                self.history_generations.append(epoch_num)
                best_cd_val = self.optimizer.es.result.fbest
                if best_cd_val is None or np.isinf(best_cd_val) or best_cd_val > 99.0:
                    best_cd_val = self.best_cd
                self.history_best_cd.append(best_cd_val)
                self.history_mean_cd.append(self.current_epoch_mean_cd)
                self.history_sigma.append(self.optimizer.es.sigma)

                self._plot_results_evolution()

                if self._last_epoch_start_time is not None:
                    epoch_dur = time.time() - self._last_epoch_start_time
                    self.epoch_times.append(epoch_dur)
                    self._last_epoch_start_time = None

                self._publish_snapshot()

            return self.optimizer.optimize(
                evaluate_population_fn=_epoch_counting_callback,
                max_generations=max_generations,
                generation_callback=log_generation_best,
            )
        finally:
            if is_interactive:
                sys.stdout = original_stdout

    def _evaluate_batch_callback(
        self,
        weight_population: List[np.ndarray],
        epoch: int = 0,
    ) -> List[float]:
        """Evaluate a population of candidate GNN weight vectors across all cases."""
        dataset_size = len(self.training_dataset)
        batch_size = len(weight_population)

        self.workspace_base.mkdir(parents=True, exist_ok=True)
        expected_run_names = {f"run_{j}" for j in range(dataset_size)}
        for existing_dir in self.workspace_base.glob("run_*"):
            if existing_dir.is_dir() and existing_dir.name not in expected_run_names:
                shutil.rmtree(existing_dir, ignore_errors=True)

        scores: List[float] = []
        predicted_radii_cache = {}

        for candidate_idx, weights in enumerate(weight_population):
            candidate_start = time.time()
            self.current_candidate = candidate_idx
            print(
                f"\n[ORCHESTRATOR] Candidate {candidate_idx + 1}/{batch_size} — "
                f"preparing {dataset_size} geometries..."
            )

            self.predictor.set_weights_vector(weights)
            prepared_cases = {}
            latest_mask = None

            for geometry_idx, training_case in enumerate(self.training_dataset):
                payload_coords, constraint_coords, boundary_coords = training_case
                run_dir = self.workspace_base / f"run_{geometry_idx}"

                if run_dir.exists():
                    shutil.rmtree(run_dir, ignore_errors=True)
                run_dir.mkdir(parents=True, exist_ok=True)

                radii = self.predictor.predictedValues(
                    geometryID=geometry_idx,
                    payload_coords=payload_coords,
                    constraint_coords=constraint_coords,
                    boundary_coords=boundary_coords,
                    domain_bounds=self.domain_bounds,
                )
                predicted_radii_cache[(candidate_idx, geometry_idx)] = radii

                geometry_pgm = run_dir / "geometry.pgm"
                geom_result = self.geometry_engine.build_fairing(
                    payload_coords=payload_coords,
                    constraint_coords=constraint_coords,
                    predicted_radii=radii,
                    output_filename=str(geometry_pgm),
                )
                latest_mask = geom_result.fluidchen_mask

                self._plot_geometry_case(
                    geometry_idx,
                    geom_result,
                    geom_result.fluidchen_mask,
                    radii,
                    epoch,
                    candidate_idx + 1,
                )

                prepared_case_path = self.simulation_engine.solver.prepare_case(
                    workspace_dir=run_dir,
                    template_path=self.base_dat_template,
                    geometry_mask=geom_result.binary_mask,
                    geometry_filename=geometry_pgm.name,
                )
                prepared_cases[geometry_idx] = prepared_case_path

            self._publish_snapshot(latest_mask=latest_mask)

            print(
                f"[ORCHESTRATOR] Candidate {candidate_idx + 1}/{batch_size} — "
                f"running {dataset_size} CFD simulations in parallel..."
            )
            run_statuses: Dict[str, str] = self.simulation_engine.run_all_simulations()

            candidate_cds: List[float] = []
            for geometry_idx in range(dataset_size):
                run_dir = self.workspace_base / f"run_{geometry_idx}"
                run_key = str(run_dir)
                case_file = prepared_cases[geometry_idx]
                output_dir = self.simulation_engine.solver.get_output_dir(
                    run_dir, case_file
                )

                sim_status = run_statuses.get(run_key)
                if sim_status in {"success", "skipped"}:
                    try:
                        cd = self.physics_engine.calculate_coefficient(str(output_dir))
                    except Exception as exc:
                        print(
                            f"[WARNING] Cd extraction failed for run_{geometry_idx}: "
                            f"{exc}"
                        )
                        cd = self.PENALTY_SCORE
                else:
                    print(
                        f"[WARNING] CFD simulation failed for run_{geometry_idx} "
                        f"(status: {sim_status!r}). Applying penalty {self.PENALTY_SCORE}."
                    )
                    cd = self.PENALTY_SCORE

                candidate_cds.append(cd)
                payload_coords, constraint_coords, boundary_coords = (
                    self.training_dataset[geometry_idx]
                )
                self._log_geometry_prediction(
                    geometry_id=geometry_idx + 1,
                    payload_coords=payload_coords,
                    constraint_coords=constraint_coords,
                    boundary_coords=boundary_coords,
                    predicted_radii=predicted_radii_cache[
                        (candidate_idx, geometry_idx)
                    ],
                    epoch=epoch,
                    candidate=candidate_idx + 1,
                    cd=cd,
                )

            mean_cd = float(np.mean(candidate_cds))
            scores.append(mean_cd)
            if mean_cd < self.best_cd:
                self.best_cd = mean_cd
            print(
                f"[ORCHESTRATOR] Candidate {candidate_idx + 1}/{batch_size} — "
                f"mean Cd = {mean_cd:.6f} (per-case: {candidate_cds})"
            )

            cand_dur = time.time() - candidate_start
            self.candidate_times.append(cand_dur)
            self._publish_snapshot(latest_mask=latest_mask)

        valid_scores = [s for s in scores if s < 99.0]
        self.current_epoch_mean_cd = (
            float(np.mean(valid_scores)) if valid_scores else 100.0
        )
        return scores

    # ==========================================
    # PHASE B: INFERENCE MODE (REAL-TIME)
    # ==========================================
    def infer(
        self,
        unseen_payload_coords: np.ndarray,
        unseen_constraint_coords: np.ndarray,
        unseen_boundary_coords: np.ndarray,
        output_pgm_path: str,
        weights_path: Optional[str] = None,
    ) -> Dict:
        """Predict, simulate, and evaluate a fairing for an unseen payload."""
        print("\n=== STARTING PHASE B: ZERO-SHOT INFERENCE ===")

        resolved_weights_path = weights_path or str(self.study_dir)
        print("[INFERENCE] Loading trained predictor (execution mode)...")
        predictor_class = self.predictor.__class__
        predictor_kwargs = {
            "weights_path": resolved_weights_path,
            "mode": "execution",
        }
        if hasattr(self.predictor, "geometry_engine"):
            predictor_kwargs["geometry_engine"] = self.geometry_engine
        inference_predictor = predictor_class(**predictor_kwargs)

        print("[INFERENCE] Neural network predicting optimal shape...")
        optimal_radii = inference_predictor.predictedValues(
            geometryID="inference",
            payload_coords=unseen_payload_coords,
            constraint_coords=unseen_constraint_coords,
            boundary_coords=unseen_boundary_coords,
            domain_bounds=self.domain_bounds,
        )

        self._log_geometry_prediction(
            geometry_id="inference",
            payload_coords=unseen_payload_coords,
            constraint_coords=unseen_constraint_coords,
            boundary_coords=unseen_boundary_coords,
            predicted_radii=optimal_radii,
            epoch=1,
        )

        inference_base = (self.workspace_base / "inference").resolve()
        run_dir = inference_base / "run_0"
        run_dir.mkdir(parents=True, exist_ok=True)

        simulation_pgm_path = run_dir / "geometry.pgm"

        print(
            "[INFERENCE] Constructing fairing geometry and applying physical OR "
            "constraints..."
        )
        geom_result = self.geometry_engine.build_fairing(
            payload_coords=unseen_payload_coords,
            constraint_coords=unseen_constraint_coords,
            predicted_radii=optimal_radii,
            output_filename=str(simulation_pgm_path),
        )
        final_mask = geom_result.fluidchen_mask

        output_path = Path(output_pgm_path).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path != simulation_pgm_path:
            shutil.copy2(simulation_pgm_path, output_path)

        prepared_case_path = self.simulation_engine.solver.prepare_case(
            workspace_dir=run_dir,
            template_path=self.base_dat_template,
            geometry_mask=geom_result.binary_mask,
            geometry_filename=simulation_pgm_path.name,
        )

        print("[INFERENCE] Running validation CFD simulation...")
        inference_simulation_engine = SimulationEngine(
            solver=self.simulation_engine.solver,
            workspace_manager=LocalWorkspaceManager(
                sync_filename="sync_status.json",
                input_patterns=self.simulation_engine.solver.get_input_patterns(),
            ),
            monitor=ConsoleMonitor(),
            base_path=inference_base,
            max_workers=1,
        )
        run_statuses = inference_simulation_engine.run_all_simulations()
        simulation_status = run_statuses.get(str(run_dir))

        if simulation_status not in {"success", "skipped"}:
            raise RuntimeError(
                "CFD inference validation failed for "
                f"{run_dir} (status: {simulation_status!r})."
            )

        output_dir = self.simulation_engine.solver.get_output_dir(
            run_dir, prepared_case_path
        )
        print("[INFERENCE] Calculating validation drag coefficient...")
        drag_coefficient = self.physics_engine.calculate_coefficient(str(output_dir))

        print(
            f"[SUCCESS] Predicted fairing saved to: {output_path}\n"
            f"[SUCCESS] Validation drag coefficient: {drag_coefficient}"
        )
        return {
            "radii": optimal_radii,
            "mask": final_mask,
            "pgm_path": str(output_path),
            "simulation_status": simulation_status,
            "vtk_output_dir": str(output_dir),
            "drag_coefficient": drag_coefficient,
        }

    def _log_geometry_prediction(
        self,
        geometry_id: Union[int, str],
        payload_coords: np.ndarray,
        constraint_coords: np.ndarray,
        boundary_coords: np.ndarray,
        predicted_radii: np.ndarray,
        epoch: int,
        candidate: Optional[int] = None,
        cd: Optional[float] = None,
    ) -> None:
        log_geometry_prediction(
            study_dir=self.study_dir,
            geometry_id=geometry_id,
            payload_coords=payload_coords,
            constraint_coords=constraint_coords,
            boundary_coords=boundary_coords,
            predicted_radii=predicted_radii,
            epoch=epoch,
            candidate=candidate,
            cd=cd,
        )

    def _plot_geometry_case(
        self,
        case_idx: int,
        engine: Union[GeometryResult, GeometryEngine],
        final_mask: np.ndarray,
        predicted_radii: Optional[np.ndarray] = None,
        epoch: int = 1,
        candidate: Union[int, str] = 1,
    ) -> None:
        plot_geometry_case(
            study_dir=self.study_dir,
            case_idx=case_idx,
            engine=engine,
            final_mask=final_mask,
            predicted_radii=predicted_radii,
            epoch=epoch,
            candidate=candidate,
        )

    def _plot_results_evolution(self) -> None:
        plot_results_evolution(
            study_dir=self.study_dir,
            history_generations=self.history_generations,
            history_best_cd=self.history_best_cd,
            history_mean_cd=self.history_mean_cd,
            history_sigma=self.history_sigma,
        )
