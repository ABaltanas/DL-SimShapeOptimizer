import os
import shutil
import numpy as np
import torch
import time
from pathlib import Path
from typing import List, Dict, Tuple, Union

from skimage.draw import polygon as sk_polygon

from src.aerodynamic_optimizer.control_parameters_predictor.ControlParametersPredictor import ControlParametersPredictor
from src.aerodynamic_optimizer.geometry_engine.GeometryEngine import GeometryEngine
from src.aerodynamic_optimizer.simulation_engine.SimulationEngine import (
    FluidchenSolver, 
    LocalWorkspaceManager, 
    MinimalistConsolePrinter,
    SimulationEngine,
    BaseProgressPrinter
)
from src.aerodynamic_optimizer.physics_coefficient_engine.PhysicsCoefficientEngine import PhysicsCoefficientEngine, CustomASCIIParser, DragCoefficientEvaluator
from src.aerodynamic_optimizer.weights_optimizer.cmaes_loop import CMAESOptimizer


class OptimizationOrchestrator:
    """
    The Supreme Manager of the Zero-Shot Inverse Aerodynamic Design pipeline.
    It coordinates the PyTorch GNN, the Geometry rasterizer, the MPI C++ solver,
    and the CMA-ES mathematical optimizer.
    """

    # Penalty score applied when a CFD run fails (must match CMAESOptimizer.penalty_score)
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
        seed: int = 42
    ):
        print("\n[INIT] Orchestrator booting up...")
        self.seed = seed
        
        # Enforce global reproducibility on initialization
        import random
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        self.study_dir = Path(study_dir)
        self.training_dataset = training_dataset
        self.num_nodes = num_nodes
        self.best_cd = float('inf')
        self.current_epoch_mean_cd = 100.0
        self.history_generations = []
        self.history_best_cd = []
        self.history_mean_cd = []
        self.history_sigma = []
        self.candidate_times = []
        self.epoch_times = []
        
        # Create study directory
        self.study_dir.mkdir(parents=True, exist_ok=True)

        # Inject pre-built dependencies
        self.predictor = predictor
        self.simulation_engine = simulation_engine
        self.physics_engine = physics_engine
        self.optimizer = optimizer
        
        # Extract workspace and workers from simulation_engine
        self.workspace_base = Path(self.simulation_engine.base_path).resolve()
        self.max_workers = self.simulation_engine.max_workers
        
        # Dynamically locate/extract template_dat and domain_bounds
        simulation_dir = self.study_dir / "simulation"
        dat_files = list(simulation_dir.glob("*.dat"))
        if not dat_files:
            dat_files = list(self.study_dir.glob("*.dat"))
        if not dat_files:
            dat_files = list(self.workspace_base.glob("*.dat"))
            
        if dat_files:
            self.base_dat_template = dat_files[0]
            self.domain_bounds = self._parse_domain_bounds(self.base_dat_template)
        else:
            # Absolute fallback to standard defaults to avoid crash
            self.base_dat_template = Path("data/DeepLearning/weight_study_1/simulation/ChannelWithObstacle.dat")
            self.domain_bounds = {"xlength": 10.0, "ylength": 2.0, "imax": 100, "jmax": 20}
            
        # Update progress printer's orchestrator reference if applicable
        if hasattr(self.simulation_engine.progress_printer, "orchestrator"):
            self.simulation_engine.progress_printer.orchestrator = self
            
        print("[INIT] Orchestrator successfully assembled all engines.\n")

    def _parse_domain_bounds(self, dat_path: Path) -> Dict[str, Union[float, int]]:
        bounds = {}
        if not dat_path.exists():
            return {"xlength": 10.0, "ylength": 2.0, "imax": 100, "jmax": 20}
        with open(dat_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) >= 2:
                    key = parts[0].strip().replace(":", "")
                    val = parts[1].strip()
                    if key in {"xlength", "ylength"}:
                        bounds[key] = float(val)
                    elif key in {"imax", "jmax"}:
                        bounds[key] = int(val)
        required = {"xlength", "ylength", "imax", "jmax"}
        missing = required - set(bounds.keys())
        if missing:
            return {"xlength": 10.0, "ylength": 2.0, "imax": 100, "jmax": 20}
        return bounds


    def _rasterize_polygon_to_pgm(self, polygon_coords: np.ndarray, output_path: Path):
        """
        Helper method: Converts continuous mathematical polygon coordinates
        (in PHYSICAL units, e.g. metres) to a discrete P2 ASCII .pgm mask
        file, scaled onto the real Fluidchen grid.

        domain_bounds must follow the same schema as a Fluidchen .dat file
        (confirmed against a real ChannelWithObstacle.dat/.pgm pair):
            xlength, ylength : physical domain extent (e.g. 10.0, 2.0)
            imax, jmax        : interior grid cell counts (e.g. 100, 20)
        Fluidchen pads a 1-cell ghost border on every side, so the actual
        PGM grid is (imax+2) x (jmax+2). Polygon coordinates are assumed to
        span the *interior* region [0, xlength] x [0, ylength], which maps
        to grid indices [1, imax] x [1, jmax].
        """
        xlength = float(self.domain_bounds["xlength"])
        ylength = float(self.domain_bounds["ylength"])
        imax = int(self.domain_bounds["imax"])
        jmax = int(self.domain_bounds["jmax"])

        nx = imax + 2
        ny = jmax + 2

        scale_x = imax / xlength
        scale_y = jmax / ylength

        # Create blank discrete grid
        grid = np.zeros((ny, nx), dtype=np.uint8)

        grid_x = 1.0 + polygon_coords[:, 0].astype(float) * scale_x
        grid_y = 1.0 + polygon_coords[:, 1].astype(float) * scale_y

        # Map continuous (x, y) coordinates to discrete grid indices (row, col)
        # Note: skimage.draw.polygon takes (rows, cols) mapping to (y, x)
        rr, cc = sk_polygon(grid_y, grid_x, grid.shape)
        grid[rr, cc] = 1
        
        # Write to P2 ASCII format
        with open(output_path, 'w') as f:
            f.write("P2\n")
            f.write(f"# Rasterized polygon\n")
            f.write(f"{nx} {ny}\n")
            f.write("1\n")
            for row in grid:
                f.write(" ".join(str(val) for val in row) + "\n")

    @staticmethod
    def _prepare_case_dat(
        template_path: Path,
        output_path: Path,
        geometry_filename: str,
    ) -> None:
        """Copy a Fluidchen case file and point it at the generated geometry."""
        lines = template_path.read_text(encoding="utf-8").splitlines()
        prepared_lines = []
        replaced_geo_file = False

        for line in lines:
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                parts = stripped.split()
                if parts[0] == "geo_file":
                    prepared_lines.append(f"geo_file     {geometry_filename}")
                    replaced_geo_file = True
                    continue
            prepared_lines.append(line)

        if not replaced_geo_file:
            prepared_lines.insert(0, f"geo_file     {geometry_filename}")

        output_path.write_text(
            "\n".join(prepared_lines) + "\n",
            encoding="utf-8",
        )


    # ==========================================
    # PHASE A: TRAINING MODE (OFF-LINE)
    # ==========================================
    def train(self, max_generations: int = 100, popsize: int = 16, sigma0: float = 0.1, seed: int = None):
        """Executes Phase 1: The Deep Neuroevolution Training Loop.

        geometries.json is written by the Orchestrator during training.
        """
        if seed is None:
            seed = self.seed
            
        # Re-enforce seed to ensure determinism prior to CMA-ES optimization
        import random
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        import sys
        is_interactive = sys.stdout.isatty()
        original_stdout = sys.stdout
        
        if is_interactive:
            class NullWriter:
                def write(self, s): pass
                def flush(self): pass
            sys.stdout = NullWriter()

        try:
            self._current_epoch = 0
            self.best_cd = float('inf')
            self.current_epoch_mean_cd = 100.0
            self.history_generations = []
            self.history_best_cd = []
            self.history_mean_cd = []
            self.history_sigma = []
            self.candidate_times = []
            self.epoch_times = []
            self.max_generations = max_generations
            self.popsize = popsize

            def _epoch_counting_callback(
                weight_population: List[np.ndarray],
            ) -> List[float]:
                self._current_epoch += 1
                self._last_epoch_start_time = time.time()
                return self._evaluate_batch_callback(weight_population, self._current_epoch)

            def log_generation_best(epoch_num: int, weights: np.ndarray):
                # Temporarily apply this generation's best weights to the model
                self.predictor.set_weights_vector(weights)
                
                # Plotting/cleaning temp workspace
                temp_run_dir = Path(self.study_dir) / "plots" / "temp_run"
                temp_run_dir.mkdir(parents=True, exist_ok=True)
                
                # Log GNN predictions using the best weights for each training geometry case
                for geometry_idx, training_case in enumerate(self.training_dataset):
                    payload_coords, constraint_coords, boundary_coords = training_case
                    radii = self.predictor.predictedValues(
                        geometryID=geometry_idx + 1,
                        payload_coords=payload_coords,
                        constraint_coords=constraint_coords,
                        boundary_coords=boundary_coords,
                        epoch=epoch_num,
                        save_to_json=True
                    )
                    
                    # Generate mask dynamically for plotting
                    payload_pgm = temp_run_dir / f"payload_{geometry_idx}.pgm"
                    constraint_pgm = temp_run_dir / f"constraint_{geometry_idx}.pgm"
                    geometry_pgm = temp_run_dir / f"geometry_{geometry_idx}.pgm"
                    
                    self._rasterize_polygon_to_pgm(payload_coords, payload_pgm)
                    self._rasterize_polygon_to_pgm(constraint_coords, constraint_pgm)
                    
                    from src.aerodynamic_optimizer.geometry_engine.GeometryEngine import GeometryEngine
                    geom_engine = GeometryEngine(
                        str(payload_pgm),
                        str(constraint_pgm),
                        num_nodes=self.num_nodes,
                    )
                    mask = geom_engine.generate_geometry(radii, str(geometry_pgm))
                    
                    # Save geometry plot
                    self._plot_geometry_case(geometry_idx, geom_engine, mask, radii, epoch_num, "best")

                shutil.rmtree(temp_run_dir, ignore_errors=True)

                # Record history metrics
                self.history_generations.append(epoch_num)
                
                best_cd_val = self.optimizer.es.result.fbest
                if best_cd_val is None or np.isinf(best_cd_val) or best_cd_val > 99.0:
                    best_cd_val = self.best_cd
                self.history_best_cd.append(best_cd_val)
                self.history_mean_cd.append(self.current_epoch_mean_cd)
                self.history_sigma.append(self.optimizer.es.sigma)
                
                # Save KPI plots
                self._plot_results_evolution()

                # Epoch is complete now! Record the duration
                if hasattr(self, "_last_epoch_start_time") and self._last_epoch_start_time is not None:
                    epoch_dur = time.time() - self._last_epoch_start_time
                    self.epoch_times.append(epoch_dur)
                    self._last_epoch_start_time = None

            optimized_weights = self.optimizer.optimize(
                evaluate_population_fn=_epoch_counting_callback,
                max_generations=max_generations,
                generation_callback=log_generation_best
            )

            return optimized_weights
        finally:
            if is_interactive:
                sys.stdout = original_stdout


    def _evaluate_batch_callback(
        self,
        weight_population: List[np.ndarray],
        epoch: int = 0,
    ) -> List[float]:
        """
        Core CMA-ES callback: maps a population of weight vectors to a vector
        of mean drag-coefficient fitness scores.

        geometries.json is written automatically by
        ControlParametersPredictor.predicted_values() on every call, keyed by
        geometry_id and epoch.  The orchestrator passes epoch through so the
        log entry matches the CMA-ES generation number.

        Workspace layout (FIXED across all generations):
            workspace_base/
                run_0/    ← always training case 0, reused every generation
                run_1/    ← always training case 1, reused every generation
                run_2/    ← always training case 2, reused every generation
                ...

        Execution order per candidate weight vector:
            1. Inject weights into the GNN.
            2. For every training case j (geometry j):
               a. Erase the previous content of run_j (stale VTKs gone).
               b. GNN forward pass → predicted radii.
                  predicted_values() writes this to study_dir/geometry/geometries.json.
               c. Rasterize payload and constraint PGMs.
               d. GeometryEngine → geometry.pgm (spline + boolean OR).
               e. Write fluidchen.dat pointing at geometry.pgm.
            3. Hand ALL M run directories to the shared SimulationEngine in
               ONE parallel batch (this is where MPI concurrency happens).
            4. Extract Cd from each run_j; apply penalty on failure.
            5. mean_cd = average of all M Cd values for this candidate.

        The outer loop (over candidates) is sequential because the GNN weights
        must be fixed while all M geometries are evaluated.

        Returns
        -------
        scores : List[float]
            [mean_cd(weights_0), ..., mean_cd(weights_N)] — one per candidate.
        """
        dataset_size = len(self.training_dataset)
        batch_size   = len(weight_population)

        # -- Workspace hygiene ------------------------------------------------
        # Ensure exactly run_0 … run_{M-1} exist; remove any folder that
        # doesn't match the current dataset size (e.g. from a previous run
        # with a different dataset).
        self.workspace_base.mkdir(parents=True, exist_ok=True)
        expected_run_names = {f"run_{j}" for j in range(dataset_size)}
        for existing_dir in self.workspace_base.glob("run_*"):
            if existing_dir.is_dir() and existing_dir.name not in expected_run_names:
                shutil.rmtree(existing_dir, ignore_errors=True)

        scores: List[float] = []
        predicted_radii_cache = {}

        # == Outer loop: one iteration per candidate weight vector ============
        # Each iteration evaluates the SAME set of M geometries with the SAME
        # weights, computes their mean Cd, and appends it to scores[].
        for candidate_idx, weights in enumerate(weight_population):
            candidate_start = time.time()
            self.current_candidate = candidate_idx
            print(f"\n[ORCHESTRATOR] Candidate {candidate_idx + 1}/{batch_size} — "
                  f"preparing {dataset_size} geometries...")

            # -- STEP 1: Inject weights & build all M geometries --------------
            # The GNN weights are set ONCE here and stay fixed for all M cases.
            self.predictor.set_weights_vector(weights)

            for geometry_idx, training_case in enumerate(self.training_dataset):
                payload_coords, constraint_coords, boundary_coords = training_case
                run_dir = self.workspace_base / f"run_{geometry_idx}"

                # Erase stale VTK output and intermediate files from the
                # previous candidate so disk usage stays bounded to M folders.
                if run_dir.exists():
                    shutil.rmtree(run_dir, ignore_errors=True)
                run_dir.mkdir(parents=True, exist_ok=True)

                # (a) GNN forward pass — weights already injected above.
                radii = self.predictor.predictedValues(
                    geometryID=geometry_idx,
                    payload_coords=payload_coords,
                    constraint_coords=constraint_coords,
                    boundary_coords=boundary_coords,
                )
                predicted_radii_cache[(candidate_idx, geometry_idx)] = radii

                # (b) Rasterize payload and constraint polygons to PGM masks
                payload_pgm    = run_dir / "payload.pgm"
                constraint_pgm = run_dir / "constraint.pgm"
                geometry_pgm   = run_dir / "geometry.pgm"

                self._rasterize_polygon_to_pgm(payload_coords,    payload_pgm)
                self._rasterize_polygon_to_pgm(constraint_coords, constraint_pgm)

                # (c) GeometryEngine: fit spline, apply boolean OR with payload
                engine = GeometryEngine(
                    str(payload_pgm),
                    str(constraint_pgm),
                    num_nodes=self.num_nodes,
                )
                final_mask = engine.generate_geometry(radii, str(geometry_pgm))

                # Plot and save candidate geometry to case-specific folder
                self._plot_geometry_case(geometry_idx, engine, final_mask, radii, epoch, candidate_idx + 1)

                # (d) Write fluidchen.dat pointing at the new geometry
                self._prepare_case_dat(
                    template_path=self.base_dat_template,
                    output_path=run_dir / "fluidchen.dat",
                    geometry_filename=geometry_pgm.name,
                )

            # -- STEP 2: Run ALL M simulations in one parallel batch ----------
            # The shared SimulationEngine already points at workspace_base and
            # will discover run_0 … run_{M-1} automatically. MPI-level
            # concurrency (max_workers) is applied here across all M cases.
            print(f"[ORCHESTRATOR] Candidate {candidate_idx + 1}/{batch_size} — "
                  f"running {dataset_size} CFD simulations in parallel...")
            run_statuses: Dict[str, str] = self.simulation_engine.run_all_simulations()

            # -- STEP 3: Extract Cd for each case & compute mean --------------
            candidate_cds: List[float] = []

            for geometry_idx in range(dataset_size):
                run_dir    = self.workspace_base / f"run_{geometry_idx}"
                run_key    = str(run_dir)
                dat_stem   = "fluidchen"          # matches the filename written above
                vtk_dir    = run_dir / f"{dat_stem}_Output"

                sim_status = run_statuses.get(run_key)
                if sim_status in {"success", "skipped"}:
                    try:
                        cd = self.physics_engine.calculate_coefficient(str(vtk_dir))
                    except Exception as exc:
                        print(f"[WARNING] Cd extraction failed for run_{geometry_idx}: {exc}")
                        cd = self.PENALTY_SCORE
                else:
                    print(f"[WARNING] Simulation failed for run_{geometry_idx} "
                          f"(status={sim_status!r}). Applying penalty.")
                    cd = self.PENALTY_SCORE

                candidate_cds.append(cd)

                # Log candidate prediction and its case-specific drag coefficient (cd) to geometries.json
                radii = predicted_radii_cache[(candidate_idx, geometry_idx)]
                payload_coords, constraint_coords, boundary_coords = self.training_dataset[geometry_idx]
                self._log_geometry_prediction(
                    geometry_id=geometry_idx + 1,  # 1-based case index for geometries.json
                    payload_coords=payload_coords,
                    constraint_coords=constraint_coords,
                    boundary_coords=boundary_coords,
                    predicted_radii=radii,
                    epoch=epoch,
                    candidate=candidate_idx,
                    cd=cd,
                )

            mean_cd = float(np.mean(candidate_cds))
            scores.append(mean_cd)

            if mean_cd < self.best_cd:
                self.best_cd = mean_cd

            candidate_duration = time.time() - candidate_start
            if not hasattr(self, "candidate_times"):
                self.candidate_times = []
            self.candidate_times.append(candidate_duration)

            print(f"[ORCHESTRATOR] Candidate {candidate_idx + 1}/{batch_size} — "
                  f"Cd per case: {[round(c, 4) for c in candidate_cds]}  "
                  f"→ mean Cd = {mean_cd:.4f}")

        if scores:
            self.current_epoch_mean_cd = float(np.mean(scores))
        # scores[i] = mean Cd across all M cases evaluated with weights_i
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
        weights_path: str = None,
    ):
        """Predict, simulate, and evaluate a fairing for a new payload.

        Parameters
        ----------
        weights_path : str, optional
            Path to the trained study directory (containing
            weights/best_weights.pt) or directly to a .pt/.pth checkpoint.
            Defaults to this orchestrator's own study_dir, i.e. the most
            recently checkpointed weights from train().

        Returns
        -------
        dict
            Predicted radii, generated mask and PGM path, simulation status,
            VTK output directory, and validation drag coefficient.
        """
        print("\n=== STARTING PHASE B: ZERO-SHOT INFERENCE ===")

        # A fresh predictor is instantiated in 'execution' mode rather than
        # reusing self.predictor (which is bound to 'learning' mode).
        # ControlParametersPredictor.__init__ only applies eval() and
        # freezes all parameters (requires_grad=False) automatically when
        # mode="execution" -- calling load_weights() on the existing
        # learning-mode instance would load the right numbers but skip
        # that freeze, leaving autograd live during inference.
        resolved_weights_path = weights_path or str(self.study_dir)
        print("[INFERENCE] Loading trained predictor (execution mode)...")
        predictor_class = self.predictor.__class__
        inference_predictor = predictor_class(
            weights_path=resolved_weights_path,
            mode="execution",
        )
        
        print("[INFERENCE] Neural network predicting optimal shape...")
        optimal_radii = inference_predictor.predictedValues(
            geometryID="inference", 
            payload_coords=unseen_payload_coords, 
            constraint_coords=unseen_constraint_coords, 
            boundary_coords=unseen_boundary_coords
        )

        self._log_geometry_prediction(
            geometry_id="inference",
            payload_coords=unseen_payload_coords,
            constraint_coords=unseen_constraint_coords,
            boundary_coords=unseen_boundary_coords,
            predicted_radii=optimal_radii,
            epoch=1,
        )

        # Keep inference separate from training run_* directories so the
        # simulation engine evaluates only this validation case.
        inference_base = (self.workspace_base / "inference").resolve()
        run_dir = inference_base / "run_0"
        run_dir.mkdir(parents=True, exist_ok=True)

        payload_path = run_dir / "_inference_payload.pgm"
        domain_path = run_dir / "_inference_constraint.pgm"
        simulation_pgm_path = run_dir / "geometry.pgm"
        case_dat_path = run_dir / "fluidchen.dat"

        print("[INFERENCE] Rasterizing unseen payload / constraint masks...")
        self._rasterize_polygon_to_pgm(unseen_payload_coords, payload_path)
        self._rasterize_polygon_to_pgm(unseen_constraint_coords, domain_path)

        print("[INFERENCE] Constructing fairing geometry and applying physical OR constraints...")
        inference_geometry_engine = GeometryEngine(
            payload_path=str(payload_path),
            domain_path=str(domain_path),
            num_nodes=self.num_nodes,
        )
        final_mask = inference_geometry_engine.generate_geometry(
            optimal_radii,
            output_filename=str(simulation_pgm_path),
        )

        output_path = Path(output_pgm_path).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path != simulation_pgm_path:
            shutil.copy2(simulation_pgm_path, output_path)

        self._prepare_case_dat(
            template_path=self.base_dat_template,
            output_path=case_dat_path,
            geometry_filename=simulation_pgm_path.name,
        )

        print("[INFERENCE] Running Fluidchen validation simulation...")
        inference_simulation_engine = SimulationEngine(
            solver=self.simulation_engine.solver,
            workspace_manager=LocalWorkspaceManager(
                sync_filename="sync_status.json"
            ),
            progress_printer=MinimalistConsolePrinter(),
            base_path=inference_base,
            max_workers=1,
        )
        run_statuses = inference_simulation_engine.run_all_simulations()
        simulation_status = run_statuses.get(str(run_dir))

        if simulation_status not in {"success", "skipped"}:
            raise RuntimeError(
                "Fluidchen inference validation failed for "
                f"{run_dir} (status: {simulation_status!r})."
            )

        vtk_output_dir = run_dir / f"{case_dat_path.stem}_Output"
        print("[INFERENCE] Calculating validation drag coefficient...")
        drag_coefficient = self.physics_engine.calculate_coefficient(
            str(vtk_output_dir)
        )

        print(
            f"[SUCCESS] Predicted fairing saved to: {output_path}\n"
            f"[SUCCESS] Validation drag coefficient: {drag_coefficient}"
        )
        return {
            "radii": optimal_radii,
            "mask": final_mask,
            "pgm_path": str(output_path),
            "simulation_status": simulation_status,
            "vtk_output_dir": str(vtk_output_dir),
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
        candidate: Union[int, None] = None,
        cd: Union[float, None] = None,
    ):
        """Logs a GNN prediction, epoch index, candidate index, and drag (cd) to geometries.json."""
        import json
        geometry_dir = self.study_dir / "geometry"
        geometry_dir.mkdir(parents=True, exist_ok=True)
        geometries_json_path = geometry_dir / "geometries.json"

        geometries_data = []
        if geometries_json_path.exists():
            try:
                with open(geometries_json_path, "r", encoding="utf-8") as f:
                    geometries_data = json.load(f)
            except Exception:
                geometries_data = []

        existing_entry = None
        for entry in geometries_data:
            if entry.get("id") == geometry_id:
                existing_entry = entry
                break

        if existing_entry is None:
            existing_entry = {
                "id": geometry_id,
                "input": {
                    "payload_coords": payload_coords.tolist(),
                    "constraint_coords": constraint_coords.tolist(),
                    "boundary_coords": boundary_coords.tolist(),
                },
                "epochs": [],
            }
            geometries_data.append(existing_entry)

        if "epochs" not in existing_entry:
            existing_entry["epochs"] = []

        # Remove duplicate records for this specific epoch and candidate if they exist
        existing_entry["epochs"] = [
            ep for ep in existing_entry["epochs"]
            if not (ep.get("epoch") == epoch and ep.get("candidate") == candidate)
        ]

        epoch_entry = {
            "epoch": epoch,
            "predicted_radii": predicted_radii.tolist(),
        }
        if candidate is not None:
            epoch_entry["candidate"] = candidate
        if cd is not None:
            epoch_entry["cd"] = float(cd)

        existing_entry["epochs"].append(epoch_entry)

        with open(geometries_json_path, "w", encoding="utf-8") as f:
            json.dump(geometries_data, f, indent=4)

    def _plot_geometry_case(self, case_idx: int, engine, final_mask: np.ndarray, predicted_radii: np.ndarray = None, epoch: int = 1, candidate: Union[int, str] = 1):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import matplotlib.colors as mcolors
        import matplotlib.patches as patches
        
        plots_dir = self.study_dir / "plots" / "geometry" / f"case_{case_idx + 1}"
        plots_dir.mkdir(parents=True, exist_ok=True)
        
        ny, nx = final_mask.shape
        plt.figure(figsize=(12, 4))
        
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
        
        plt.scatter(engine.centroid_x, engine.centroid_y, color='red', marker='X', s=100, label='Payload Centroid', zorder=5)
        
        # Payload Zone (hatched red rectangle)
        y_idx, x_idx = np.where(engine.payload_mask == 1)
        if len(y_idx) > 0:
            min_x, max_x = np.min(x_idx), np.max(x_idx)
            min_y, max_y = np.min(y_idx), np.max(y_idx)
            rect = patches.Rectangle(
                (min_x - 0.5, min_y - 0.5), max_x - min_x + 1, max_y - min_y + 1,
                linewidth=2, edgecolor='red', facecolor='none', hatch='////', 
                label='Payload Zone', zorder=5
            )
            plt.gca().add_patch(rect)
            
        # Constraint Volume contour (green outline)
        cy_idx, cx_idx = np.where(engine.domain_mask == 1)
        if len(cy_idx) > 0:
            c_min_x, c_max_x = np.min(cx_idx), np.max(cx_idx)
            c_min_y, c_max_y = np.min(cy_idx), np.max(cy_idx)
            constraint_rect = patches.Rectangle(
                (c_min_x - 0.5, c_min_y - 0.5), c_max_x - c_min_x + 1, c_max_y - c_min_y + 1,
                linewidth=2.5, edgecolor='green', facecolor='none', linestyle='--',
                label='Constraint Volume', zorder=5
            )
            plt.gca().add_patch(constraint_rect)
            
        # Original predicted node positions, as triangles
        if predicted_radii is not None:
            predicted_radii = np.asarray(predicted_radii, dtype=float)
            raw_x = engine.centroid_x + predicted_radii * np.cos(engine.angles)
            raw_y = engine.centroid_y + predicted_radii * np.sin(engine.angles)
            exceeded = predicted_radii > engine.r_max
            
            for i in range(len(predicted_radii)):
                if exceeded[i]:
                    plt.plot(
                        [raw_x[i], engine.last_x_coords[i]],
                        [raw_y[i], engine.last_y_coords[i]],
                        color='darkorange', linestyle=':', linewidth=1.2, zorder=4,
                    )
            if np.any(exceeded):
                plt.scatter(
                    raw_x[exceeded], raw_y[exceeded],
                    marker='^', s=140, color='red', edgecolor='black', linewidth=0.8,
                    label='Predicted (Exceeded Constraint)', zorder=6,
                )
            if np.any(~exceeded):
                plt.scatter(
                    raw_x[~exceeded], raw_y[~exceeded],
                    marker='^', s=90, color='limegreen', edgecolor='black', linewidth=0.8,
                    label='Predicted (Within Constraint)', zorder=6,
                )
                
        plt.scatter(engine.last_x_coords, engine.last_y_coords, color='blue', s=20, label='Control Points', zorder=4)
        plt.plot(engine.last_x_spline, engine.last_y_spline, color='magenta', linewidth=2, label='B-Spline', zorder=3)
        
        plt.title(f"Case {case_idx + 1} Geometry (Epoch {epoch}, Candidate {candidate})")
        plt.legend(loc='upper right', bbox_to_anchor=(1.25, 1))
        
        plot_path = plots_dir / f"epochs{epoch}_candidate{candidate}.png"
        plt.savefig(plot_path, bbox_inches='tight', dpi=150)
        plt.close()

    def _plot_results_evolution(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        
        plots_dir = self.study_dir / "plots" / "results"
        plots_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. Drag Coefficient Evolution
        plt.figure(figsize=(8, 5))
        plt.plot(self.history_generations, self.history_best_cd, label="Best Cd", color="green", marker="o")
        plt.plot(self.history_generations, self.history_mean_cd, label="Mean Cd", color="blue", linestyle="--", marker="x")
        plt.xlabel("Generation")
        plt.ylabel("Drag Coefficient (Cd)")
        plt.title("GNN Training: Drag Coefficient Evolution")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(plots_dir / "drag_evolution.png", dpi=150)
        plt.close()
        
        # 2. CMA-ES Sigma (Learning Rate) Evolution
        plt.figure(figsize=(8, 5))
        plt.plot(self.history_generations, self.history_sigma, label="Sigma (Learning Rate)", color="purple", marker="s")
        plt.xlabel("Generation")
        plt.ylabel("Sigma")
        plt.title("CMA-ES Optimization Step Size (Sigma)")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(plots_dir / "cmaes_sigma.png", dpi=150)
        plt.close()


class RichTUIPrinter(BaseProgressPrinter):
    """A beautiful real-time terminal user interface printer for GNN training tracking."""
    def __init__(self, orchestrator):
        self.orchestrator = orchestrator
        self.tasks = []
        self.progress_data = {}  # task_id -> (progress_val, status_str)
        self.live = None
        self.layout = None
        self._epoch_start_time = None
        import sys
        self._terminal_stdout = sys.stdout
        
    def initialize_display(self, tasks: List[str]) -> None:
        self.tasks = tasks
        self.progress_data = {
            idx: (0.0, "Queued...") for idx in range(len(tasks))
        }
        # Start training epoch timer when display starts
        if self._epoch_start_time is None:
            self._epoch_start_time = time.time()
            
        if not self._terminal_stdout.isatty():
            self.live = None
            return

        from rich.live import Live
        from rich.layout import Layout
        from rich.console import Console
        
        self.layout = Layout()
        self.layout.split(
            Layout(name="header", size=3),
            Layout(name="main", ratio=1)
        )
        self.layout["main"].split_row(
            Layout(name="left", ratio=2),
            Layout(name="right", ratio=3)
        )
        self.layout["left"].split(
            Layout(name="stats", size=15),
            Layout(name="geometry_preview", ratio=1)
        )
        self.layout["right"].split(
            Layout(name="dynamic", size=9),
            Layout(name="evolution_plot", ratio=1)
        )
        
        self.console = Console(file=self._terminal_stdout)
        self.live = Live(self.layout, console=self.console, auto_refresh=True, refresh_per_second=10)
        self.live.start()
        self._update_layout()
        
    def update_progress(self, task_id: int, progress: float, status: str) -> None:
        self.progress_data[task_id] = (progress, status)
        self._update_layout()
        
    def finalize_display(self) -> None:
        self._epoch_start_time = None
        if self.live:
            self._update_layout()
            self.live.stop()
            self.live = None

    def _read_pgm_mask(self, pgm_path: Path) -> np.ndarray:
        if not pgm_path.exists():
            return np.zeros((0, 0), dtype=np.uint8)
        try:
            with open(pgm_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
            data = []
            for line in lines:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                data.extend(line.split())
            width = int(data[1])
            height = int(data[2])
            pixels = [int(x) for x in data[4:]]
            return np.array(pixels, dtype=np.uint8).reshape((height, width))
        except Exception:
            return np.zeros((0, 0), dtype=np.uint8)

    def _render_ascii_mask(self, mask: np.ndarray, width: int = 12, height: int = 4) -> str:
        ny, nx = mask.shape
        if ny <= 2 or nx == 0:
            lines = []
            for _ in range(height):
                lines.append("[dim white]" + "░" * width + "[/dim white]")
            return "\n".join(lines)
            
        # We only care about the inner region (excluding top and bottom walls)
        inner_mask = mask[1:ny-1, :]
        iny, inx = inner_mask.shape
        
        lines = []
        for r in reversed(range(height)):
            y_start = int(r * iny / height)
            y_end = max(y_start + 1, int((r + 1) * iny / height))
            row_str = ""
            for c in range(width):
                x_start = int(c * inx / width)
                x_end = max(x_start + 1, int((c + 1) * inx / width))
                
                # Check if any cell in this block is solid (value 3)
                block = inner_mask[y_start:y_end, x_start:x_end]
                if (block == 3).any():
                    row_str += "[bold yellow]█[/bold yellow]"
                else:
                    row_str += "[dim white]░[/dim white]"
            lines.append(row_str)
        return "\n".join(lines)

    def _render_ascii_plot(self, width: int = 40, height: int = 8) -> str:
        generations = self.orchestrator.history_generations
        mean_cds = self.orchestrator.history_mean_cd
        best_cds = self.orchestrator.history_best_cd
        
        if not generations or len(generations) == 0:
            lines = []
            for _ in range(height):
                lines.append(" " * width)
            lines[max(0, height // 2)] = "Waiting for first epoch to plot...".center(width)
            # Add placeholders for axis and legend so it takes the same height
            lines.append("       └──" + "─" * width)
            lines.append(" " * (width + 9))
            lines.append("         Legend: [bold green]●[/bold green] Best Cd  [bold blue]x[/bold blue] Mean Cd")
            return "\n".join(lines)
            
        # Filter out invalid values (e.g. penalty scores >= 5.0) for scaling
        all_valid = [val for val in (mean_cds + best_cds) if val < 5.0]
        if not all_valid:
            # Fall back to < 99.0 in case they are all larger than 5.0
            all_valid = [val for val in (mean_cds + best_cds) if val < 99.0]
            
        if not all_valid:
            ymin, ymax = 0.0, 1.0
        else:
            ymin = min(all_valid)
            ymax = max(all_valid)
            if ymin == ymax:
                ymin -= 0.1
                ymax += 0.1
                
        # Padding around ymin and ymax to make plot look nice
        yrange = ymax - ymin
        ymin -= 0.05 * yrange
        ymax += 0.05 * yrange
        if ymin < 0:
            ymin = 0.0
            
        # Initialize grid
        grid = [[(" ", "") for _ in range(width)] for _ in range(height)]
        
        # Helper to draw line in grid
        def draw_line(x0, y0, x1, y1, char, style):
            dx = abs(x1 - x0)
            dy = abs(y1 - y0)
            sx = 1 if x0 < x1 else -1
            sy = 1 if y0 < y1 else -1
            err = dx - dy
            while True:
                if 0 <= x0 < width and 0 <= y0 < height:
                    grid[y0][x0] = (char, style)
                if x0 == x1 and y0 == y1:
                    break
                e2 = 2 * err
                if e2 > -dy:
                    err -= dy
                    x0 += sx
                if e2 < dx:
                    err += dx
                    y0 += sy
                    
        # Map gen index to col, and cd value to row
        def get_coords(idx, val):
            if len(generations) > 1:
                x = int(idx * (width - 1) / (len(generations) - 1))
            else:
                x = width // 2
            if ymax > ymin:
                y = int((val - ymin) / (ymax - ymin) * (height - 1))
                y = max(0, min(height - 1, y))
            else:
                y = height // 2
            return x, y
            
        # Draw mean_cds line and vertices
        coords_mean = []
        for idx, val in enumerate(mean_cds):
            if val < 99.0:
                coords_mean.append(get_coords(idx, val))
            else:
                coords_mean.append(None)
                
        for i in range(len(coords_mean) - 1):
            p1 = coords_mean[i]
            p2 = coords_mean[i+1]
            if p1 is not None and p2 is not None:
                draw_line(p1[0], p1[1], p2[0], p2[1], "·", "blue")
                
        for pt in coords_mean:
            if pt is not None:
                grid[pt[1]][pt[0]] = ("x", "bold blue")
                
        # Draw best_cds line and vertices
        coords_best = []
        for idx, val in enumerate(best_cds):
            if val < 99.0:
                coords_best.append(get_coords(idx, val))
            else:
                coords_best.append(None)
                
        for i in range(len(coords_best) - 1):
            p1 = coords_best[i]
            p2 = coords_best[i+1]
            if p1 is not None and p2 is not None:
                draw_line(p1[0], p1[1], p2[0], p2[1], "─", "green")
                
        for pt in coords_best:
            if pt is not None:
                grid[pt[1]][pt[0]] = ("●", "bold green")
                
        # Construct the final string with Y-axis labels
        lines = []
        for r in reversed(range(height)):
            y_val = ymin + r * (ymax - ymin) / (height - 1) if height > 1 else ymin
            row_str = f"[dim]{y_val:6.4f} │[/dim] "
            for c in range(width):
                char, style = grid[r][c]
                if style:
                    row_str += f"[{style}]{char}[/{style}]"
                else:
                    row_str += char
            lines.append(row_str)
            
        # Add X-axis
        x_axis_line = "[dim]" + " " * 7 + "└──" + "─" * width + "[/dim]"
        lines.append(x_axis_line)
        
        # Add X-axis labels (Generations)
        if len(generations) > 0:
            first_gen = generations[0]
            last_gen = generations[-1]
            label_start = f"Gen {first_gen}"
            label_end = f"Gen {last_gen}"
            padding_len = width - len(label_start) - len(label_end) + 2
            if padding_len > 0:
                x_labels = "[dim]" + " " * 9 + label_start + " " * padding_len + label_end + "[/dim]"
            else:
                x_labels = "[dim]" + " " * 9 + f"Gen {first_gen} ... {last_gen}" + "[/dim]"
            lines.append(x_labels)
            
        # Add legend
        legend = "         Legend: [bold green]●[/bold green] Best Cd  [bold blue]x[/bold blue] Mean Cd"
        lines.append(legend)
        
        return "\n".join(lines)

    def _update_layout(self):
        if not self.live:
            return
            
        from rich.panel import Panel
        from rich.table import Table
        
        # 1. Header panel
        cuda_info = "CUDA (Active)" if torch.cuda.is_available() else "CPU"
        self.layout["header"].update(
            Panel(
                f"[bold cyan]🧠 GNN AERODYNAMIC DESIGN OPTIMIZER[/bold cyan] | Hardware: [green]{cuda_info}[/green] | Spline Nodes: [yellow]{self.orchestrator.num_nodes}[/yellow]",
                style="bold white"
            )
        )
        
        # 2. Stats panel (static information)
        total_epochs = getattr(self.orchestrator, "max_generations", "N/A")
        epoch_str = f"{self.orchestrator._current_epoch}/{total_epochs}"
        
        total_candidates = getattr(self.orchestrator, "popsize", "N/A")
        if total_candidates == "N/A" and hasattr(self.orchestrator, "optimizer") and self.orchestrator.optimizer is not None:
            total_candidates = getattr(self.orchestrator.optimizer, "popsize", "N/A")
        
        candidate_num = self.orchestrator.current_candidate + 1 if hasattr(self.orchestrator, "current_candidate") else 0
        candidate_str = f"{candidate_num}/{total_candidates}" if hasattr(self.orchestrator, "current_candidate") else "N/A"
        
        # Get study directory name
        study_dir_name = self.orchestrator.study_dir.name if hasattr(self.orchestrator, "study_dir") else "N/A"

        # Get learning rate (CMA-ES step size)
        sigma_val = "N/A"
        if hasattr(self.orchestrator, "optimizer") and self.orchestrator.optimizer is not None:
            sigma_val = f"{self.orchestrator.optimizer.es.sigma:.6f}"
            
        # Time per epoch
        elapsed_epoch = "--"
        if self._epoch_start_time is not None:
            elapsed_sec = time.time() - self._epoch_start_time
            elapsed_epoch = f"{elapsed_sec:.1f}s"

        # Calculate statistics for candidate and epoch times
        cand_times = getattr(self.orchestrator, "candidate_times", [])
        if cand_times:
            avg_cand = np.mean(cand_times)
            var_cand = np.var(cand_times)
            cand_time_str = f"{avg_cand:.1f}s (var: {var_cand:.2f}s²)"
        else:
            cand_time_str = "Waiting..."

        epoch_times = getattr(self.orchestrator, "epoch_times", [])
        if epoch_times:
            avg_epoch = np.mean(epoch_times)
            var_epoch = np.var(epoch_times)
            epoch_time_str = f"{avg_epoch:.1f}s (var: {var_epoch:.2f}s²)"
        else:
            epoch_time_str = "Waiting..."

        # Estimated remaining time to finish the simulation
        eta_str = "Estimating..."
        if total_epochs != "N/A" and total_candidates != "N/A":
            curr_epoch = self.orchestrator._current_epoch
            curr_cand = getattr(self.orchestrator, "current_candidate", 0)
            completed_cands_prev_epochs = max(0, curr_epoch - 1) * total_candidates
            total_cands_overall = total_epochs * total_candidates
            cands_so_far = completed_cands_prev_epochs + curr_cand
            remaining_cands = max(0, total_cands_overall - cands_so_far)
            
            if cand_times:
                avg_cand = np.mean(cand_times)
                if epoch_times:
                    avg_epoch = np.mean(epoch_times)
                    epoch_overhead = max(0.0, avg_epoch - total_candidates * avg_cand)
                else:
                    epoch_overhead = 0.0
                
                remaining_epochs = max(0, total_epochs - (curr_epoch - 1))
                total_eta_seconds = remaining_cands * avg_cand + remaining_epochs * epoch_overhead
                
                def format_time(seconds: float) -> str:
                    if seconds < 0:
                        return "0s"
                    if seconds < 60:
                        return f"{seconds:.1f}s"
                    minutes = int(seconds // 60)
                    sec = seconds % 60
                    if minutes < 60:
                        return f"{minutes}m {int(sec)}s"
                    hours = int(minutes // 60)
                    minutes = minutes % 60
                    return f"{hours}h {minutes}m {int(sec)}s"
                
                eta_str = format_time(total_eta_seconds)
            
        # Best drag coefficient overall found so far (never inf)
        best_cd_overall = "N/A"
        if hasattr(self.orchestrator, "best_cd") and self.orchestrator.best_cd < 99.0:
            best_cd_overall = f"{self.orchestrator.best_cd:.6f}"
            
        # Last Generation metrics
        last_gen_best_cd = "N/A"
        last_gen_mean_cd = "N/A"
        if hasattr(self.orchestrator, "history_best_cd") and self.orchestrator.history_best_cd:
            last_gen_best_cd = f"{self.orchestrator.history_best_cd[-1]:.6f}"
        if hasattr(self.orchestrator, "history_mean_cd") and self.orchestrator.history_mean_cd:
            last_gen_mean_cd = f"{self.orchestrator.history_mean_cd[-1]:.6f}"
            
        stats_table = Table.grid(padding=(0, 1))
        stats_table.add_column(style="bold cyan", justify="right")
        stats_table.add_column(style="white")
        stats_table.add_row("Study Folder:  ", study_dir_name)
        stats_table.add_row("Current Epoch:  ", epoch_str)
        stats_table.add_row("Active Candidate:  ", candidate_str)
        stats_table.add_row("CMA-ES Sigma (LR):  ", sigma_val)
        stats_table.add_row("Epoch Duration:  ", elapsed_epoch)
        stats_table.add_row("Avg Candidate Time:  ", cand_time_str)
        stats_table.add_row("Avg Epoch Time:  ", epoch_time_str)
        stats_table.add_row("Est. Time Remaining:  ", eta_str)
        stats_table.add_row("Best Drag (Cd) Overall:  ", best_cd_overall)
        stats_table.add_row("Last Gen Best Cd:  ", last_gen_best_cd)
        stats_table.add_row("Last Gen Mean Cd:  ", last_gen_mean_cd)
        
        self.layout["stats"].update(
            Panel(
                stats_table,
                title="[bold yellow]Optimization Stats[/bold yellow]",
                border_style="yellow"
            )
        )
        
        # 2b. Geometry Preview Panel (Left panel, stacked vertically, with pagination and dynamic resizing)
        term_height = 24
        if hasattr(self, "console") and self.console:
            term_height = self.console.height
            
        panel_width = 32
        if hasattr(self, "console") and self.console:
            panel_width = self.console.width * 2 // 5
            
        dataset_size = len(self.orchestrator.training_dataset) if hasattr(self.orchestrator, "training_dataset") else 4
        
        # Adjust dynamic panel height dynamically based on dataset_size
        self.layout["dynamic"].size = min(10, dataset_size + 3)
        
        # Calculate dynamic width and height to preserve physical aspect ratio (AR = xlength / ylength)
        xlength = 10.0
        ylength = 2.0
        if hasattr(self.orchestrator, "domain_bounds") and self.orchestrator.domain_bounds:
            xlength = float(self.orchestrator.domain_bounds.get("xlength", 10.0))
            ylength = float(self.orchestrator.domain_bounds.get("ylength", 2.0))
        ar_physical = xlength / ylength
        
        # Terminal character cell aspect ratio (typically 0.5)
        char_ar = 0.5
        max_case_w = max(12, panel_width - 4)
        
        # Maximize h [3, 4, 5] while staying within max_case_w and minimizing AR difference
        best_w = max_case_w
        best_h = 4
        min_ar_diff = float("inf")
        
        for h in [3, 4, 5]:
            ideal_w = int(h * ar_physical / char_ar)
            if ideal_w <= max_case_w:
                ar_diff = abs((ideal_w / h) * char_ar - ar_physical)
                if ar_diff <= min_ar_diff:
                    min_ar_diff = ar_diff
                    best_w = ideal_w
                    best_h = h
            else:
                ar_diff = abs((max_case_w / h) * char_ar - ar_physical)
                if ar_diff <= min_ar_diff:
                    min_ar_diff = ar_diff
                    best_w = max_case_w
                    best_h = h
                    
        case_w = best_w
        case_height = best_h
        
        # Height of geometry_preview layout is H = term_height - 3 - 15 - 2 = term_height - 20
        H = term_height - 20
        # Each vertical case takes: 1 line header + case_height lines mask + 1 line padding/margin = case_height + 2 lines
        row_height = case_height + 2
        cases_per_page = max(1, H // row_height)
        
        num_pages = (dataset_size + cases_per_page - 1) // cases_per_page
        
        # Cycle pages every 4 seconds
        current_page = 0
        if num_pages > 1:
            current_page = int(time.time() / 4) % num_pages
            
        start_idx = current_page * cases_per_page
        end_idx = min(dataset_size, start_idx + cases_per_page)
        
        geom_table = Table(box=None, padding=(0, 0), show_header=False)
        geom_table.add_column(justify="center")
        
        for i in range(start_idx, end_idx):
            pgm_path = self.orchestrator.workspace_base / f"run_{i}" / "geometry.pgm"
            mask = self._read_pgm_mask(pgm_path)
            renderable = self._render_ascii_mask(mask, width=case_w, height=case_height)
            
            geom_table.add_row(f"[bold cyan]Case {i + 1}[/bold cyan]")
            geom_table.add_row(renderable)
            geom_table.add_row("")  # Empty line separator
            
        title_str = f"[bold cyan]Geometry Previews (Best / Active)[/bold cyan]"
        if num_pages > 1:
            title_str = f"[bold cyan]Geometry Previews (Page {current_page + 1}/{num_pages}) (Best / Active)[/bold cyan]"
            
        self.layout["geometry_preview"].update(
            Panel(
                geom_table,
                title=title_str,
                border_style="cyan"
            )
        )
        
        # 3. Dynamic panel (progress of all simulations running in parallel)
        dynamic_table = Table(box=None, header_style="bold magenta")
        dynamic_table.add_column("Case ID", style="bold white")
        dynamic_table.add_column("Status", justify="center")
        dynamic_table.add_column("Progress Bar", ratio=2)
        dynamic_table.add_column("Percentage", justify="right")
        
        for task_idx, task_name in enumerate(self.tasks):
            progress_val, status_str = self.progress_data.get(task_idx, (0.0, "Queued..."))
            
            if status_str == "success":
                status_formatted = "[green]● SUCCESS[/green]"
            elif status_str == "failed":
                status_formatted = "[red]● FAILED[/red]"
            elif "Simulating" in status_str:
                status_formatted = "[yellow]○ RUNNING[/yellow]"
            else:
                status_formatted = f"[blue]◌ {status_str}[/blue]"
                
            pct = int(progress_val * 100)
            bar_cols = 15
            filled_cols = int(progress_val * bar_cols)
            bar_str = "█" * filled_cols + "░" * (bar_cols - filled_cols)
            progress_bar = f"[cyan]{bar_str}[/cyan]"
            
            dynamic_table.add_row(
                task_name,
                status_formatted,
                progress_bar,
                f"{pct}%"
            )
            
        self.layout["dynamic"].update(
            Panel(
                dynamic_table,
                title="[bold magenta]Live Simulation Monitor[/bold magenta]",
                border_style="magenta"
            )
        )

        # 4. Drag Coefficient Evolution plot panel
        term_width = 80
        term_height = 24
        if hasattr(self, "console") and self.console:
            term_width = self.console.width
            term_height = self.console.height
            
        plot_width = max(30, (term_width * 3 // 5) - 15)
        plot_height = max(5, min(12, term_height - 3 - 9 - 6))
        
        plot_content = self._render_ascii_plot(width=plot_width, height=plot_height)
        
        self.layout["evolution_plot"].update(
            Panel(
                plot_content,
                title="[bold green]Drag Coefficient Evolution (Mean & Best)[/bold green]",
                border_style="green"
            )
        )