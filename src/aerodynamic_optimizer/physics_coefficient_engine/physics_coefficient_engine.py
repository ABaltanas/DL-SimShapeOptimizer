"""Solver-agnostic aerodynamic drag coefficient evaluation engine.

Consumes standardized :class:`~aerodynamic_optimizer.contracts.SimulationOutput`
contracts produced by CFD solver wrappers (e.g. ``FluidchenSolver``, ``SU2Solver``).
"""

import os
from pathlib import Path
from typing import List, Optional, Union

import numpy as np

from aerodynamic_optimizer.contracts import FlowFrame, SimulationOutput
from aerodynamic_optimizer.simulation_engine.interfaces import BaseSimulationSolver
from aerodynamic_optimizer.simulation_engine.solvers.fluidchen_solver import (
    FluidchenSolver,
)
from aerodynamic_optimizer.simulation_engine.solvers.su2_solver import SU2Solver


class PhysicsCoefficientEngine:
    """Evaluates aerodynamic drag coefficient (Cd) from ``SimulationOutput`` contracts.

    Parameters
    ----------
    fluid_density : float, default 1.0
        Fluid density used to normalize boundary pressure drag.
    ref_area : float, optional
        Fixed reference frontal area. When ``None`` (default), the projected
        frontal area is computed dynamically from the obstacle geometry.
    time_slice_start : float, default 0.85
        Normalized start fraction of the steady-state averaging window.
    time_slice_end : float, default 1.00
        Normalized end fraction of the steady-state averaging window.
    penalty_score : float, default 100.0
        Penalty fitness returned when a simulation diverges or produces NaN/Inf.
    solver : BaseSimulationSolver, optional
        Solver wrapper used by :meth:`calculate_coefficient` to read output
        directories into ``SimulationOutput`` contracts.
    """

    def __init__(
        self,
        fluid_density: float = 1.0,
        ref_area: Optional[float] = None,
        time_slice_start: float = 0.85,
        time_slice_end: float = 1.00,
        penalty_score: float = 100.0,
        solver: Optional[BaseSimulationSolver] = None,
    ):
        self.fluid_density = float(fluid_density)
        self.ref_area = float(ref_area) if ref_area is not None else None
        self.time_slice_start = float(time_slice_start)
        self.time_slice_end = float(time_slice_end)
        self.penalty_score = float(penalty_score)
        self.solver = solver

    def compute_cd(
        self,
        sim_output: SimulationOutput,
        debug_output_dir: Optional[Union[str, Path]] = None,
    ) -> float:
        """Compute scalar drag coefficient (Cd) from a ``SimulationOutput`` contract."""
        if sim_output.status not in {"success", "skipped"} or sim_output.diverged:
            return self.penalty_score

        # 1. Direct drag time-series contract (e.g. SU2 history.csv)
        if sim_output.cd_series is not None:
            cd_series = np.asarray(sim_output.cd_series, dtype=np.float64)
            if (
                cd_series.size == 0
                or np.isnan(cd_series).any()
                or np.isinf(cd_series).any()
            ):
                return self.penalty_score
            coeff = float(np.mean(cd_series))
            if np.isnan(coeff) or np.isinf(coeff):
                return self.penalty_score
            return abs(coeff)

        # 2. Flow-field snapshot contract (e.g. Fluidchen VTK frames)
        if not sim_output.flow_frames:
            return self.penalty_score

        coefficients: List[float] = []
        for idx, frame in enumerate(sim_output.flow_frames):
            if debug_output_dir is not None and idx == len(sim_output.flow_frames) - 1:
                out_dir = Path(debug_output_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                if frame.pressure is not None:
                    np.savetxt(out_dir / "pressure.txt", frame.pressure, fmt="%.6e")
                if frame.geometry is not None:
                    np.savetxt(out_dir / "geometry.txt", frame.geometry, fmt="%d")

            if (
                frame.pressure is None
                or np.isnan(frame.pressure).any()
                or np.isinf(frame.pressure).any()
            ):
                return self.penalty_score

            coeff = self.evaluate_frame(frame)
            if np.isnan(coeff) or np.isinf(coeff):
                return self.penalty_score
            coefficients.append(coeff)

        if not coefficients:
            return self.penalty_score
        return float(np.mean(coefficients))

    def evaluate_frame(self, frame: FlowFrame) -> float:
        """Compute Cd for a single ``FlowFrame`` via boundary pressure integration."""
        if frame.pressure is None or frame.geometry is None:
            raise ValueError(
                "FlowFrame is missing required cell fields ('pressure' or 'geometry')."
            )

        if frame.velocity is not None:
            inflow_velocity = float(np.mean(frame.velocity[:, 0, 0]))
        else:
            inflow_velocity = 1.0

        ref_area = self._compute_ref_area(frame.points, frame.geometry)
        fx = self._extract_boundary_drag(frame.points, frame.pressure, frame.geometry)

        denominator = 0.5 * self.fluid_density * (inflow_velocity**2) * ref_area
        if denominator == 0.0:
            raise ZeroDivisionError(
                "Normalizing denominator is zero. Verify density, velocity, and "
                "active obstacle cells."
            )

        return abs(fx / denominator)

    def calculate_coefficient(
        self,
        simulation_dir: str,
        debug_last_only: bool = False,
        debug_output_dir: Optional[Union[str, Path]] = None,
    ) -> float:
        """Read ``simulation_dir`` via the configured solver and compute Cd."""
        sim_path = Path(simulation_dir)
        if not os.path.exists(simulation_dir):
            raise FileNotFoundError(
                f"Simulation output directory not found: {simulation_dir}"
            )

        solver = self.solver
        if solver is None:
            if (sim_path / "history.csv").is_file():
                solver = SU2Solver()
            else:
                solver = FluidchenSolver()

        sim_output = solver.read_results(
            output_dir=sim_path,
            time_slice_start=self.time_slice_start,
            time_slice_end=self.time_slice_end,
            last_only=debug_last_only,
        )
        return self.compute_cd(
            sim_output,
            debug_output_dir=debug_output_dir if debug_last_only else None,
        )

    def _compute_ref_area(self, points: np.ndarray, geometry: np.ndarray) -> float:
        """Return fixed ``ref_area`` if configured, else dynamic projected frontal area."""
        if self.ref_area is not None:
            return self.ref_area
        ny, _, _ = points.shape
        num_solid_rows = int(np.sum(np.any(geometry == 1.0, axis=1)))
        return (1.0 / (ny - 1)) * num_solid_rows

    @staticmethod
    def _extract_boundary_drag(
        points: np.ndarray,
        pressure: np.ndarray,
        geometry: np.ndarray,
    ) -> float:
        """Perform 2D surface integration of boundary pressures on vertical walls."""
        ny, nx = pressure.shape
        fx = 0.0

        for j in range(ny):
            for i in range(nx):
                if geometry[j, i] == 0.0:
                    if i > 0 and geometry[j, i - 1] == 1.0:
                        dy = points[j + 1, i, 1] - points[j, i, 1]
                        fx -= pressure[j, i] * dy
                    if i < nx - 1 and geometry[j, i + 1] == 1.0:
                        dy = points[j + 1, i, 1] - points[j, i, 1]
                        fx += pressure[j, i] * dy

        return fx


def get_physics_engine_for_study(
    study_dir: Path,
    evaluator_type: str = "variable_area",
    ref_area: Optional[float] = None,
    fluid_density: float = 1.0,
    time_slice_start: float = 0.85,
    time_slice_end: float = 1.00,
    penalty_score: float = 100.0,
) -> PhysicsCoefficientEngine:
    """Build the appropriate ``PhysicsCoefficientEngine`` for a study directory."""
    study_path = Path(study_dir)
    simulation_dir = study_path / "simulation"
    cfg_files = list(simulation_dir.glob("*.cfg")) or list(study_path.glob("*.cfg"))

    solver: BaseSimulationSolver = SU2Solver() if cfg_files else FluidchenSolver()
    effective_ref_area = (
        (1.0 if ref_area is None else ref_area)
        if (evaluator_type == "constant_area" and not cfg_files)
        else None
    )

    return PhysicsCoefficientEngine(
        fluid_density=fluid_density,
        ref_area=effective_ref_area,
        time_slice_start=time_slice_start,
        time_slice_end=time_slice_end,
        penalty_score=penalty_score,
        solver=solver,
    )
