"""End-to-end real-CFD pipeline test (requires C++ Fluidchen build)."""

import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest

from aerodynamic_optimizer.geometry_engine import GeometryEngine
from aerodynamic_optimizer.paths import (
    DEFAULT_DAT_TEMPLATE,
    FLUIDCHEN_BUILD_DIR,
    FLUIDCHEN_SOURCE_DIR,
)
from aerodynamic_optimizer.physics_coefficient_engine import PhysicsCoefficientEngine
from aerodynamic_optimizer.simulation_engine import (
    FluidchenSolver,
    LocalWorkspaceManager,
    MinimalistConsolePrinter,
    SimulationEngine,
)


def execute_pipeline() -> bool:
    """Execute geometry generation, real Fluidchen CFD simulation, and drag evaluation."""
    if not DEFAULT_DAT_TEMPLATE.exists():
        raise FileNotFoundError(f"Missing Fluidchen template: {DEFAULT_DAT_TEMPLATE}")

    with tempfile.TemporaryDirectory(prefix="pipeline_cfd_") as tmp_dir:
        workspaces_dir = Path(tmp_dir)
        run_dir = workspaces_dir / "run_0"
        run_dir.mkdir(parents=True, exist_ok=True)

        solver = FluidchenSolver(
            build_path=FLUIDCHEN_BUILD_DIR,
            source_path=FLUIDCHEN_SOURCE_DIR,
        )
        domain_bounds = solver.parse_domain_bounds(DEFAULT_DAT_TEMPLATE)

        payload = np.array([[2.8, 0.8], [3.2, 0.8], [3.2, 1.2], [2.8, 1.2]])
        constraint = np.array([[1.5, 0.3], [5.5, 0.3], [5.5, 1.7], [1.5, 1.7]])
        engine = GeometryEngine(
            payload_path=payload,
            domain_path=constraint,
            num_nodes=6,
            domain_bounds=domain_bounds,
        )
        radii = np.full(6, 5.0)
        engine.generate_geometry(radii, output_filename=str(run_dir / "geometry.pgm"))

        case_file = solver.prepare_case(
            workspace_dir=run_dir,
            template_path=DEFAULT_DAT_TEMPLATE,
            geometry_mask=engine.binary_mask,
            geometry_filename="geometry.pgm",
        )

        sim_engine = SimulationEngine(
            solver=solver,
            workspace_manager=LocalWorkspaceManager(
                input_patterns=solver.get_input_patterns()
            ),
            progress_printer=MinimalistConsolePrinter(),
            base_path=workspaces_dir,
            max_workers=os.cpu_count() or 2,
        )
        statuses = sim_engine.run_all_simulations()
        if statuses.get(str(run_dir)) != "success":
            return False

        out_dir = solver.get_output_dir(run_dir, case_file)
        physics = PhysicsCoefficientEngine(solver=solver)
        cd = physics.calculate_coefficient(str(out_dir))
        return bool(np.isfinite(cd) and cd > 0.0)


@pytest.mark.cfd
class TestPipeline(unittest.TestCase):
    def test_full_pipeline(self):
        """Execute Geometry, Simulation, and Physics stages sequentially."""
        self.assertTrue(
            execute_pipeline(),
            "Pipeline execution failed at one of the stages.",
        )


if __name__ == "__main__":
    unittest.main()
