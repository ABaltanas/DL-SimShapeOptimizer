import contextlib
import glob
import io
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aerodynamic_optimizer.contracts import FlowFrame, SimulationOutput
from aerodynamic_optimizer.physics_coefficient_engine import (
    PhysicsCoefficientEngine,
    get_physics_engine_for_study,
)
from aerodynamic_optimizer.simulation_engine.solvers import (
    FluidchenSolver,
    SU2Solver,
)


class TestPhysicsCoefficientEngine(unittest.TestCase):
    def setUp(self):
        self.fluidchen_solver = FluidchenSolver()
        self.engine = PhysicsCoefficientEngine(
            fluid_density=1.0,
            solver=self.fluidchen_solver,
        )

    def _get_all_cases(self):
        """Scan references/ for *.txt gold-standard benchmark cases."""
        project_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..")
        )
        ref_dir = os.path.join(os.path.dirname(__file__), "references")
        ref_files = glob.glob(os.path.join(ref_dir, "**", "*.txt"), recursive=True)

        cases = []
        for ref_file_path in ref_files:
            with open(ref_file_path, "r", encoding="utf-8") as f:
                ref_data = json.load(f)

            target_vtk = ref_data["reference_file"]
            if not os.path.isabs(target_vtk):
                target_vtk = os.path.abspath(os.path.join(project_root, target_vtk))

            sim_dir = os.path.dirname(target_vtk)
            vtk_files = glob.glob(os.path.join(sim_dir, "*.vtk"))
            sample_vtk = None
            if vtk_files:
                zero_vtks = [f for f in vtk_files if "0.0.vtk" in f]
                sample_vtk = zero_vtks[0] if zero_vtks else sorted(vtk_files)[0]

            cases.append(
                {
                    "ref_file_path": ref_file_path,
                    "ref_data": ref_data,
                    "sim_dir": sim_dir,
                    "sample_vtk": sample_vtk,
                    "target_vtk": target_vtk,
                }
            )
        return cases

    def test_parser_shapes_and_scaling(self):
        """Verify FluidchenSolver.parse_vtk_file extracts shapes and scales y-span to 1.0."""
        cases = self._get_all_cases()
        self.assertTrue(len(cases) > 0, "No cases discovered in references directory.")

        for case in cases:
            with self.subTest(case=case["sim_dir"]):
                if not case["sample_vtk"]:
                    continue
                frame = self.fluidchen_solver.parse_vtk_file(case["sample_vtk"])
                self.assertIsInstance(frame, FlowFrame)
                self.assertIsNotNone(frame.points)
                self.assertIsNotNone(frame.pressure)
                self.assertIsNotNone(frame.geometry)

                ny, nx = frame.pressure.shape
                self.assertEqual(frame.points.shape, (ny + 1, nx + 1, 3))

                y_coords = frame.points[:, :, 1]
                y_span = y_coords.max() - y_coords.min()
                self.assertAlmostEqual(y_span, 1.0, places=7)

    def test_drag_evaluation(self):
        """Verify single-frame Cd evaluation via PhysicsCoefficientEngine.evaluate_frame."""
        cases = self._get_all_cases()
        self.assertTrue(len(cases) > 0)

        for case in cases:
            with self.subTest(case=case["sim_dir"]):
                if not case["sample_vtk"]:
                    continue
                frame = self.fluidchen_solver.parse_vtk_file(case["sample_vtk"])
                cd = self.engine.evaluate_frame(frame)
                self.assertIsInstance(cd, float)

    def test_engine_integration(self):
        """Verify end-to-end FluidchenSolver.read_results -> PhysicsCoefficientEngine.compute_cd."""
        cases = self._get_all_cases()
        self.assertTrue(len(cases) > 0)

        for case in cases:
            with self.subTest(case=case["sim_dir"]):
                engine = PhysicsCoefficientEngine(
                    fluid_density=1.0,
                    time_slice_start=0.85,
                    time_slice_end=1.00,
                    solver=self.fluidchen_solver,
                )
                cd = engine.calculate_coefficient(case["sim_dir"])
                self.assertIsInstance(cd, float)

                if "ChannelWithObstacle_C1" in case["sim_dir"]:
                    self.assertAlmostEqual(cd, 3.107788855536914, places=5)

    def test_debug_last_only(self):
        """Verify debug_last_only writes pressure.txt and geometry.txt."""
        cases = self._get_all_cases()
        self.assertTrue(len(cases) > 0)

        for case in cases:
            with self.subTest(case=case["sim_dir"]):
                with tempfile.TemporaryDirectory() as tmp_debug_dir:
                    cd = self.engine.calculate_coefficient(
                        case["sim_dir"],
                        debug_last_only=True,
                        debug_output_dir=tmp_debug_dir,
                    )
                    self.assertIsInstance(cd, float)
                    self.assertTrue((Path(tmp_debug_dir) / "pressure.txt").exists())
                    self.assertTrue((Path(tmp_debug_dir) / "geometry.txt").exists())

    def test_all_manual_calculations(self):
        """Verify gold-standard hand-calculated benchmark quantities on all reference cases."""
        cases = self._get_all_cases()
        self.assertTrue(len(cases) > 0)

        for case in cases:
            ref_file_path = case["ref_file_path"]
            ref_data = case["ref_data"]
            with self.subTest(ref_file=os.path.basename(ref_file_path)):
                frame = self.fluidchen_solver.parse_vtk_file(case["target_vtk"])
                ny, nx = frame.pressure.shape
                points = frame.points
                pressure = frame.pressure
                geometry = frame.geometry
                velocity = frame.velocity

                detected_wall_cells = set()
                for j in range(ny):
                    for i in range(nx):
                        if geometry[j, i] == 0.0:
                            if (
                                (i > 0 and geometry[j, i - 1] == 1.0)
                                or (i < nx - 1 and geometry[j, i + 1] == 1.0)
                                or (j > 0 and geometry[j - 1, i] == 1.0)
                                or (j < ny - 1 and geometry[j + 1, i] == 1.0)
                            ):
                                detected_wall_cells.add(j * nx + i)

                self.assertEqual(
                    detected_wall_cells,
                    set(ref_data["fluid_cells_with_solid_wall"]),
                )

                expected_vertical_cells = {
                    int(k): v
                    for k, v in ref_data[
                        "fluid_cells_with_solid_vertical_wall_pressures"
                    ].items()
                }
                detected_vertical_pressures = {}
                for j in range(ny):
                    for i in range(nx):
                        if geometry[j, i] == 0.0 and (
                            (i > 0 and geometry[j, i - 1] == 1.0)
                            or (i < nx - 1 and geometry[j, i + 1] == 1.0)
                        ):
                            detected_vertical_pressures[j * nx + i] = pressure[j, i]

                self.assertEqual(
                    sorted(detected_vertical_pressures.keys()),
                    sorted(expected_vertical_cells.keys()),
                )
                for cid, expected_p in expected_vertical_cells.items():
                    self.assertAlmostEqual(
                        detected_vertical_pressures[cid], expected_p, places=4
                    )

                dy = points[1, 0, 1] - points[0, 0, 1]
                self.assertAlmostEqual(dy, ref_data["delta_x"], places=7)

                fx = self.engine._extract_boundary_drag(points, pressure, geometry)
                self.assertAlmostEqual(fx, ref_data["F_x"], places=4)

                inflow_velocity = float(np.mean(velocity[:, 0, 0]))
                self.assertAlmostEqual(inflow_velocity, ref_data["v_inflow"], places=5)

                num_solid_rows = int(np.sum(np.any(geometry == 1.0, axis=1)))
                ref_area = (1.0 / ny) * num_solid_rows
                self.assertAlmostEqual(ref_area, ref_data["A_ref"], places=7)

                cd = self.engine.evaluate_frame(frame)
                self.assertAlmostEqual(cd, ref_data["C_d"], places=4)

    def test_divergence_trapping(self):
        """Verify NaN/Inf pressure frames return penalty_score via SimulationOutput."""
        cases = self._get_all_cases()
        self.assertTrue(len(cases) > 0)

        for case in cases:
            with self.subTest(case=case["sim_dir"]):
                if not case["sample_vtk"]:
                    continue
                frame = self.fluidchen_solver.parse_vtk_file(case["sample_vtk"])

                nan_pressure = frame.pressure.copy()
                nan_pressure[0, 0] = np.nan
                nan_output = SimulationOutput(
                    status="success",
                    output_dir=Path(case["sim_dir"]),
                    flow_frames=[
                        FlowFrame(
                            points=frame.points,
                            pressure=nan_pressure,
                            velocity=frame.velocity,
                            geometry=frame.geometry,
                        )
                    ],
                )
                self.assertEqual(self.engine.compute_cd(nan_output), 100.0)

                inf_pressure = frame.pressure.copy()
                inf_pressure[0, 0] = np.inf
                inf_output = SimulationOutput(
                    status="success",
                    output_dir=Path(case["sim_dir"]),
                    flow_frames=[
                        FlowFrame(
                            points=frame.points,
                            pressure=inf_pressure,
                            velocity=frame.velocity,
                            geometry=frame.geometry,
                        )
                    ],
                )
                self.assertEqual(self.engine.compute_cd(inf_output), 100.0)

    def test_constant_area_drag_evaluation(self):
        """Verify fixed ref_area mode scales Cd inversely with ref_area."""
        cases = self._get_all_cases()
        self.assertTrue(len(cases) > 0)

        for case in cases:
            with self.subTest(case=case["sim_dir"]):
                if not case["sample_vtk"]:
                    continue
                frame = self.fluidchen_solver.parse_vtk_file(case["sample_vtk"])
                engine_1 = PhysicsCoefficientEngine(fluid_density=1.0, ref_area=1.0)
                engine_2 = PhysicsCoefficientEngine(fluid_density=1.0, ref_area=2.0)

                cd_1 = engine_1.evaluate_frame(frame)
                cd_2 = engine_2.evaluate_frame(frame)
                self.assertAlmostEqual(cd_1, cd_2 * 2.0, places=4)

    def test_su2_history_parser_and_drag_evaluator(self):
        """Verify SU2Solver.read_results + PhysicsCoefficientEngine.compute_cd + divergence trap."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            sim_dir = Path(tmp_dir)
            history_file = sim_dir / "history.csv"
            rows = ['"Inner_Iter","CD","CL"'] + [
                f"{i},{1.0 if i < 8 else (0.25 if i == 8 else 0.35)},0.0"
                for i in range(10)
            ]
            history_file.write_text("\n".join(rows) + "\n", encoding="utf-8")

            engine = PhysicsCoefficientEngine(
                time_slice_start=0.80,
                time_slice_end=1.00,
                penalty_score=100.0,
                solver=SU2Solver(),
            )
            cd = engine.calculate_coefficient(str(sim_dir))
            self.assertAlmostEqual(cd, 0.30, places=6)

            history_file.write_text(
                '"Inner_Iter","CD","CL"\n0,0.4,0.0\n1,nan,0.0\n',
                encoding="utf-8",
            )
            self.assertEqual(engine.calculate_coefficient(str(sim_dir)), 100.0)

    def test_get_physics_engine_for_study_selection(self):
        """Verify factory selects SU2 vs Fluidchen solver and ref_area mode."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            study_dir = Path(tmp_dir)
            (study_dir / "simulation").mkdir()

            fluidchen_engine = get_physics_engine_for_study(study_dir)
            self.assertIsInstance(fluidchen_engine.solver, FluidchenSolver)
            self.assertIsNone(fluidchen_engine.ref_area)

            const_engine = get_physics_engine_for_study(
                study_dir, evaluator_type="constant_area", ref_area=0.4
            )
            self.assertIsInstance(const_engine.solver, FluidchenSolver)
            self.assertAlmostEqual(const_engine.ref_area, 0.4)

            (study_dir / "simulation" / "case.cfg").write_text("ITER= 10\n")
            su2_engine = get_physics_engine_for_study(study_dir)
            self.assertIsInstance(su2_engine.solver, SU2Solver)


if __name__ == "__main__":
    unittest.main()
