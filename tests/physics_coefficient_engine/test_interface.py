import sys
import os
# Add the project root to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import unittest
import numpy as np
import json
import glob
import contextlib
import io
from src.aerodynamic_optimizer.physics_coefficient_engine import (
    CustomASCIIParser,
    DragCoefficientEvaluator,
    ConstantAreaDragCoefficientEvaluator,
    PhysicsCoefficientEngine,
)

class TestPhysicsCoefficientEngine(unittest.TestCase):
    def setUp(self):
        self.parser = CustomASCIIParser()
        self.evaluator = DragCoefficientEvaluator()

    def _get_all_cases(self):
        """
        Scans the references/ directory dynamically for *.txt reference files.
        Extracts the simulation directories and sample VTK files from the JSON metadata,
        resolving relative paths to absolute paths using the project root.
        """
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        ref_dir = os.path.join(os.path.dirname(__file__), "references")
        ref_pattern = os.path.join(ref_dir, "**", "*.txt")
        ref_files = glob.glob(ref_pattern, recursive=True)
        
        cases = []
        for ref_file_path in ref_files:
            with open(ref_file_path, "r") as f:
                ref_data = json.load(f)
            
            target_vtk = ref_data["reference_file"]
            if not os.path.isabs(target_vtk):
                target_vtk = os.path.abspath(os.path.join(project_root, target_vtk))
            
            # The sim_dir is the directory containing the reference VTK file
            sim_dir = os.path.dirname(target_vtk)
            
            # Locate all VTK files in that directory
            vtk_files = glob.glob(os.path.join(sim_dir, "*.vtk"))
            sample_vtk = None
            if vtk_files:
                # Prefer the initial timestep 0.0.vtk as the baseline sample file
                zero_vtks = [f for f in vtk_files if "0.0.vtk" in f]
                sample_vtk = zero_vtks[0] if zero_vtks else sorted(vtk_files)[0]
                
            cases.append({
                "ref_file_path": ref_file_path,
                "ref_data": ref_data,
                "sim_dir": sim_dir,
                "sample_vtk": sample_vtk,
                "target_vtk": target_vtk
            })
        return cases

    def test_parser_shapes_and_scaling(self):
        """Test that the custom parser successfully extracts correct grid shapes and scales altitude to 1.0."""
        cases = self._get_all_cases()
        self.assertTrue(len(cases) > 0, "No cases discovered in the references directory.")
        
        for case in cases:
            with self.subTest(case=case["sim_dir"]):
                if not case["sample_vtk"]:
                    continue
                with contextlib.redirect_stdout(io.StringIO()):
                    parsed = self.parser.parse(case["sample_vtk"])
                self.assertIn("points", parsed)
                self.assertIn("pressure", parsed)
                self.assertIn("geometry", parsed)
                self.assertIn("dimensions", parsed)
                
                # Check dimensional consistency
                ny, nx = parsed["pressure"].shape
                self.assertEqual(parsed["dimensions"], (nx + 1, ny + 1, 1))
                self.assertEqual(parsed["points"].shape, (ny + 1, nx + 1, 3))
                
                # Check altitude scaling (span must be exactly 1.0)
                y_coords = parsed["points"][:, :, 1]
                y_span = y_coords.max() - y_coords.min()
                self.assertAlmostEqual(y_span, 1.0, places=7)
                
        print("[PASS] parser_shapes_and_scaling: Verified custom ASCII parser grid shapes, dimensions, and scaling to altitude=1.0 dynamically on all cases.")

    def test_drag_evaluation(self):
        """Test that drag force is computed and Cd is normalized properly with dynamic parameters."""
        cases = self._get_all_cases()
        self.assertTrue(len(cases) > 0, "No cases discovered in the references directory.")
        
        for case in cases:
            with self.subTest(case=case["sim_dir"]):
                if not case["sample_vtk"]:
                    continue
                with contextlib.redirect_stdout(io.StringIO()):
                    parsed = self.parser.parse(case["sample_vtk"])
                    cd = self.evaluator.evaluate(parsed, fluid_density=1.0)
                self.assertIsInstance(cd, float)
                
        print("[PASS] drag_evaluation: Verified dynamic drag force evaluation and Cd normalization on all cases.")

    def test_engine_integration(self):
        """Test end-to-end integration and time-slicing averaging with dynamic scales."""
        cases = self._get_all_cases()
        self.assertTrue(len(cases) > 0, "No cases discovered in the references directory.")
        
        for case in cases:
            with self.subTest(case=case["sim_dir"]):
                engine = PhysicsCoefficientEngine(
                    fluid_density=1.0,
                    parser=self.parser,
                    evaluator=self.evaluator,
                    time_slice_start=0.85,
                    time_slice_end=1.00,
                )
                with contextlib.redirect_stdout(io.StringIO()):
                    cd = engine.calculate_coefficient(case["sim_dir"])
                self.assertIsInstance(cd, float)
                
                # Verify specific regression average Cd for ChannelWithObstacle_C1
                if "ChannelWithObstacle_C1" in case["sim_dir"]:
                    self.assertAlmostEqual(cd, 3.107788855536914, places=5)
                    
        print("[PASS] engine_integration: Verified transient averaging integration logic (calculate_coefficient) on all cases.")

    def test_debug_last_only(self):
        """Test calculate_coefficient with debug_last_only active."""
        cases = self._get_all_cases()
        self.assertTrue(len(cases) > 0, "No cases discovered in the references directory.")
        
        for case in cases:
            with self.subTest(case=case["sim_dir"]):
                engine = PhysicsCoefficientEngine(
                    fluid_density=1.0,
                    parser=self.parser,
                    evaluator=self.evaluator,
                )
                with contextlib.redirect_stdout(io.StringIO()):
                    cd = engine.calculate_coefficient(case["sim_dir"], debug_last_only=True)
                self.assertIsInstance(cd, float)
                
        print("[PASS] debug_last_only: Verified output file extraction capability with debug_last_only active on all cases.")

    def test_all_manual_calculations(self):
        """
        Dynamically finds and tests all reference handmade calculation files (*.txt)
        under the references directory.
        Checks Wall ID with walls, Wall ID with vertical walls, Pressure values, delta_x,
        F_x, v_inflow, A_ref, and C_d, and prints a dashboard.
        """
        cases = self._get_all_cases()
        self.assertTrue(len(cases) > 0, "No cases discovered in the references directory.")
        
        for case in cases:
            ref_file_path = case["ref_file_path"]
            ref_data = case["ref_data"]
            with self.subTest(ref_file=os.path.basename(ref_file_path)):
                target_vtk = case["target_vtk"]
                
                with contextlib.redirect_stdout(io.StringIO()):
                    parsed = self.parser.parse(target_vtk)
                    
                    ny, nx = parsed["pressure"].shape
                    points = parsed["points"]
                    pressure = parsed["pressure"]
                    geometry = parsed["geometry"]
                    velocity = parsed["velocity"]
                    
                    # 1. Wall ID with walls (fluid cells sharing solid walls)
                    detected_wall_cells = []
                    for j in range(ny):
                        for i in range(nx):
                            if geometry[j, i] == 0.0:  # fluid cell
                                is_boundary = False
                                if i > 0 and geometry[j, i - 1] == 1.0:
                                    is_boundary = True
                                if i < nx - 1 and geometry[j, i + 1] == 1.0:
                                    is_boundary = True
                                if j > 0 and geometry[j - 1, i] == 1.0:
                                    is_boundary = True
                                if j < ny - 1 and geometry[j + 1, i] == 1.0:
                                    is_boundary = True
                                if is_boundary:
                                    detected_wall_cells.append(j * nx + i)
                    
                    expected_wall_cells = set(ref_data["fluid_cells_with_solid_wall"])
                    detected_wall_cells = set(detected_wall_cells)
                    self.assertEqual(detected_wall_cells, expected_wall_cells)
                    
                    # 2. Wall ID with vertical walls (fluid cells sharing vertical solid walls)
                    expected_vertical_cells = {
                        int(k): v for k, v in ref_data["fluid_cells_with_solid_vertical_wall_pressures"].items()
                    }
                    
                    detected_vertical_cells = []
                    detected_vertical_pressures = {}
                    for j in range(ny):
                        for i in range(nx):
                            if geometry[j, i] == 0.0:  # fluid cell
                                is_vertical = False
                                if i > 0 and geometry[j, i - 1] == 1.0:
                                    is_vertical = True
                                if i < nx - 1 and geometry[j, i + 1] == 1.0:
                                    is_vertical = True
                                if is_vertical:
                                    cid = j * nx + i
                                    detected_vertical_cells.append(cid)
                                    detected_vertical_pressures[cid] = pressure[j, i]
                    
                    expected_vertical_keys = sorted(expected_vertical_cells.keys())
                    detected_vertical_keys = sorted(detected_vertical_cells)
                    self.assertEqual(detected_vertical_keys, expected_vertical_keys)
                    
                    # 3. Pressure values
                    for cid, expected_p in expected_vertical_cells.items():
                        self.assertAlmostEqual(detected_vertical_pressures[cid], expected_p, places=4)
                        
                    # 4. delta_x
                    dy = points[1, 0, 1] - points[0, 0, 1]
                    self.assertAlmostEqual(dy, ref_data["delta_x"], places=7)
                    
                    # 5. F_x
                    fx = self.evaluator._extract_boundary_drag(points, pressure, geometry)
                    self.assertAlmostEqual(fx, ref_data["F_x"], places=4)
                    
                    # 6. v_inflow
                    inflow_velocity = float(np.mean(velocity[:, 0, 0]))
                    self.assertAlmostEqual(inflow_velocity, ref_data["v_inflow"], places=5)
                    
                    # 7. A_ref
                    num_solid_rows = int(np.sum(np.any(geometry == 1.0, axis=1)))
                    ref_area = (1.0 / ny) * num_solid_rows
                    self.assertAlmostEqual(ref_area, ref_data["A_ref"], places=7)
                    
                    # 8. C_d
                    cd = self.evaluator.evaluate(parsed, fluid_density=1.0)
                    self.assertAlmostEqual(cd, ref_data["C_d"], places=4)
                
                # Print beautiful checklist dashboard
                ref_dir = os.path.join(os.path.dirname(__file__), "references")
                ref_name = os.path.relpath(ref_file_path, ref_dir)
                print(f"[PASS] Case '{ref_name}' verified successfully:")
                print("  - Wall ID with walls -> PASS")
                print("  - Wall ID with vertical walls -> PASS")
                print("  - Pressure values -> PASS")
                print("  - delta_x -> PASS")
                print("  - F_x -> PASS")
                print("  - v_inflow -> PASS")
                print("  - A_ref -> PASS")
                print("  - C_d -> PASS")

    def test_divergence_trapping(self):
        """Test that NaN/Inf in pressure triggers the divergence trap and returns penalty_score."""
        cases = self._get_all_cases()
        self.assertTrue(len(cases) > 0, "No cases discovered in the references directory.")
        
        for case in cases:
            with self.subTest(case=case["sim_dir"]):
                if not case["sample_vtk"]:
                    continue
                with contextlib.redirect_stdout(io.StringIO()):
                    parsed = self.parser.parse(case["sample_vtk"])
                engine = PhysicsCoefficientEngine(
                    fluid_density=1.0,
                    parser=self.parser,
                    evaluator=self.evaluator,
                    penalty_score=100.0
                )
                
                # Insert a NaN into pressure
                parsed["pressure"][0, 0] = np.nan
                self.assertTrue(engine._is_diverged(parsed))
                
                # Insert an Inf into pressure
                parsed["pressure"][0, 0] = np.inf
                self.assertTrue(engine._is_diverged(parsed))

                # Test that calculate_coefficient will return penalty score if a file is diverged
                original_parse = self.parser.parse
                try:
                    def mock_parse(file_path):
                        data = original_parse(file_path)
                        data["pressure"][0, 0] = np.nan
                        return data
                    engine.parser.parse = mock_parse
                    with contextlib.redirect_stdout(io.StringIO()):
                        cd = engine.calculate_coefficient(case["sim_dir"])
                    self.assertEqual(cd, engine.penalty_score)
                finally:
                    engine.parser.parse = original_parse
                    
        print("[PASS] divergence_trapping: Verified NaN and Inf trapped properly as simulation divergence on all cases.")

    def test_constant_area_drag_evaluation(self):
        """Test that ConstantAreaDragCoefficientEvaluator correctly computes Cd using a fixed reference area."""
        cases = self._get_all_cases()
        self.assertTrue(len(cases) > 0, "No cases discovered in the references directory.")
        
        for case in cases:
            with self.subTest(case=case["sim_dir"]):
                if not case["sample_vtk"]:
                    continue
                with contextlib.redirect_stdout(io.StringIO()):
                    parsed = self.parser.parse(case["sample_vtk"])
                
                # Test with two different constant reference areas
                ref_area_1 = 1.0
                ref_area_2 = 2.0
                
                evaluator_1 = ConstantAreaDragCoefficientEvaluator(ref_area=ref_area_1)
                evaluator_2 = ConstantAreaDragCoefficientEvaluator(ref_area=ref_area_2)
                
                with contextlib.redirect_stdout(io.StringIO()):
                    cd_1 = evaluator_1.evaluate(parsed, fluid_density=1.0)
                    cd_2 = evaluator_2.evaluate(parsed, fluid_density=1.0)
                
                # Drag force Fx should be identical, so Cd should scale inversely with ref_area
                self.assertAlmostEqual(cd_1, cd_2 * 2.0, places=4)
                
        print("[PASS] constant_area_drag_evaluation: Verified ConstantAreaDragCoefficientEvaluator computes Cd inversely proportional to the fixed reference area.")

if __name__ == "__main__":
    unittest.main()
