import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np


from aerodynamic_optimizer.simulation_engine import (
    BaseProgressPrinter,
    BaseSimulationSolver,
    FluidchenSolver,
    LocalWorkspaceManager,
    SimulationEngine,
    SU2Solver,
)


class DummyProgressPrinter(BaseProgressPrinter):
    """Progress printer for test logging tracking."""

    def __init__(self):
        self.initialized = False
        self.progress_updates = []
        self.finalized = False

    def initialize_display(self, tasks):
        self.initialized = True

    def update_progress(self, task_id, progress, status):
        self.progress_updates.append((task_id, progress, status))

    def finalize_display(self):
        self.finalized = True


class MockSolver(BaseSimulationSolver):
    """Module-level mock solver to allow pickling in ProcessPoolExecutor."""

    def build_solver(self) -> bool:
        return True

    def run_simulation(self, case_file: Path) -> int:
        # Simulate writing VTK files during solver run
        out_dir = case_file.parent / f"{case_file.stem}_Output"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "c_0.vtk").write_text("vtk")
        (out_dir / "c_1.vtk").write_text("vtk")
        (out_dir / "c_2.vtk").write_text("vtk")
        return 0

    def parse_domain_bounds(self, template_path: Path):
        return {"xlength": 10.0, "ylength": 2.0, "imax": 100, "jmax": 20}

    def prepare_case(
        self,
        workspace_dir: Path,
        template_path: Path,
        geometry_mask,
        geometry_filename: str
    ) -> Path:
        case_file = workspace_dir / "case.dat"
        case_file.write_text("t_end 1.0\ndt_value 0.5\n", encoding="utf-8")
        return case_file

    def get_progress(self, workspace_dir: Path, case_file: Path) -> float:
        case_name = case_file.stem
        out_dir = workspace_dir / f"{case_name}_Output"
        if not out_dir.exists():
            return 0.0
        try:
            vtk_count = len(list(out_dir.glob("*.vtk")))
            return vtk_count / 3.0
        except Exception:
            return 0.0

    def get_output_dir(self, workspace_dir: Path, case_file: Path) -> Path:
        case_name = case_file.stem
        return workspace_dir / f"{case_name}_Output"


class MockSU2Solver(BaseSimulationSolver):
    """Module-level mock SU2 solver to allow pickling in ProcessPoolExecutor."""

    def build_solver(self) -> bool:
        return True

    def run_simulation(self, case_file: Path) -> int:
        (case_file.parent / "history.csv").write_text(
            '"Iteration","CD"\n0,0.45\n1,0.35\n', encoding="utf-8"
        )
        return 0

    def parse_domain_bounds(self, template_path: Path):
        return {"xlength": 10.0, "ylength": 2.0, "imax": 100, "jmax": 20}

    def prepare_case(self, workspace_dir: Path, template_path: Path, geometry_mask, geometry_filename: str) -> Path:
        (workspace_dir / "mesh.su2").write_text("NDIME= 2\n", encoding="utf-8")
        case_file = workspace_dir / "case.cfg"
        case_file.write_text("ITER= 2\n", encoding="utf-8")
        return case_file

    def get_progress(self, workspace_dir: Path, case_file: Path) -> float:
        return 1.0 if (workspace_dir / "history.csv").exists() else 0.0

    def get_output_dir(self, workspace_dir: Path, case_file: Path) -> Path:
        return workspace_dir

    def get_case_file_pattern(self) -> str:
        return "*.cfg"

    def get_input_patterns(self):
        return ["*.cfg", "*.su2"]


class TestSimulationEngine(unittest.TestCase):

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.tmp_path = Path(self.test_dir)

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def test_scan_workspaces(self):
        """Verify scanning correctly discovers run_* directories in sorted order."""
        manager = LocalWorkspaceManager()

        # Empty base directory
        self.assertEqual(manager.scan_workspaces(self.tmp_path), [])

        # With mixed folders
        (self.tmp_path / "run_2").mkdir()
        (self.tmp_path / "run_1").mkdir()
        (self.tmp_path / "other_folder").mkdir()
        (self.tmp_path / "run_10").mkdir()

        workspaces = manager.scan_workspaces(self.tmp_path)
        workspace_names = [w.name for w in workspaces]
        # Sorted alphabetically
        self.assertEqual(workspace_names, ["run_1", "run_10", "run_2"])

    def test_workspace_sync_logic(self):
        """Test LocalWorkspaceManager hash computation and out-of-sync logic."""
        manager = LocalWorkspaceManager(sync_filename="sync.json")
        ws = self.tmp_path / "run_1"
        ws.mkdir()

        # 1. No .dat file -> should be out-of-sync
        self.assertTrue(manager.is_out_of_sync(ws))

        # Create inputs
        dat_file = ws / "case.dat"
        pgm_file = ws / "case.pgm"
        dat_file.write_text("t_end 1.0\ndt_value 0.5\n")
        pgm_file.write_text("dummy geometry")

        # 2. Inputs exist, no output folder -> out-of-sync
        self.assertTrue(manager.is_out_of_sync(ws))

        # Create empty output folder
        out_dir = ws / "case_Output"
        out_dir.mkdir()
        self.assertTrue(manager.is_out_of_sync(ws))

        # 3. Inputs exist, output folder exists, dummy vtk exists, but no sync tracking file -> out-of-sync
        (out_dir / "case_0.0.vtk").write_text("data")
        self.assertTrue(manager.is_out_of_sync(ws))

        # Write matching sync tracking state
        manager.update_sync_state(ws, "success")
        # Should now be synced (not out-of-sync)
        self.assertFalse(manager.is_out_of_sync(ws))

        # 4. Modify configuration file -> should detect out-of-sync
        dat_file.write_text("t_end 2.0\ndt_value 0.5\n")
        self.assertTrue(manager.is_out_of_sync(ws))

    @patch("aerodynamic_optimizer.simulation_engine.simulation_engine.print")
    def test_dry_run_check_all_simulations(self, mock_print):
        """Test check_all_simulations returns status map and prints diagnostic reports."""
        ws1 = self.tmp_path / "run_1"
        ws2 = self.tmp_path / "run_2"
        ws1.mkdir()
        ws2.mkdir()

        # run_1 has case files and output vtk files (synced)
        (ws1 / "case1.dat").write_text("t_end 1.0\ndt_value 0.5\n")
        (ws1 / "case1.pgm").write_text("geometry")
        (ws1 / "case1_Output").mkdir()
        (ws1 / "case1_Output" / "c_0.0.vtk").write_text("vtk")

        # run_2 has case files but no outputs (out_of_sync)
        (ws2 / "case2.dat").write_text("t_end 1.0\ndt_value 0.5\n")
        (ws2 / "case2.pgm").write_text("geometry")

        solver = MagicMock(spec=BaseSimulationSolver)
        manager = LocalWorkspaceManager(sync_filename="sync.json")
        manager.update_sync_state(ws1, "success")  # make ws1 synced

        engine = SimulationEngine(
            solver=solver,
            workspace_manager=manager,
            progress_printer=DummyProgressPrinter(),
            base_path=self.tmp_path,
            max_workers=2,
        )

        status_map = engine.check_all_simulations()

        self.assertEqual(status_map[str(ws1)], "synced")
        self.assertEqual(status_map[str(ws2)], "out_of_sync")

        # Solver run_simulation should not have been called
        solver.run_simulation.assert_not_called()

    @patch("aerodynamic_optimizer.simulation_engine.solvers.fluidchen_solver.subprocess.run")
    def test_fluidchen_solver_build_and_run(self, mock_subprocess):
        """Verify FluidchenSolver build logic and subprocess call parameters."""
        build_dir = self.tmp_path / "build"
        source_dir = self.tmp_path / "src"
        solver = FluidchenSolver(build_path=build_dir, source_path=source_dir)

        # 1. Test build compilation execution
        mock_subprocess.return_value.returncode = 0
        with patch("aerodynamic_optimizer.simulation_engine.solvers.fluidchen_solver.Path.exists") as mock_exists, \
             patch("aerodynamic_optimizer.simulation_engine.solvers.fluidchen_solver.os.access") as mock_access:
            # Mock exists checking: first returns False (no executable), second/third return True
            mock_exists.side_effect = [False, True, True]
            mock_access.return_value = True
            
            self.assertTrue(solver.build_solver())

            # Verify cmake and make were called
            self.assertTrue(mock_subprocess.call_count >= 2)

            # 2. Test run simulation case call
            case_file = self.tmp_path / "run_1" / "case.dat"
            case_file.parent.mkdir(parents=True, exist_ok=True)
            solver.run_simulation(case_file)
            
            mock_subprocess.assert_called_with(
                [str(build_dir / "fluidchen"), str(case_file)],
                cwd=str(case_file.parent),
                stdout=-3,  # subprocess.DEVNULL
                stderr=-3,
            )

    def test_parallel_simulation_orchestration(self):
        """Test execution orchestration of run_all_simulations with parallel workers."""
        ws1 = self.tmp_path / "run_1"
        ws2 = self.tmp_path / "run_2"
        ws1.mkdir()
        ws2.mkdir()

        # Case configurations
        (ws1 / "case.dat").write_text("t_end 1.0\ndt_value 0.5\n")
        (ws1 / "case.pgm").write_text("geo1")
        (ws2 / "case.dat").write_text("t_end 1.0\ndt_value 0.5\n")
        (ws2 / "case.pgm").write_text("geo2")

        solver = MockSolver()
        manager = LocalWorkspaceManager(sync_filename="sync.json")
        printer = DummyProgressPrinter()

        engine = SimulationEngine(
            solver=solver,
            workspace_manager=manager,
            progress_printer=printer,
            base_path=self.tmp_path,
            max_workers=2,
        )

        # First run (both out of sync)
        results = engine.run_all_simulations()
        self.assertEqual(results[str(ws1)], "success")
        self.assertEqual(results[str(ws2)], "success")

        # Sync verification tracking files must have been generated
        self.assertTrue((ws1 / "sync.json").exists())
        self.assertTrue((ws2 / "sync.json").exists())

        # Re-running immediately should skip solver executions
        printer2 = DummyProgressPrinter()
        engine2 = SimulationEngine(
            solver=solver,
            workspace_manager=manager,
            progress_printer=printer2,
            base_path=self.tmp_path,
            max_workers=2,
        )
        results2 = engine2.run_all_simulations()
        self.assertEqual(results2[str(ws1)], "skipped")
        self.assertEqual(results2[str(ws2)], "skipped")

    def test_sync_with_real_fluidchen_examples(self):
        """Cross-check sync logic using actual data in data/Fluidchen/Example."""
        project_root = Path(__file__).resolve().parents[2]
        c1_example_dir = project_root / "data" / "Fluidchen" / "Example" / "ChannelWithObstacle_C1"
        c2_example_dir = project_root / "data" / "Fluidchen" / "Example" / "ChannelWithObstacle_C2"

        if not c1_example_dir.exists() or not c2_example_dir.exists():
            self.skipTest("Fluidchen example directories not found.")

        ws_c1 = self.tmp_path / "run_C1"
        ws_c2 = self.tmp_path / "run_C2"
        ws_c1.mkdir()
        ws_c2.mkdir()

        # Copy inputs
        shutil.copy(c1_example_dir / "input" / "ChannelWithObstacle.dat", ws_c1 / "ChannelWithObstacle.dat")
        shutil.copy(c1_example_dir / "input" / "ChannelWithObstacle.pgm", ws_c1 / "ChannelWithObstacle.pgm")
        
        shutil.copy(c2_example_dir / "input" / "ChannelWithObstacle.dat", ws_c2 / "ChannelWithObstacle.dat")
        shutil.copy(c2_example_dir / "input" / "ChannelWithObstacle.pgm", ws_c2 / "ChannelWithObstacle.pgm")

        manager = LocalWorkspaceManager(sync_filename="sync_status.json")

        # 1. Both should be out of sync initially
        self.assertTrue(manager.is_out_of_sync(ws_c1))
        self.assertTrue(manager.is_out_of_sync(ws_c2))

        # 2. Copy output files for C1
        shutil.copytree(
            c1_example_dir / "output" / "ChannelWithObstacle_Output",
            ws_c1 / "ChannelWithObstacle_Output"
        )

        # Still out of sync because sync_status.json is missing
        self.assertTrue(manager.is_out_of_sync(ws_c1))

        # 3. Write sync status file
        manager.update_sync_state(ws_c1, "success")

        # Now C1 should be synced, but C2 remains out of sync
        self.assertFalse(manager.is_out_of_sync(ws_c1))
        self.assertTrue(manager.is_out_of_sync(ws_c2))

        # 4. Verify calculated input hashes are different (configs differ)
        self.assertNotEqual(
            manager.compute_inputs_hash(ws_c1),
            manager.compute_inputs_hash(ws_c2)
        )

    def test_multiple_runs_concurrency_batch(self):
        """Test scheduling a large batch of concurrent mock runs to verify process pooling."""
        num_runs = 8
        workspaces = []
        for i in range(num_runs):
            ws = self.tmp_path / f"run_{i}"
            ws.mkdir()
            (ws / "case.dat").write_text("t_end 2.0\ndt_value 1.0\n")
            (ws / "case.pgm").write_text(f"geometry_{i}")
            workspaces.append(ws)

        solver = MockSolver()  # picklable module-level mock class
        manager = LocalWorkspaceManager(sync_filename="sync.json")
        printer = DummyProgressPrinter()

        engine = SimulationEngine(
            solver=solver,
            workspace_manager=manager,
            progress_printer=printer,
            base_path=self.tmp_path,
            max_workers=4,
        )

        results = engine.run_all_simulations()

        # All runs must have completed successfully
        self.assertEqual(len(results), num_runs)
        for ws in workspaces:
            self.assertEqual(results[str(ws)], "success")
            self.assertTrue((ws / "sync.json").exists())
            out_dir = ws / "case_Output"
            self.assertTrue(out_dir.exists())
            self.assertEqual(len(list(out_dir.glob("*.vtk"))), 3)

    def test_su2_solver_logic(self):
        """Verify SU2Solver mesh generation, configuration file parsing, and progress tracking."""
        solver = SU2Solver(bin_dir=self.tmp_path / "su2_bin")
        
        # Test parse_domain_bounds with a mock cfg file
        cfg_template = self.tmp_path / "template.cfg"
        cfg_template.write_text(
            "% Comments are ignored\n"
            "GRID_LENGTH= 12.0\n"
            "GRID_HEIGHT= 4.5\n"
            "IMAX= 150\n"
            "JMAX= 30\n",
            encoding="utf-8"
        )
        
        bounds = solver.parse_domain_bounds(cfg_template)
        self.assertEqual(bounds["xlength"], 12.0)
        self.assertEqual(bounds["ylength"], 4.5)
        self.assertEqual(bounds["imax"], 150)
        self.assertEqual(bounds["jmax"], 30)

        # Test prepare_case and _generate_su2_mesh
        run_dir = self.tmp_path / "run_su2"
        # 3x2 geometry mask
        geom_mask = np.array([
            [0, 1, 0],
            [0, 0, 0]
        ], dtype=np.uint8)
        
        case_file = solver.prepare_case(run_dir, cfg_template, geom_mask, "ignored.pgm")
        
        # Verify files were created
        self.assertTrue((run_dir / "mesh.su2").exists())
        self.assertTrue(case_file.exists())
        self.assertEqual(case_file.name, "case.cfg")
        
        # Read case.cfg and verify MESH_FILENAME option was written/updated
        cfg_content = case_file.read_text(encoding="utf-8")
        self.assertIn("MESH_FILENAME= mesh.su2", cfg_content)
        
        # Read mesh.su2 and verify dimension, elements, and point count
        mesh_content = (run_dir / "mesh.su2").read_text(encoding="utf-8")
        self.assertIn("NDIME= 2", mesh_content)
        # There are 5 fluid cells (6 cells total minus 1 solid cell)
        self.assertIn("NELEM= 5", mesh_content)
        # Verify marker tags
        self.assertIn("MARKER_TAG= inlet", mesh_content)
        self.assertIn("MARKER_TAG= outlet", mesh_content)
        self.assertIn("MARKER_TAG= top_wall", mesh_content)
        self.assertIn("MARKER_TAG= bottom_wall", mesh_content)
        self.assertIn("MARKER_TAG= obstacle", mesh_content)

        # Test get_progress with mock history.csv
        history_file = run_dir / "history.csv"
        # 5 iterations done out of 10 max iter (default Iteration count)
        history_file.write_text("Iteration,CD,CL\n1,0.5,0.1\n2,0.4,0.1\n3,0.35,0.1\n4,0.32,0.1\n5,0.31,0.1\n")
        
        # Write case_file with custom max iteration count
        case_file.write_text("ITER= 10\n", encoding="utf-8")
        
        progress = solver.get_progress(run_dir, case_file)
        self.assertAlmostEqual(progress, 0.5)

        # Test get_output_dir
        self.assertEqual(solver.get_output_dir(run_dir, case_file), run_dir)
        self.assertEqual(solver.get_case_file_pattern(), "*.cfg")
        self.assertTrue(solver.has_valid_output(run_dir, case_file))

    def test_su2_workspace_sync_and_engine(self):
        """Verify SimulationEngine and LocalWorkspaceManager work natively with SU2 (*.cfg + history.csv)."""
        ws1 = self.tmp_path / "run_0"
        ws1.mkdir()
        (ws1 / "case.cfg").write_text("ITER= 2\n", encoding="utf-8")
        (ws1 / "mesh.su2").write_text("NDIME= 2\n", encoding="utf-8")

        solver = MockSU2Solver()
        manager = LocalWorkspaceManager(
            sync_filename="sync.json",
            input_patterns=solver.get_input_patterns(),
        )

        # Out of sync initially (no history.csv)
        self.assertTrue(manager.is_out_of_sync(ws1))

        engine = SimulationEngine(
            solver=solver,
            workspace_manager=manager,
            progress_printer=DummyProgressPrinter(),
            base_path=self.tmp_path,
            max_workers=1,
        )

        status_before = engine.check_all_simulations()
        self.assertEqual(status_before[str(ws1)], "out_of_sync")

        results = engine.run_all_simulations()
        self.assertEqual(results[str(ws1)], "success")
        self.assertTrue((ws1 / "history.csv").exists())
        self.assertFalse(manager.is_out_of_sync(ws1))

        # Re-run should skip synced SU2 workspace
        results_second = engine.run_all_simulations()
        self.assertEqual(results_second[str(ws1)], "skipped")


if __name__ == "__main__":
    unittest.main()
