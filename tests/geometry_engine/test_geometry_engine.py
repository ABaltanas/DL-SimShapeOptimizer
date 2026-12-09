import os
import shutil
import tempfile
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

""" 
Unit tests for the dynamic num_nodes capability of the GeometryEngine class.
Run with:
    python -m pytest tests/geometry_engine/test_geometry_engine.py -v
"""

from aerodynamic_optimizer.geometry_engine import GeometryEngine

class TestGeometryEngineNodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Create an isolated temporary directory for test outputs."""
        cls.workspaces_dir = tempfile.mkdtemp(prefix="test_geom_engine_")
        cls.run_counter = 0

    @classmethod
    def tearDownClass(cls):
        """Clean up isolated temporary directory after tests complete."""
        shutil.rmtree(cls.workspaces_dir, ignore_errors=True)

    def setUp(self):
        """Setup large 100x100 deterministic grid."""
        self.test_dir = os.path.dirname(__file__)

        # Create a specific run_{} folder for this test case
        self.__class__.run_counter += 1
        self.run_dir = os.path.join(self.workspaces_dir, f"run_{self.__class__.run_counter}")
        os.makedirs(self.run_dir, exist_ok=True)

        self.results_dir = self.run_dir
        self.payload_path = os.path.join(self.test_dir, "temp_payload_nodes.pgm")
        self.domain_path = os.path.join(self.test_dir, "temp_domain_nodes.pgm")
        self.output_path = None

        # 100x100 Grid Resolution
        self.nx, self.ny = 100, 100
        self._write_dummy_pgm(self.payload_path, is_payload=True)
        self._write_dummy_pgm(self.domain_path, is_domain=True)

        # Track any extra custom-geometry files created by individual tests
        # so tearDown can clean them up alongside the default ones.
        self._extra_temp_files = []

    def _build_custom_engine(self, tag, num_nodes, payload_box, constraint_box):
        """Builds a GeometryEngine from a custom-sized payload/constraint
        pair, writing dedicated temp .pgm files tagged with `tag` so
        multiple custom geometries can coexist within the same test run."""
        payload_path = os.path.join(self.test_dir, f"temp_payload_{tag}.pgm")
        domain_path = os.path.join(self.test_dir, f"temp_domain_{tag}.pgm")
        self._write_dummy_pgm(payload_path, is_payload=True, payload_box=payload_box)
        self._write_dummy_pgm(domain_path, is_domain=True, constraint_box=constraint_box)
        self._extra_temp_files.extend([payload_path, domain_path])
        return GeometryEngine(payload_path, domain_path, num_nodes=num_nodes)

    def tearDown(self):
        """Clean State Rule: Delete input temp files after every test.
        Wrapped in try/except to handle Windows/OneDrive file locking issues."""
        for filepath in [self.payload_path, self.domain_path] + getattr(self, "_extra_temp_files", []):
            try:
                if os.path.exists(filepath):
                    os.remove(filepath)
            except PermissionError:
                # Log the issue but don't fail the test
                print(f"[WARNING] Could not delete locked file: {filepath}")

    def _write_dummy_pgm(
        self,
        filepath: str,
        is_payload=False,
        is_domain=False,
        payload_box=(45, 56, 45, 56),
        constraint_box=(15, 85, 15, 85),
    ):
        """Generates 0/1 ASCII PGM grids for testing.

        Args:
            payload_box: (row_start, row_end, col_start, col_end), exclusive
                end, defining the solid payload rectangle.
            constraint_box: (row_start, row_end, col_start, col_end),
                exclusive end, defining the Constraint Volume rectangle.

        Constraint Volume convention (is_domain=True): `1` marks cells
        INSIDE the allowed bounding box, `0` marks cells outside it. This
        is a solid interior rectangle smaller than the full grid -- it is
        NOT the same as the outer wind-tunnel wall (which is always painted
        at the array edges by GeometryEngine.generate_geometry regardless
        of this mask's shape).
        """
        grid = np.zeros((self.ny, self.nx), dtype=int)
        if is_payload:
            r0, r1, c0, c1 = payload_box
            grid[r0:r1, c0:c1] = 1
        if is_domain:
            r0, r1, c0, c1 = constraint_box
            grid[r0:r1, c0:c1] = 1
            
        with open(filepath, 'w') as f:
            f.write("P2\n")
            f.write(f"{self.nx} {self.ny}\n")
            f.write("1\n")
            for row in grid:
                f.write(" ".join(str(val) for val in row) + "\n")
                
    def _plot_test_case(self, engine, final_mask, title, filename, predicted_radii=None):
        """Generates a visual debug plot of the geometry engine's internal state.

        If predicted_radii is provided, the original (unclamped) node
        positions are plotted as triangles, color-coded green if that node
        was left untouched by Step 0's clamping and red if it was clamped
        down to fit inside the Constraint Volume -- making it easy to spot
        which predicted nodes exceeded the constraint box.
        """
        plt.figure(figsize=(10, 10))
        
        cmap = mcolors.ListedColormap(['white', 'lightblue', 'lightgreen', 'dimgray'])
        bounds = [-0.5, 0.5, 1.5, 2.5, 3.5]
        norm = mcolors.BoundaryNorm(bounds, cmap.N)
        
        plt.imshow(final_mask, cmap=cmap, norm=norm, origin='upper')
        
        plt.grid(which='major', color='black', linestyle='-', linewidth=0.1, alpha=0.4)
        plt.xticks(np.arange(-0.5, self.nx, 1), labels=[])
        plt.yticks(np.arange(-0.5, self.ny, 1), labels=[])

        # Lock the view to the grid extent (with a small margin) BEFORE
        # adding any overlay artists. Predicted-node triangles for heavily
        # exceeded radii can land far outside the grid; without this,
        # matplotlib auto-rescales to fit them and the grid shrinks to a
        # speck in the middle of the figure.
        margin = max(self.nx, self.ny) * 0.05
        plt.xlim(-0.5 - margin, self.nx - 0.5 + margin)
        plt.ylim(self.ny - 0.5 + margin, -0.5 - margin)  # inverted for origin='upper'
        
        plt.scatter(engine.centroid_x, engine.centroid_y, color='red', marker='X', s=100, label='Centroid', zorder=5)
        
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

        # Constraint Volume contour (green outline, no fill/hatch so it
        # doesn't visually compete with the payload zone or the fairing).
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

        # Original (unclamped) predicted node positions, as triangles.
        # Drawn BEFORE the clamped control points so an exceeded node's
        # triangle and its clamped blue dot are both visible, connected by
        # a thin dotted line showing how far Step 0 pulled it in.
        if predicted_radii is not None:
            predicted_radii = np.asarray(predicted_radii, dtype=float)
            raw_x = engine.centroid_x + predicted_radii * np.cos(engine.angles)
            raw_y = engine.centroid_y + predicted_radii * np.sin(engine.angles)
            exceeded = predicted_radii > engine.r_max

            # Dotted connector from raw (predicted) to clamped (actual) position,
            # only drawn for nodes that were actually clamped.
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
                    label='Predicted Node (Exceeded Constraint)', zorder=6,
                )
            if np.any(~exceeded):
                plt.scatter(
                    raw_x[~exceeded], raw_y[~exceeded],
                    marker='^', s=90, color='limegreen', edgecolor='black', linewidth=0.8,
                    label='Predicted Node (Within Constraint)', zorder=6,
                )
            
        plt.scatter(engine.last_x_coords, engine.last_y_coords, color='blue', s=20, label='Control Points', zorder=4)
        plt.plot(engine.last_x_spline, engine.last_y_spline, color='magenta', linewidth=2, label='B-Spline', zorder=3)
        
        plt.title(title)
        plt.legend(loc='upper right', bbox_to_anchor=(1.30, 1))
        
        plot_path = os.path.join(self.results_dir, filename)
        plt.savefig(plot_path, bbox_inches='tight', dpi=300) 
        plt.close()
        print(f"[PLOT] Saved: {plot_path}")

        if self.output_path is not None:
            self._write_dat_file(self.output_path, engine.nx, engine.ny)

    def _write_dat_file(self, pgm_path: str, nx: int, ny: int):
        """Creates a corresponding .dat configuration file for the CFD solver next to the .pgm geometry file."""
        dat_path = os.path.splitext(pgm_path)[0] + ".dat"
        pgm_filename = os.path.basename(pgm_path)
        
        imax = nx - 2
        jmax = ny - 2
        # Maintain cell aspect ratio dx = dy = 0.1
        xlength = imax * 0.1
        ylength = jmax * 0.1
        
        dat_content = f"""#--------------------------------------------
#           geometry file            
#--------------------------------------------
geo_file     {pgm_filename}

#--------------------------------------------
#            size of the domain             
#--------------------------------------------
xlength      {xlength:.1f}
ylength      {ylength:.1f}

#--------------------------------------------
#            number of cells
#--------------------------------------------
imax         {imax}
jmax         {jmax}

#--------------------------------------------
#               time steps
# dt: time step size
# t_end: final time
# tau: safety factor for time step size control
#--------------------------------------------
dt           0.05
t_end        30.0
tau          0.5

#--------------------------------------------
#               output
# dt_value: time interval for writing files
#--------------------------------------------
dt_value     0.2

#--------------------------------------------
#               pressure
# itermax: maximum number of pressure iterations
# eps: tolerance for pressure iteration (residual < eps)
# omg: relaxation factor for SOR
# gamma: upwind differencing factor
#--------------------------------------------
itermax      500
eps          0.001
omg          1.7
gamma        0.5

#--------------------------------------------
#     kinematic viscosity
#--------------------------------------------
nu           0.001

#--------------------------------------------
#        gravity / external forces
#--------------------------------------------
GX           0.0
GY           0.0

#--------------------------------------------
#         initial pressure
#--------------------------------------------
PI           0.0

#--------------------------------------------
#       initial velocity
#--------------------------------------------
UI           1.0
VI           0.0

#--------------------------------------------
#       inlet velocity
#--------------------------------------------
UIN          1.0
VIN          0.0

#--------------------------------------------
#          wall clusters
# num_of_walls:     number of walls
#--------------------------------------------
num_of_walls 1
"""
        with open(dat_path, 'w') as f:
            f.write(dat_content)
        print(f"[DAT] Saved: {dat_path}")

    # =========================================================================
    # SYMMETRICAL BASELINES
    # =========================================================================
    def test_8_nodes_symmetric(self):
        engine = GeometryEngine(self.payload_path, self.domain_path, num_nodes=8)
        predicted_radii = np.array([25.0] * 8)
        self.output_path = os.path.join(self.results_dir, "output_8_nodes_symmetric.pgm")
        final_mask = engine.generate_geometry(predicted_radii, self.output_path)
        self._plot_test_case(engine, final_mask, "8 Nodes: Symmetrical Baseline", "plot_8_nodes_symmetric.png", predicted_radii)
        self.assertEqual(final_mask[50, 50], 3)

    def test_12_nodes_symmetric(self):
        engine = GeometryEngine(self.payload_path, self.domain_path, num_nodes=12)
        predicted_radii = np.array([25.0] * 12)
        self.output_path = os.path.join(self.results_dir, "output_12_nodes_symmetric.pgm")
        final_mask = engine.generate_geometry(predicted_radii, self.output_path)
        self._plot_test_case(engine, final_mask, "12 Nodes: Symmetrical Baseline", "plot_12_nodes_symmetric.png", predicted_radii)
        self.assertEqual(final_mask[50, 50], 3)

    # =========================================================================
    # OPTIMAL AERODYNAMIC SHAPES (TEARDROP / AIRFOIL)
    # =========================================================================
    def test_6_nodes_optimal_teardrop(self):
        """Classic 6-node setup forming an optimal teardrop shape."""
        engine = GeometryEngine(self.payload_path, self.domain_path, num_nodes=6)
        # Angles: 0 (Tail), 60, 120, 180 (Nose), 240, 300
        # The nose radii (10.0) safely clear the 11x11 payload box without triggering the Boolean OR.
        predicted_radii = np.array([45.0, 15.0, 10.0, 10.0, 10.0, 15.0])
        self.output_path = os.path.join(self.results_dir, "output_6_nodes_optimal.pgm")
        final_mask = engine.generate_geometry(predicted_radii, self.output_path)
        self._plot_test_case(engine, final_mask, "6 Nodes: Optimal Teardrop", "plot_6_nodes_optimal.png", predicted_radii)
        self.assertEqual(final_mask[50, 50], 3)

    def test_8_nodes_optimal_airfoil(self):
        """8-node setup for a highly defined wing-profile airfoil."""
        engine = GeometryEngine(self.payload_path, self.domain_path, num_nodes=8)
        # Angles: 0 (Tail), 45, 90, 135, 180 (Nose), 225, 270, 315
        predicted_radii = np.array([45.0, 20.0, 12.0, 10.0, 10.0, 10.0, 12.0, 20.0])
        self.output_path = os.path.join(self.results_dir, "output_8_nodes_optimal.pgm")
        final_mask = engine.generate_geometry(predicted_radii, self.output_path)
        self._plot_test_case(engine, final_mask, "8 Nodes: Optimal Airfoil", "plot_8_nodes_optimal.png", predicted_radii)
        self.assertEqual(final_mask[50, 50], 3)

    def test_12_nodes_optimal_streamline(self):
        """12-node setup for an ultra-smooth, elongated streamlined body."""
        engine = GeometryEngine(self.payload_path, self.domain_path, num_nodes=12)
        # 12 slices creating a perfect, gradual taper from a blunt nose to a sharp tail
        predicted_radii = np.array([45.0, 30.0, 18.0, 12.0, 10.0, 10.0, 10.0, 10.0, 10.0, 12.0, 18.0, 30.0])
        self.output_path = os.path.join(self.results_dir, "output_12_nodes_optimal.pgm")
        final_mask = engine.generate_geometry(predicted_radii, self.output_path)
        self._plot_test_case(engine, final_mask, "12 Nodes: Optimal Streamlined Body", "plot_12_nodes_optimal.png", predicted_radii)
        self.assertEqual(final_mask[50, 50], 3)

    # =========================================================================
    # EXTREME GEOMETRIES & FAILSAFES
    # =========================================================================
    def test_4_nodes_diamond(self):
        engine = GeometryEngine(self.payload_path, self.domain_path, num_nodes=4)
        predicted_radii = np.array([35.0, 15.0, 35.0, 15.0])
        self.output_path = os.path.join(self.results_dir, "output_4_nodes_diamond.pgm")
        final_mask = engine.generate_geometry(predicted_radii, self.output_path)
        self._plot_test_case(engine, final_mask, "4 Nodes: Diamond/Kite Shape", "plot_4_nodes_diamond.png", predicted_radii)
        self.assertEqual(final_mask[50, 50], 3)

    def test_8_nodes_starfish(self):
        engine = GeometryEngine(self.payload_path, self.domain_path, num_nodes=8)
        predicted_radii = np.array([40.0, 5.0, 40.0, 5.0, 40.0, 5.0, 40.0, 5.0])
        self.output_path = os.path.join(self.results_dir, "output_8_nodes_starfish.pgm")
        final_mask = engine.generate_geometry(predicted_radii, self.output_path)
        self._plot_test_case(engine, final_mask, "8 Nodes: 4-Pronged Starfish", "plot_8_nodes_starfish.png", predicted_radii)
        self.assertEqual(final_mask[50, 50], 3)

    def test_16_nodes_spiky(self):
        engine = GeometryEngine(self.payload_path, self.domain_path, num_nodes=16)
        predicted_radii = np.array([35.0, 10.0] * 8)
        self.output_path = os.path.join(self.results_dir, "output_16_nodes_spiky.pgm")
        final_mask = engine.generate_geometry(predicted_radii, self.output_path)
        self._plot_test_case(engine, final_mask, "16 Nodes: 8-Pronged Spiky Gear", "plot_16_nodes_spiky.png", predicted_radii)
        self.assertEqual(final_mask[50, 50], 3)

    def test_failsafe_too_small_8_nodes(self):
        engine = GeometryEngine(self.payload_path, self.domain_path, num_nodes=8)
        predicted_radii = np.array([0.1] * 8)
        self.output_path = os.path.join(self.results_dir, "output_8_nodes_failsafe.pgm")
        final_mask = engine.generate_geometry(predicted_radii, self.output_path)
        self._plot_test_case(engine, final_mask, "8 Nodes: Failsafe - Too Small", "plot_8_nodes_failsafe.png", predicted_radii)
        self.assertTrue(np.all(final_mask[45:56, 45:56] == 3))

    def test_failsafe_too_big_12_nodes(self):
        """Radii that wildly exceed the grid must clamp to the Constraint
        Volume box (interior, rows/cols 15-85), not the outer tunnel wall."""
        engine = GeometryEngine(self.payload_path, self.domain_path, num_nodes=12)
        predicted_radii = np.array([200.0] * 12)
        self.output_path = os.path.join(self.results_dir, "output_12_nodes_failsafe_big.pgm")
        final_mask = engine.generate_geometry(predicted_radii, self.output_path)
        self._plot_test_case(engine, final_mask, "12 Nodes: Failsafe - Out of Bounds", "plot_12_nodes_failsafe_big.png", predicted_radii)
        # Outer tunnel walls are always painted regardless of clamping.
        self.assertTrue(np.all(final_mask[0, :] == 3))
        # The fairing itself must have been clamped to the Constraint
        # Volume box, not the array edge. With this 70x70 interior box,
        # r_max never exceeds ~37 (worst-case diagonal), so even with
        # spline overshoot/dilation the fairing must stay well clear of
        # the true grid boundary (rows/cols 0 and 99).
        self.assertTrue(np.all(engine.r_max < 40))
        self.assertTrue(np.all(final_mask[0, 1:-1] != 1))  # no inflow leaking onto top wall row
        # generate_geometry's own internal spline clip (3..nx-4) guarantees
        # the fairing geometry itself never touches the outermost ring.
        self.assertTrue(np.all(engine.last_x_spline >= 3.0))
        self.assertTrue(np.all(engine.last_x_spline <= self.nx - 4.0))
        self.assertTrue(np.all(engine.last_y_spline >= 3.0))
        self.assertTrue(np.all(engine.last_y_spline <= self.ny - 4.0))

    def test_constraint_volume_smaller_than_grid_is_respected(self):
        """Directly verifies the fix: r_max comes from the interior
        Constraint Volume box, not from the full grid extent."""
        engine = GeometryEngine(self.payload_path, self.domain_path, num_nodes=8)
        # Constraint box spans rows/cols 15-85 around centroid (50,50).
        # Axis-aligned rays (0/90/180/270 deg) exit through a flat edge
        # after ~35 cells; diagonal rays (45/135/225/315 deg) exit through
        # a corner, traveling ~35*sqrt(2)=~49 cells. Both are well short of
        # the full 50-cell distance to the actual grid edge, which is the
        # property this test is verifying (the old bug used the grid edge).
        margin = 1.0
        self.assertTrue(np.all(engine.r_max < 50 - margin))  # never reaches grid edge
        self.assertTrue(np.all(engine.r_max > 25))  # but does reach the interior box
        # Axis-aligned angles (indices 0, 2, 4, 6 for num_nodes=8) should be
        # noticeably shorter than diagonal angles (1, 3, 5, 7).
        axis_aligned = engine.r_max[0::2]
        diagonal = engine.r_max[1::2]
        self.assertTrue(np.all(diagonal > axis_aligned))
        # And the engine must reject a constraint mask that doesn't enclose
        # the payload centroid.
        bad_domain_path = os.path.join(self.test_dir, "temp_bad_domain.pgm")
        grid = np.zeros((self.ny, self.nx), dtype=int)
        grid[0:10, 0:10] = 1  # box nowhere near the centroid
        with open(bad_domain_path, 'w') as f:
            f.write("P2\n")
            f.write(f"{self.nx} {self.ny}\n")
            f.write("1\n")
            for row in grid:
                f.write(" ".join(str(val) for val in row) + "\n")
        try:
            with self.assertRaises(ValueError):
                GeometryEngine(self.payload_path, bad_domain_path, num_nodes=8)
        finally:
            os.remove(bad_domain_path)

    # =========================================================================
    # VARIABLE PAYLOAD / CONSTRAINT VOLUME SIZES
    # =========================================================================
    def test_small_payload_large_constraint_box(self):
        """A small 5x5 payload inside a generous 90x90 constraint box --
        the fairing has lots of room to grow before clamping kicks in."""
        engine = self._build_custom_engine(
            tag="small_payload_large_box",
            num_nodes=8,
            payload_box=(48, 53, 48, 53),       # 5x5 payload
            constraint_box=(5, 95, 5, 95),       # 90x90 constraint box
        )
        predicted_radii = np.array([40.0] * 8)
        self.output_path = os.path.join(self.results_dir, "output_small_payload_large_box.pgm")
        final_mask = engine.generate_geometry(predicted_radii, self.output_path)
        self._plot_test_case(
            engine, final_mask,
            "8 Nodes: Small Payload, Large Constraint Box",
            "plot_small_payload_large_box.png",
            predicted_radii,
        )
        self.assertEqual(final_mask[50, 50], 3)
        # With a 90x90 box, axis-aligned r_max should be much larger than
        # in the default 70x70-box fixture.
        self.assertTrue(np.all(engine.r_max > 40))

    def test_large_payload_tight_constraint_box(self):
        """A large 21x21 payload inside a tight 40x40 constraint box --
        the fairing barely has room to extend past the payload."""
        engine = self._build_custom_engine(
            tag="large_payload_tight_box",
            num_nodes=8,
            payload_box=(40, 61, 40, 61),        # 21x21 payload
            constraint_box=(30, 70, 30, 70),      # 40x40 constraint box
        )
        predicted_radii = np.array([40.0] * 8)  # deliberately oversized; should clamp hard
        self.output_path = os.path.join(self.results_dir, "output_large_payload_tight_box.pgm")
        final_mask = engine.generate_geometry(predicted_radii, self.output_path)
        self._plot_test_case(
            engine, final_mask,
            "8 Nodes: Large Payload, Tight Constraint Box",
            "plot_large_payload_tight_box.png",
            predicted_radii,
        )
        # Payload must still be fully enclosed even with a cramped box.
        self.assertTrue(np.all(final_mask[40:61, 40:61] == 3))
        # The tight 40x40 box (half-width 20 from centroid) clamps
        # axis-aligned r_max to ~17 and diagonal (corner-reaching) r_max to
        # ~25 -- both well under the requested 40.0, which is the property
        # being verified here (a much looser box would allow ~37, see the
        # default-fixture failsafe test).
        self.assertTrue(np.all(engine.r_max < 30))

    def test_offset_payload_within_constraint_box(self):
        """Payload and constraint box are still grid-centered here, but
        both are non-square (rectangular) to confirm rectangular Constraint
        Volumes -- not just squares -- are handled correctly."""
        engine = self._build_custom_engine(
            tag="rectangular_geometries",
            num_nodes=8,
            payload_box=(46, 55, 40, 61),         # 9 rows x 21 cols payload
            constraint_box=(20, 80, 10, 90),       # 60 rows x 80 cols constraint box
        )
        predicted_radii = np.array([200.0] * 8)  # force clamping on all sides
        self.output_path = os.path.join(self.results_dir, "output_rectangular_geometries.pgm")
        final_mask = engine.generate_geometry(predicted_radii, self.output_path)
        self._plot_test_case(
            engine, final_mask,
            "8 Nodes: Rectangular Payload & Constraint Volume",
            "plot_rectangular_geometries.png",
            predicted_radii,
        )
        self.assertTrue(np.all(final_mask[46:55, 40:61] == 3))
        # Wider constraint box (cols 10-90, half-width 40) should allow a
        # larger horizontal r_max than the narrower vertical one (rows
        # 20-80, half-height 30).
        # angles[0] = 0 rad (pure +x, horizontal); angles[2] = pi/2 (pure +y, vertical)
        self.assertGreater(engine.r_max[0], engine.r_max[2])

    def test_constraint_box_equals_payload_box_failsafe(self):
        """Extreme edge case: the constraint box is barely larger than the
        payload itself, leaving almost no room for any fairing at all.
        Step 3's Boolean OR must still guarantee full payload coverage."""
        engine = self._build_custom_engine(
            tag="minimal_clearance",
            num_nodes=6,
            payload_box=(45, 56, 45, 56),         # 11x11 payload (default size)
            constraint_box=(42, 59, 42, 59),       # 17x17 box, only 3-cell clearance
        )
        predicted_radii = np.array([50.0] * 6)  # wildly oversized request
        self.output_path = os.path.join(self.results_dir, "output_minimal_clearance.pgm")
        final_mask = engine.generate_geometry(predicted_radii, self.output_path)
        self._plot_test_case(
            engine, final_mask,
            "6 Nodes: Minimal Clearance Failsafe",
            "plot_minimal_clearance.png",
            predicted_radii,
        )
        # Payload must still be fully enclosed despite the cramped box.
        self.assertTrue(np.all(final_mask[45:56, 45:56] == 3))
        # r_max should be tiny (box half-width ~8, minus the 0.5-cell margin;
        # slightly larger for the two off-axis 60-degree angles that reach
        # nearer a box corner).
        self.assertTrue(np.all(engine.r_max <= 10))

    def test_stateless_service_mode_and_radial_bounds(self):
        """Stateless GeometryEngine builds fairings and radial bounds without per-case init."""
        bounds = {"xlength": 10.0, "ylength": 2.0, "imax": 100, "jmax": 20}
        payload = np.array([[2.8, 0.8], [3.2, 0.8], [3.2, 1.2], [2.8, 1.2]])
        constraint = np.array([[1.5, 0.3], [5.5, 0.3], [5.5, 1.7], [1.5, 1.7]])

        engine = GeometryEngine(num_nodes=6, domain_bounds=bounds)
        r_min, r_max = engine.compute_radial_bounds(payload, constraint)
        self.assertEqual(r_min.shape, (6,))
        self.assertEqual(r_max.shape, (6,))
        self.assertTrue(np.all(r_max > r_min))

        radii = 0.5 * (r_min + r_max)
        result = engine.build_fairing(payload, constraint, radii, output_filename=None)
        self.assertEqual(result.binary_mask.shape, (22, 102))
        self.assertEqual(result.fluidchen_mask.shape, (22, 102))
        self.assertTrue(np.all(result.binary_mask[result.payload_mask == 1] == 1))
        self.assertTrue(np.all(result.binary_mask[result.domain_mask == 0] == 0))

if __name__ == "__main__":
    unittest.main()