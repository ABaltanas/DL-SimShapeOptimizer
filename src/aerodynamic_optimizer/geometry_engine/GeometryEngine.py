import os
from pathlib import Path
from typing import Union, List, Dict, Optional
import numpy as np
from skimage.draw import polygon
from scipy.ndimage import binary_dilation

class GeometryEngine:
    def __init__(
        self,
        payload_path: Union[str, Path, np.ndarray, List],
        domain_path: Union[str, Path, np.ndarray, List],
        num_nodes: int = 6,
        domain_bounds: Optional[Dict] = None
    ):
        """
        Initializes the Geometric Processor by loading/rasterizing static payload
        and constraint-volume masks.

        Args:
            payload_path: Path to the .pgm file representing the payload OR raw coordinate array.
            domain_path: Path to the .pgm file representing the Constraint Volume OR raw coordinate array.
            num_nodes (int): Number of radial control points (equidistant).
            domain_bounds (dict, optional): Parsed bounds for in-memory rasterization.
        """
        self.num_nodes = num_nodes
        print(f"[DEBUG] GeometryEngine: Loading payload and constraint-volume masks for {self.num_nodes} nodes...")
        
        if isinstance(payload_path, (str, Path)):
            self.payload_mask = self._load_pgm(str(payload_path))
        else:
            if domain_bounds is None:
                raise ValueError("domain_bounds must be provided when passing coordinates instead of PGM paths.")
            self.payload_mask = self._rasterize_polygon(np.array(payload_path), domain_bounds)

        if isinstance(domain_path, (str, Path)):
            self.domain_mask = self._load_pgm(str(domain_path))
        else:
            if domain_bounds is None:
                raise ValueError("domain_bounds must be provided when passing coordinates instead of PGM paths.")
            self.domain_mask = self._rasterize_polygon(np.array(domain_path), domain_bounds)
            
        if self.payload_mask.shape != self.domain_mask.shape:
            raise ValueError("Payload and Constraint Volume grids must have identical dimensions.")
            
        self.ny, self.nx = self.payload_mask.shape
        print(f"[DEBUG] GeometryEngine: Grid dimensions set to Nx={self.nx}, Ny={self.ny}")
        
        # Calculate Payload Centroid (xc, yc)
        self.centroid_y, self.centroid_x = self._calculate_centroid(self.payload_mask)
        print(f"[DEBUG] GeometryEngine: Payload centroid established at (X:{self.centroid_x}, Y:{self.centroid_y})")
        
        if self.domain_mask[self.centroid_y, self.centroid_x] == 0:
            raise ValueError(
                "Payload centroid lies outside the Constraint Volume. "
                "The constraint-volume mask must fully enclose the payload."
            )
        
        # DYNAMIC ANGLES: Equidistant distribution based on num_nodes
        self.angles = np.linspace(0, 2 * np.pi, self.num_nodes, endpoint=False)
        
        # Pre-calculate maximum allowed radius per angle based on domain constraints
        self.r_max = self._calculate_radial_constraints()

    def generate_geometry(self, predicted_radii: np.ndarray, output_filename: str) -> np.ndarray:
        """
        Executes the full geometric pipeline.
        """
        if len(predicted_radii) != self.num_nodes:
            raise ValueError(f"Expected exactly {self.num_nodes} radial predictions, got {len(predicted_radii)}.")

        # Step 0: Domain Constraint Imposition (Radial Clamping)
        clamped_radii = np.clip(predicted_radii, a_min=0.1, a_max=self.r_max)
        
        ratios = []
        for i in range(self.num_nodes):
            j = (i + 1) % self.num_nodes
            r_max_adj = max(clamped_radii[i], clamped_radii[j])
            r_min_adj = min(clamped_radii[i], clamped_radii[j])
            ratios.append(r_max_adj / r_min_adj)

        worst_ratio = max(ratios)

        # For well-behaved ratios, prioritize pure smoothness (tension=0.0)
        # to get the natural curvature of airfoils like the Clark-Y or NACA 2412.
        base_tension = 0.5 if len(predicted_radii) > 6 else 0.0
        
        if worst_ratio <= 2.0:
            tension = base_tension
        elif worst_ratio <= 4.0:
            tension = base_tension + 0.5 * (worst_ratio - 2.0) / 2.0
        else:
            tension = 0.75
        
        # Step 1: Polar to Cartesian Conversion
        x_coords = self.centroid_x + clamped_radii * np.cos(self.angles)
        y_coords = self.centroid_y + clamped_radii * np.sin(self.angles)
        
        # Close the loop for the spline algorithm
        x_coords = np.append(x_coords, x_coords[0])
        y_coords = np.append(y_coords, y_coords[0])
        
        # Step 1b: Cardinal Spline Generation
        x_spline, y_spline = self._cardinal_spline(
            x_coords[:-1], y_coords[:-1], tension=tension, n_samples=2000
        )
        
        x_spline = np.clip(x_spline, 3.0, self.nx - 4.0)
        y_spline = np.clip(y_spline, 3.0, self.ny - 4.0)
        
        self.last_x_coords = x_coords
        self.last_y_coords = y_coords
        self.last_x_spline = x_spline
        self.last_y_spline = y_spline
        
        # Step 2: Rasterization (Vector to Grid)
        self.fairing_mask = np.zeros((self.ny, self.nx), dtype=np.uint8)
        
        # 1. Fill the inside of the polygon
        rr, cc = polygon(y_spline, x_spline, shape=(self.ny, self.nx))
        self.fairing_mask[rr, cc] = 1 
        
        # 2. Ensure Connectivity (Anti-Island Perimeter Trace)
        perim_r = np.clip(np.round(y_spline).astype(int), 0, self.ny - 1)
        perim_c = np.clip(np.round(x_spline).astype(int), 0, self.nx - 1)
        self.fairing_mask[perim_r, perim_c] = 1

        # 3. Morphological Dilation (FAIRING ONLY)
        blunt_brush = np.ones((2, 2))
        self.fairing_mask = binary_dilation(self.fairing_mask, structure=blunt_brush).astype(np.uint8)

        # Step 3: Payload Constraint Imposition (The Boolean OR)
        final_binary_mask = np.logical_or(self.fairing_mask, self.payload_mask).astype(np.uint8)
        
        # Hard crop: Ensure no solid/fairing cells exist outside the allowed constraint volume
        final_binary_mask = np.logical_and(final_binary_mask, self.domain_mask).astype(np.uint8)
        self.binary_mask = final_binary_mask
        
        # Step 4: Fluidchen Format Conversion
        fluidchen_mask = np.zeros((self.ny, self.nx), dtype=np.uint8)
        
        fluidchen_mask[final_binary_mask == 1] = 3
        fluidchen_mask[0, :] = 3
        fluidchen_mask[-1, :] = 3
        fluidchen_mask[1:-1, 0] = 1
        fluidchen_mask[1:-1, -1] = 2

        self._export_pgm(fluidchen_mask, output_filename)
        print(f"[DEBUG] GeometryEngine: Fluidchen-ready fairing successfully exported to {output_filename}")
        
        return fluidchen_mask


    def _cardinal_spline(
        self,
        x_pts: np.ndarray,
        y_pts: np.ndarray,
        tension: float = 0.5,
        n_samples: int = 2000,
    ) -> tuple:
        """Evaluates a closed Cardinal spline through the given control points."""
        n = len(x_pts)
        sps = max(n_samples // n, 4)

        xs, ys = [], []
        s = 1.0 - tension

        for i in range(n):
            p0 = np.array([x_pts[(i - 1) % n], y_pts[(i - 1) % n]])
            p1 = np.array([x_pts[i],            y_pts[i]])
            p2 = np.array([x_pts[(i + 1) % n],  y_pts[(i + 1) % n]])
            p3 = np.array([x_pts[(i + 2) % n],  y_pts[(i + 2) % n]])

            m1 = s * (p2 - p0)  
            m2 = s * (p3 - p1)   

            t_vals = np.linspace(0.0, 1.0, sps, endpoint=False)
            t2 = t_vals ** 2
            t3 = t_vals ** 3

            h00 =  2*t3 - 3*t2 + 1   
            h10 =    t3 - 2*t2 + t_vals  
            h01 = -2*t3 + 3*t2        
            h11 =    t3 -   t2        

            seg_x = h00*p1[0] + h10*m1[0] + h01*p2[0] + h11*m2[0]
            seg_y = h00*p1[1] + h10*m1[1] + h01*p2[1] + h11*m2[1]

            xs.append(seg_x)
            ys.append(seg_y)

        x_spline = np.concatenate(xs)
        y_spline = np.concatenate(ys)

        x_spline = np.append(x_spline, x_spline[0])
        y_spline = np.append(y_spline, y_spline[0])

        return x_spline, y_spline

    def _calculate_centroid(self, mask: np.ndarray) -> tuple:
        """Finds the geometric center of the solid payload cells."""
        y_indices, x_indices = np.where(mask == 1)
        if len(y_indices) == 0:
            raise ValueError("Payload mask is entirely empty (no solid cells found).")
        return int(np.mean(y_indices)), int(np.mean(x_indices))

    def _calculate_radial_constraints(self) -> np.ndarray:
        """
        Ray-casts from the centroid along the dynamic angles to find where the
        ray exits the Constraint Volume.

        The Constraint Volume mask uses the same convention as the Payload
        mask: `1` marks cells INSIDE the allowed bounding box, `0` marks
        cells outside it. The ray is allowed to travel through `1` cells;
        the limit is the last `1` cell reached before hitting a `0` cell
        (exiting the box) or falling off the grid entirely.
        """
        r_max_limits = np.zeros(self.num_nodes)
        max_search_distance = max(self.nx, self.ny)

        for i, angle in enumerate(self.angles):
            last_inside_r = 0
            for r in range(1, max_search_distance):
                test_x = int(self.centroid_x + r * np.cos(angle))
                test_y = int(self.centroid_y + r * np.sin(angle))

                if (test_x < 0 or test_x >= self.nx or
                        test_y < 0 or test_y >= self.ny or
                        self.domain_mask[test_y, test_x] == 0):
                    # Stepped outside the grid or outside the constraint box.
                    break

                last_inside_r = r

            r_max_limits[i] = max(0.1, last_inside_r - 0.8)

        print(f"[DEBUG] GeometryEngine: Calculated r_max constraints: {r_max_limits}")
        return r_max_limits

    def _load_pgm(self, filepath: str) -> np.ndarray:
        """Reads a .pgm file and flattens all non-zero values to 1 for internal logic."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"PGM file not found: {filepath}")
            
        with open(filepath, 'r') as f:
            lines = f.readlines()
            
        lines = [line.strip() for line in lines if not line.startswith('#') and line.strip() != '']
        
        if lines[0] != 'P2':
            raise ValueError("Only standard ASCII PGM (P2) files are supported.")
            
        dimensions = lines[1].split()
        nx, ny = int(dimensions[0]), int(dimensions[1])
        
        _ = int(lines[2]) 
        
        data = []
        for line in lines[3:]:
            data.extend([int(val) for val in line.split()])
            
        mask = np.array(data).reshape((ny, nx))
        mask = np.where(mask > 0, 1, 0)
        return mask

    def _export_pgm(self, mask: np.ndarray, filename: str):
        """Writes the discrete multi-value array to a Fluidchen-ready ASCII .pgm."""
        ny, nx = mask.shape
        with open(filename, 'w') as f:
            f.write("P2\n")
            f.write("# Geometry file generated by Neuro_Python Geometry Engine\n")
            f.write(f"{nx} {ny}\n")
            f.write("3\n") 
            
            for row in mask:
                line = " ".join(str(int(val)) for val in row)
                f.write(line + "\n")
            
            f.write("\n# Legend:\n# 0  Fluid\n# 1  Inflow\n# 2  Outflow\n# 3  Wall/Obstacle\n")

    def _rasterize_polygon(self, polygon_coords: np.ndarray, domain_bounds: Dict) -> np.ndarray:
        xlength = float(domain_bounds["xlength"])
        ylength = float(domain_bounds["ylength"])
        imax = int(domain_bounds["imax"])
        jmax = int(domain_bounds["jmax"])

        nx = imax + 2
        ny = jmax + 2

        scale_x = imax / xlength
        scale_y = jmax / ylength

        grid = np.zeros((ny, nx), dtype=np.uint8)
        grid_x = 1.0 + polygon_coords[:, 0].astype(float) * scale_x
        grid_y = 1.0 + polygon_coords[:, 1].astype(float) * scale_y

        rr, cc = polygon(grid_y, grid_x, grid.shape)
        grid[rr, cc] = 1
        return grid