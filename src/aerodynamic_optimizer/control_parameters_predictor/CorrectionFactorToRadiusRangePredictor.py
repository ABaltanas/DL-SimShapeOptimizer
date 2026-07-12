import os
from typing import Any, Dict, Optional, Tuple
import numpy as np
import torch
from skimage.draw import polygon as sk_polygon

from .ControlParametersPredictor import ControlParametersPredictor


class CorrectionFactorToRadiusRangePredictor(ControlParametersPredictor):
    """Predictor that outputs relative correction factors and maps them 
    internally to physical radii values based on payload and constraint boundaries.
    """

    def _build_network(self) -> None:
        """Constructs GNN and MLP layers, replacing the final activation with Sigmoid."""
        super()._build_network()
        # Overwrite final ReLU activation with Sigmoid to restrict factors to [0, 1]
        self.mlp_layers[-1] = torch.nn.Sigmoid()

    def predicted_values(
        self,
        geometry_id: Optional[int] = None,
        payload_coords: Optional[np.ndarray] = None,
        constraint_coords: Optional[np.ndarray] = None,
        boundary_coords: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Runs GNN inference to predict factors in [0, 1], then converts them to physical radii."""
        # 1. Run GNN forward pass (which outputs factors in [0, 1] due to the Sigmoid layer)
        factors = super().predicted_values(
            geometry_id=geometry_id,
            payload_coords=payload_coords,
            constraint_coords=constraint_coords,
            boundary_coords=boundary_coords,
            **kwargs
        )

        if payload_coords is None or constraint_coords is None:
            # Fallback if coordinates are not provided (e.g. mock test cases)
            return factors * 25.0

        # 2. Compute the allowed radius range [r_min, r_max] at each angle
        r_min, r_max = self._calculate_radial_constraints_in_predictor(
            payload_coords=payload_coords,
            constraint_coords=constraint_coords,
            domain_bounds=kwargs.get("domain_bounds"),
        )

        # 3. Map factors to actual physical radii
        radii = r_min + factors * (r_max - r_min)
        return radii

    def _calculate_radial_constraints_in_predictor(
        self,
        payload_coords: np.ndarray,
        constraint_coords: np.ndarray,
        domain_bounds: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Calculates minimum and maximum allowed radius limits per angle.
        
        Performs in-memory rasterization and ray-casting mirroring the GeometryEngine logic.
        """
        # Parse bounds from the template dat file if available
        bounds = domain_bounds or self._parse_simulation_bounds()

        xlength = float(bounds["xlength"])
        ylength = float(bounds["ylength"])
        imax = int(bounds["imax"])
        jmax = int(bounds["jmax"])

        nx = imax + 2
        ny = jmax + 2

        scale_x = imax / xlength
        scale_y = jmax / ylength

        # 1. Build Payload mask in-memory
        payload_mask = np.zeros((ny, nx), dtype=np.uint8)
        grid_x_p = 1.0 + payload_coords[:, 0].astype(float) * scale_x
        grid_y_p = 1.0 + payload_coords[:, 1].astype(float) * scale_y
        rr_p, cc_p = sk_polygon(grid_y_p, grid_x_p, payload_mask.shape)
        payload_mask[rr_p, cc_p] = 1

        # 2. Build Constraint/Domain mask in-memory
        domain_mask = np.zeros((ny, nx), dtype=np.uint8)
        grid_x_d = 1.0 + constraint_coords[:, 0].astype(float) * scale_x
        grid_y_d = 1.0 + constraint_coords[:, 1].astype(float) * scale_y
        rr_d, cc_d = sk_polygon(grid_y_d, grid_x_d, domain_mask.shape)
        domain_mask[rr_d, cc_d] = 1

        # 3. Find Centroid of the payload
        y_indices, x_indices = np.where(payload_mask == 1)
        if len(y_indices) == 0:
            # Fallback to coordinate average if mask is empty
            centroid_y = int(np.mean(grid_y_p))
            centroid_x = int(np.mean(grid_x_p))
        else:
            centroid_y = int(np.mean(y_indices))
            centroid_x = int(np.mean(x_indices))

        # 4. Ray-cast along each node angle
        num_nodes = self.config["architecture"]["mlp"].get("output_features", 6)
        angles = np.linspace(0, 2 * np.pi, num_nodes, endpoint=False)
        r_min_limits = np.zeros(num_nodes)
        r_max_limits = np.zeros(num_nodes)
        max_search_distance = max(nx, ny)

        for i, angle in enumerate(angles):
            # Calculate r_min (payload limit): where ray exits the payload mask
            last_payload_r = 0
            for r in range(1, max_search_distance):
                test_x = int(centroid_x + r * np.cos(angle))
                test_y = int(centroid_y + r * np.sin(angle))

                if test_x < 0 or test_x >= nx or test_y < 0 or test_y >= ny:
                    break

                if payload_mask[test_y, test_x] == 1:
                    last_payload_r = r
                else:
                    break
            
            r_min_limits[i] = last_payload_r + 0.5

            # Calculate r_max (constraint limit): where ray exits the constraint box
            last_inside_r = 0
            for r in range(1, max_search_distance):
                test_x = int(centroid_x + r * np.cos(angle))
                test_y = int(centroid_y + r * np.sin(angle))

                if (test_x < 0 or test_x >= nx or
                        test_y < 0 or test_y >= ny or
                        domain_mask[test_y, test_x] == 0):
                    break

                last_inside_r = r

            r_max_limits[i] = max(r_min_limits[i] + 0.5, last_inside_r - 0.8)

        return r_min_limits, r_max_limits

    def _parse_simulation_bounds(self) -> Dict[str, Any]:
        """Attempts to locate and parse the Fluidchen .dat config file to get domain bounds."""
        bounds = {"xlength": 10.0, "ylength": 2.0, "imax": 100, "jmax": 20}

        # Locate simulation dir
        sim_dir = getattr(self, "simulation_dir", None)
        if not sim_dir or not os.path.exists(sim_dir):
            return bounds

        dat_files = [os.path.join(sim_dir, f) for f in os.listdir(sim_dir) if f.endswith(".dat")]
        if not dat_files:
            return bounds

        dat_path = dat_files[0]
        try:
            parsed = {}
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
                            parsed[key] = float(val)
                        elif key in {"imax", "jmax"}:
                            parsed[key] = int(val)
            
            required = {"xlength", "ylength", "imax", "jmax"}
            if required.issubset(parsed.keys()):
                return parsed
        except Exception:
            pass

        return bounds
