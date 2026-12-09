"""Parametric 2D aerodynamic fairing geometry generator and ray-casting engine."""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.ndimage import binary_dilation
from skimage.draw import polygon

from aerodynamic_optimizer.contracts import DomainBounds, GeometryResult


class GeometryEngine:
    """Builds rasterized 2D fairing masks from polar control radii.

    Supports two usage modes:

    * **Stateless service mode (recommended)**: Instantiate once with
      ``GeometryEngine(num_nodes=..., domain_bounds=...)`` and call
      :meth:`compute_radial_bounds` or :meth:`build_fairing` for any case.
    * **Legacy per-case mode**: Instantiate with ``payload_path`` and
      ``domain_path`` (ASCII P2 ``.pgm`` paths or coordinate arrays) and call
      :meth:`generate_geometry`.
    """

    def __init__(
        self,
        payload_path: Optional[Union[str, Path, np.ndarray, List]] = None,
        domain_path: Optional[Union[str, Path, np.ndarray, List]] = None,
        num_nodes: int = 6,
        domain_bounds: Optional[Union[DomainBounds, Dict]] = None,
    ):
        self.num_nodes = int(num_nodes)
        self.domain_bounds: Optional[DomainBounds] = (
            DomainBounds.from_dict(domain_bounds) if domain_bounds is not None else None
        )
        self.angles = np.linspace(0, 2 * np.pi, self.num_nodes, endpoint=False)

        # Stateless mode when no per-case geometry inputs are bound at init time
        if payload_path is None and domain_path is None:
            return

        if payload_path is None or domain_path is None:
            raise ValueError(
                "Both payload_path and domain_path must be provided together "
                "when initializing GeometryEngine in per-case mode."
            )

        print(
            f"[DEBUG] GeometryEngine: Loading payload and constraint-volume "
            f"masks for {self.num_nodes} nodes..."
        )
        self.payload_mask, self.domain_mask = self._load_or_rasterize_masks(
            payload_path, domain_path, self.domain_bounds
        )
        self.ny, self.nx = self.payload_mask.shape
        print(
            f"[DEBUG] GeometryEngine: Grid dimensions set to "
            f"Nx={self.nx}, Ny={self.ny}"
        )

        self.centroid_y, self.centroid_x = self._calculate_centroid(self.payload_mask)
        print(
            f"[DEBUG] GeometryEngine: Payload centroid established at "
            f"(X:{self.centroid_x}, Y:{self.centroid_y})"
        )

        if self.domain_mask[self.centroid_y, self.centroid_x] == 0:
            raise ValueError(
                "Payload centroid lies outside the Constraint Volume. "
                "The constraint-volume mask must fully enclose the payload."
            )

        self.r_max = self._ray_cast_r_max(
            self.domain_mask, self.centroid_x, self.centroid_y, self.angles
        )
        print(f"[DEBUG] GeometryEngine: Calculated r_max constraints: {self.r_max}")

    # =====================================================================
    # STATELESS PUBLIC API
    # =====================================================================
    def compute_radial_bounds(
        self,
        payload_coords: Union[np.ndarray, List],
        constraint_coords: Union[np.ndarray, List],
        domain_bounds: Optional[Union[DomainBounds, Dict]] = None,
        num_nodes: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute per-angle ``(r_min, r_max)`` radial limits in grid cells.

        Parameters
        ----------
        payload_coords : array-like
            Physical vertices of the solid payload polygon.
        constraint_coords : array-like
            Physical vertices of the packaging constraint polygon.
        domain_bounds : DomainBounds or dict, optional
            Overrides ``self.domain_bounds`` for this call.
        num_nodes : int, optional
            Overrides ``self.num_nodes`` for this call.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            ``(r_min_limits, r_max_limits)`` arrays of length ``num_nodes``.
        """
        bounds = self._resolve_bounds(domain_bounds)
        nodes = int(num_nodes) if num_nodes is not None else self.num_nodes
        angles = np.linspace(0, 2 * np.pi, nodes, endpoint=False)

        payload_arr = np.asarray(payload_coords, dtype=float)
        constraint_arr = np.asarray(constraint_coords, dtype=float)

        payload_mask = self._rasterize_polygon(payload_arr, bounds)
        domain_mask = self._rasterize_polygon(constraint_arr, bounds)
        ny, nx = payload_mask.shape

        y_indices, x_indices = np.where(payload_mask == 1)
        if len(y_indices) == 0:
            scale_x = bounds.imax / bounds.xlength
            scale_y = bounds.jmax / bounds.ylength
            centroid_x = int(np.mean(1.0 + payload_arr[:, 0] * scale_x))
            centroid_y = int(np.mean(1.0 + payload_arr[:, 1] * scale_y))
        else:
            centroid_y = int(np.mean(y_indices))
            centroid_x = int(np.mean(x_indices))

        r_min = self._ray_cast_r_min(payload_mask, centroid_x, centroid_y, angles)
        raw_r_max = self._ray_cast_r_max(domain_mask, centroid_x, centroid_y, angles)
        r_max = np.maximum(r_min + 0.5, raw_r_max)
        return r_min, r_max

    def build_fairing(
        self,
        payload_coords: Union[str, Path, np.ndarray, List],
        constraint_coords: Union[str, Path, np.ndarray, List],
        predicted_radii: np.ndarray,
        domain_bounds: Optional[Union[DomainBounds, Dict]] = None,
        output_filename: Optional[Union[str, Path]] = None,
    ) -> GeometryResult:
        """Build a fairing purely from inputs and return a ``GeometryResult``.

        Does not mutate per-case state on ``self``.
        """
        bounds = (
            DomainBounds.from_dict(domain_bounds)
            if domain_bounds is not None
            else self.domain_bounds
        )
        payload_mask, domain_mask = self._load_or_rasterize_masks(
            payload_coords, constraint_coords, bounds
        )
        centroid_y, centroid_x = self._calculate_centroid(payload_mask)

        if domain_mask[centroid_y, centroid_x] == 0:
            raise ValueError(
                "Payload centroid lies outside the Constraint Volume. "
                "The constraint-volume mask must fully enclose the payload."
            )

        r_min = self._ray_cast_r_min(payload_mask, centroid_x, centroid_y, self.angles)
        r_max = self._ray_cast_r_max(domain_mask, centroid_x, centroid_y, self.angles)

        return self._build_from_masks(
            payload_mask=payload_mask,
            domain_mask=domain_mask,
            centroid_x=centroid_x,
            centroid_y=centroid_y,
            r_min=r_min,
            r_max=r_max,
            predicted_radii=predicted_radii,
            output_filename=output_filename,
        )

    # =====================================================================
    # LEGACY PER-CASE API
    # =====================================================================
    def generate_geometry(
        self,
        predicted_radii: np.ndarray,
        output_filename: Optional[Union[str, Path]] = None,
    ) -> np.ndarray:
        """Build fairing for the case bound at ``__init__`` time.

        When ``output_filename`` is None, builds and stores masks in memory
        without writing a ``.pgm`` file to disk.
        """
        if not hasattr(self, "payload_mask") or not hasattr(self, "domain_mask"):
            raise RuntimeError(
                "GeometryEngine was initialized in stateless mode. "
                "Call build_fairing(payload_coords, constraint_coords, radii) instead."
            )

        r_min = self._ray_cast_r_min(
            self.payload_mask, self.centroid_x, self.centroid_y, self.angles
        )
        result = self._build_from_masks(
            payload_mask=self.payload_mask,
            domain_mask=self.domain_mask,
            centroid_x=self.centroid_x,
            centroid_y=self.centroid_y,
            r_min=r_min,
            r_max=self.r_max,
            predicted_radii=predicted_radii,
            output_filename=output_filename,
        )

        # Preserve legacy attributes inspected by tests and plotting helpers
        self.last_x_coords = result.ctrl_x
        self.last_y_coords = result.ctrl_y
        self.last_x_spline = result.spline_x
        self.last_y_spline = result.spline_y
        self.binary_mask = result.binary_mask
        return result.fluidchen_mask

    # =====================================================================
    # INTERNAL GEOMETRY PIPELINE
    # =====================================================================
    def _build_from_masks(
        self,
        payload_mask: np.ndarray,
        domain_mask: np.ndarray,
        centroid_x: int,
        centroid_y: int,
        r_min: np.ndarray,
        r_max: np.ndarray,
        predicted_radii: np.ndarray,
        output_filename: Optional[Union[str, Path]] = None,
    ) -> GeometryResult:
        if len(predicted_radii) != self.num_nodes:
            raise ValueError(
                f"Expected exactly {self.num_nodes} radial predictions, "
                f"got {len(predicted_radii)}."
            )

        ny, nx = payload_mask.shape

        # Step 0: Domain Constraint Imposition (Radial Clamping)
        clamped_radii = np.clip(predicted_radii, a_min=0.1, a_max=r_max)

        ratios = []
        for i in range(self.num_nodes):
            j = (i + 1) % self.num_nodes
            r_max_adj = max(clamped_radii[i], clamped_radii[j])
            r_min_adj = min(clamped_radii[i], clamped_radii[j])
            ratios.append(r_max_adj / r_min_adj)

        worst_ratio = max(ratios)
        base_tension = 0.5 if len(predicted_radii) > 6 else 0.0

        if worst_ratio <= 2.0:
            tension = base_tension
        elif worst_ratio <= 4.0:
            tension = base_tension + 0.5 * (worst_ratio - 2.0) / 2.0
        else:
            tension = 0.75

        # Step 1: Polar to Cartesian Conversion
        x_coords = centroid_x + clamped_radii * np.cos(self.angles)
        y_coords = centroid_y + clamped_radii * np.sin(self.angles)
        x_coords = np.append(x_coords, x_coords[0])
        y_coords = np.append(y_coords, y_coords[0])

        # Step 1b: Cardinal Spline Generation
        x_spline, y_spline = self._cardinal_spline(
            x_coords[:-1], y_coords[:-1], tension=tension, n_samples=2000
        )
        x_spline = np.clip(x_spline, 3.0, nx - 4.0)
        y_spline = np.clip(y_spline, 3.0, ny - 4.0)

        # Step 2: Rasterization (Vector to Grid)
        fairing_mask = np.zeros((ny, nx), dtype=np.uint8)
        rr, cc = polygon(y_spline, x_spline, shape=(ny, nx))
        fairing_mask[rr, cc] = 1

        # Anti-island perimeter trace
        perim_r = np.clip(np.round(y_spline).astype(int), 0, ny - 1)
        perim_c = np.clip(np.round(x_spline).astype(int), 0, nx - 1)
        fairing_mask[perim_r, perim_c] = 1

        # Morphological dilation (fairing only)
        blunt_brush = np.ones((2, 2))
        fairing_mask = binary_dilation(fairing_mask, structure=blunt_brush).astype(
            np.uint8
        )
        self.fairing_mask = fairing_mask

        # Step 3: Payload OR + Constraint Volume AND
        final_binary_mask = np.logical_or(fairing_mask, payload_mask).astype(np.uint8)
        final_binary_mask = np.logical_and(final_binary_mask, domain_mask).astype(
            np.uint8
        )

        # Step 4: Fluidchen multi-value mask encoding
        fluidchen_mask = np.zeros((ny, nx), dtype=np.uint8)
        fluidchen_mask[final_binary_mask == 1] = 3
        fluidchen_mask[0, :] = 3
        fluidchen_mask[-1, :] = 3
        fluidchen_mask[1:-1, 0] = 1
        fluidchen_mask[1:-1, -1] = 2

        if output_filename is not None:
            self._export_pgm(fluidchen_mask, str(output_filename))
            print(
                f"[DEBUG] GeometryEngine: Fluidchen-ready fairing successfully "
                f"exported to {output_filename}"
            )

        return GeometryResult(
            binary_mask=final_binary_mask,
            fluidchen_mask=fluidchen_mask,
            payload_mask=payload_mask,
            domain_mask=domain_mask,
            centroid_x=centroid_x,
            centroid_y=centroid_y,
            angles=self.angles.copy(),
            r_min=r_min,
            r_max=r_max,
            ctrl_x=x_coords,
            ctrl_y=y_coords,
            spline_x=x_spline,
            spline_y=y_spline,
        )

    def _resolve_bounds(
        self, domain_bounds: Optional[Union[DomainBounds, Dict]]
    ) -> DomainBounds:
        if domain_bounds is not None:
            return DomainBounds.from_dict(domain_bounds)
        if self.domain_bounds is not None:
            return self.domain_bounds
        raise ValueError(
            "domain_bounds must be provided when passing coordinates "
            "instead of PGM paths."
        )

    def _load_or_rasterize_masks(
        self,
        payload_input: Union[str, Path, np.ndarray, List],
        domain_input: Union[str, Path, np.ndarray, List],
        domain_bounds: Optional[DomainBounds],
    ) -> Tuple[np.ndarray, np.ndarray]:
        if isinstance(payload_input, (str, Path)):
            payload_mask = self._load_pgm(str(payload_input))
        else:
            bounds = self._resolve_bounds(domain_bounds)
            payload_mask = self._rasterize_polygon(np.asarray(payload_input), bounds)

        if isinstance(domain_input, (str, Path)):
            domain_mask = self._load_pgm(str(domain_input))
        else:
            bounds = self._resolve_bounds(domain_bounds)
            domain_mask = self._rasterize_polygon(np.asarray(domain_input), bounds)

        if payload_mask.shape != domain_mask.shape:
            raise ValueError(
                "Payload and Constraint Volume grids must have identical dimensions."
            )
        return payload_mask, domain_mask

    def _cardinal_spline(
        self,
        x_pts: np.ndarray,
        y_pts: np.ndarray,
        tension: float = 0.5,
        n_samples: int = 2000,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate a closed Cardinal spline through the given control points."""
        n = len(x_pts)
        sps = max(n_samples // n, 4)

        xs, ys = [], []
        s = 1.0 - tension

        for i in range(n):
            p0 = np.array([x_pts[(i - 1) % n], y_pts[(i - 1) % n]])
            p1 = np.array([x_pts[i], y_pts[i]])
            p2 = np.array([x_pts[(i + 1) % n], y_pts[(i + 1) % n]])
            p3 = np.array([x_pts[(i + 2) % n], y_pts[(i + 2) % n]])

            m1 = s * (p2 - p0)
            m2 = s * (p3 - p1)

            t_vals = np.linspace(0.0, 1.0, sps, endpoint=False)
            t2 = t_vals**2
            t3 = t_vals**3

            h00 = 2 * t3 - 3 * t2 + 1
            h10 = t3 - 2 * t2 + t_vals
            h01 = -2 * t3 + 3 * t2
            h11 = t3 - t2

            seg_x = h00 * p1[0] + h10 * m1[0] + h01 * p2[0] + h11 * m2[0]
            seg_y = h00 * p1[1] + h10 * m1[1] + h01 * p2[1] + h11 * m2[1]

            xs.append(seg_x)
            ys.append(seg_y)

        x_spline = np.concatenate(xs)
        y_spline = np.concatenate(ys)
        x_spline = np.append(x_spline, x_spline[0])
        y_spline = np.append(y_spline, y_spline[0])
        return x_spline, y_spline

    def _calculate_centroid(self, mask: np.ndarray) -> Tuple[int, int]:
        """Find the geometric center ``(centroid_y, centroid_x)`` of solid cells."""
        y_indices, x_indices = np.where(mask == 1)
        if len(y_indices) == 0:
            raise ValueError("Payload mask is entirely empty (no solid cells found).")
        return int(np.mean(y_indices)), int(np.mean(x_indices))

    @staticmethod
    def _ray_cast_r_min(
        payload_mask: np.ndarray,
        centroid_x: int,
        centroid_y: int,
        angles: np.ndarray,
    ) -> np.ndarray:
        """Ray-cast from centroid to find where each ray exits the payload."""
        ny, nx = payload_mask.shape
        r_min_limits = np.zeros(len(angles))
        max_search_distance = max(nx, ny)

        for i, angle in enumerate(angles):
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

        return r_min_limits

    @staticmethod
    def _ray_cast_r_max(
        domain_mask: np.ndarray,
        centroid_x: int,
        centroid_y: int,
        angles: np.ndarray,
    ) -> np.ndarray:
        """Ray-cast from centroid to find where each ray exits the constraint volume."""
        ny, nx = domain_mask.shape
        r_max_limits = np.zeros(len(angles))
        max_search_distance = max(nx, ny)

        for i, angle in enumerate(angles):
            last_inside_r = 0
            for r in range(1, max_search_distance):
                test_x = int(centroid_x + r * np.cos(angle))
                test_y = int(centroid_y + r * np.sin(angle))

                if (
                    test_x < 0
                    or test_x >= nx
                    or test_y < 0
                    or test_y >= ny
                    or domain_mask[test_y, test_x] == 0
                ):
                    break

                last_inside_r = r

            r_max_limits[i] = max(0.1, last_inside_r - 0.8)

        return r_max_limits

    def _calculate_radial_constraints(self) -> np.ndarray:
        """Legacy helper returning ``r_max`` for the bound case."""
        return self._ray_cast_r_max(
            self.domain_mask, self.centroid_x, self.centroid_y, self.angles
        )

    def _load_pgm(self, filepath: str) -> np.ndarray:
        """Read an ASCII P2 ``.pgm`` file and binarize non-zero cells to 1."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"PGM file not found: {filepath}")

        with open(filepath, "r", encoding="utf-8") as f:
            lines = f.readlines()

        lines = [
            line.strip()
            for line in lines
            if not line.startswith("#") and line.strip() != ""
        ]

        if lines[0] != "P2":
            raise ValueError("Only standard ASCII PGM (P2) files are supported.")

        dimensions = lines[1].split()
        nx, ny = int(dimensions[0]), int(dimensions[1])

        data = []
        for line in lines[3:]:
            data.extend([int(val) for val in line.split()])

        mask = np.array(data).reshape((ny, nx))
        return np.where(mask > 0, 1, 0)

    def _export_pgm(self, mask: np.ndarray, filename: str) -> None:
        """Write a multi-value Fluidchen mask to an ASCII P2 ``.pgm`` file."""
        ny, nx = mask.shape
        with open(filename, "w", encoding="utf-8") as f:
            f.write("P2\n")
            f.write("# Geometry file generated by DL-SimShapeOptimizer GeometryEngine\n")
            f.write(f"{nx} {ny}\n")
            f.write("3\n")
            for row in mask:
                f.write(" ".join(str(int(val)) for val in row) + "\n")
            f.write(
                "\n# Legend:\n# 0  Fluid\n# 1  Inflow\n# 2  Outflow\n# 3  Wall/Obstacle\n"
            )

    def _rasterize_polygon(
        self,
        polygon_coords: np.ndarray,
        domain_bounds: Union[DomainBounds, Dict],
    ) -> np.ndarray:
        """Rasterize physical polygon coordinates onto the ``(jmax+2, imax+2)`` grid."""
        bounds = DomainBounds.from_dict(domain_bounds)
        nx = bounds.imax + 2
        ny = bounds.jmax + 2
        scale_x = bounds.imax / bounds.xlength
        scale_y = bounds.jmax / bounds.ylength

        grid = np.zeros((ny, nx), dtype=np.uint8)
        grid_x = 1.0 + polygon_coords[:, 0].astype(float) * scale_x
        grid_y = 1.0 + polygon_coords[:, 1].astype(float) * scale_y

        rr, cc = polygon(grid_y, grid_x, grid.shape)
        grid[rr, cc] = 1
        return grid
