"""Correction-factor predictor mapping Sigmoid outputs to physical radial bounds."""

import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from aerodynamic_optimizer.geometry_engine import GeometryEngine

from .predictor import ControlParametersPredictor


class CorrectionFactorToRadiusRangePredictor(ControlParametersPredictor):
    """Predictor that outputs relative correction factors in ``[0, 1]`` and maps
    them to physical radii ``[r_min, r_max]`` using :class:`GeometryEngine`.
    """

    def __init__(
        self,
        *args: Any,
        geometry_engine: Optional[GeometryEngine] = None,
        **kwargs: Any,
    ) -> None:
        self.geometry_engine = geometry_engine
        super().__init__(*args, **kwargs)

    def _build_network(self) -> None:
        """Construct GNN and MLP layers, replacing final activation with Sigmoid."""
        super()._build_network()
        self.mlp_layers[-1] = torch.nn.Sigmoid()

    def predicted_values(
        self,
        geometry_id: Optional[int] = None,
        payload_coords: Optional[np.ndarray] = None,
        constraint_coords: Optional[np.ndarray] = None,
        boundary_coords: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Predict factors in ``[0, 1]`` and map them to physical radii."""
        factors = super().predicted_values(
            geometry_id=geometry_id,
            payload_coords=payload_coords,
            constraint_coords=constraint_coords,
            boundary_coords=boundary_coords,
            **kwargs,
        )

        if payload_coords is None or constraint_coords is None:
            return factors * 25.0

        r_min, r_max = self._calculate_radial_constraints_in_predictor(
            payload_coords=payload_coords,
            constraint_coords=constraint_coords,
            domain_bounds=kwargs.get("domain_bounds"),
        )
        return r_min + factors * (r_max - r_min)

    def _calculate_radial_constraints_in_predictor(
        self,
        payload_coords: np.ndarray,
        constraint_coords: np.ndarray,
        domain_bounds: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Delegate ``(r_min, r_max)`` ray-casting to :class:`GeometryEngine`."""
        bounds = domain_bounds or self._parse_simulation_bounds()
        num_nodes = self.config["architecture"]["mlp"].get("output_features", 6)

        engine = self.geometry_engine or GeometryEngine(
            num_nodes=num_nodes,
            domain_bounds=bounds,
        )
        return engine.compute_radial_bounds(
            payload_coords=payload_coords,
            constraint_coords=constraint_coords,
            domain_bounds=bounds,
            num_nodes=num_nodes,
        )

    def _parse_simulation_bounds(self) -> Dict[str, Any]:
        """Fallback lookup for Fluidchen ``.dat`` domain bounds."""
        bounds: Dict[str, Any] = {
            "xlength": 10.0,
            "ylength": 2.0,
            "imax": 100,
            "jmax": 20,
        }

        sim_dir = getattr(self, "simulation_dir", None)
        if not sim_dir or not os.path.exists(sim_dir):
            return bounds

        dat_files = [
            os.path.join(sim_dir, f)
            for f in os.listdir(sim_dir)
            if f.endswith(".dat")
        ]
        if not dat_files:
            return bounds

        try:
            parsed: Dict[str, Any] = {}
            with open(dat_files[0], "r", encoding="utf-8") as f:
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

            if {"xlength", "ylength", "imax", "jmax"}.issubset(parsed.keys()):
                return parsed
        except Exception:
            pass

        return bounds
