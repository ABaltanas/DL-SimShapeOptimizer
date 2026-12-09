"""Shared data transfer contracts across aerodynamic_optimizer modules.

All contracts are pure dataclasses with zero dependency on PyTorch, CFD
solvers, or UI frameworks, ensuring strictly acyclic module boundaries.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np


@dataclass(frozen=True)
class DomainBounds:
    """Physical domain dimensions and Cartesian grid resolution."""

    xlength: float
    ylength: float
    imax: int
    jmax: int

    @classmethod
    def from_dict(cls, data: Union["DomainBounds", Dict[str, Any]]) -> "DomainBounds":
        """Construct a ``DomainBounds`` instance from a mapping or existing instance."""
        if isinstance(data, cls):
            return data
        return cls(
            xlength=float(data["xlength"]),
            ylength=float(data["ylength"]),
            imax=int(data["imax"]),
            jmax=int(data["jmax"]),
        )

    def to_dict(self) -> Dict[str, Union[float, int]]:
        """Return a plain dictionary representation."""
        return {
            "xlength": self.xlength,
            "ylength": self.ylength,
            "imax": self.imax,
            "jmax": self.jmax,
        }

    def __getitem__(self, key: str) -> Union[float, int]:
        """Support legacy dictionary-style indexing (e.g. ``bounds['xlength']``)."""
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        """Support legacy ``dict.get`` lookups."""
        return self.to_dict().get(key, default)


@dataclass(frozen=True)
class DesignCase:
    """Immutable 2D aerodynamic packaging specification for a single case."""

    case_id: Union[int, str]
    payload_coords: np.ndarray
    constraint_coords: np.ndarray
    boundary_coords: np.ndarray

    @classmethod
    def from_tuple(
        cls,
        case_id: Union[int, str],
        case_tuple: Tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> "DesignCase":
        """Create a ``DesignCase`` from a legacy ``(payload, constraint, boundary)`` tuple."""
        payload, constraint, boundary = case_tuple
        return cls(
            case_id=case_id,
            payload_coords=np.asarray(payload, dtype=float),
            constraint_coords=np.asarray(constraint, dtype=float),
            boundary_coords=np.asarray(boundary, dtype=float),
        )


@dataclass(frozen=True)
class GeometryResult:
    """Immutable rasterized fairing geometry and spline metadata."""

    binary_mask: np.ndarray
    fluidchen_mask: np.ndarray
    payload_mask: np.ndarray
    domain_mask: np.ndarray
    centroid_x: int
    centroid_y: int
    angles: np.ndarray
    r_min: np.ndarray
    r_max: np.ndarray
    ctrl_x: np.ndarray
    ctrl_y: np.ndarray
    spline_x: np.ndarray
    spline_y: np.ndarray


@dataclass(frozen=True)
class FlowFrame:
    """Single CFD flow-field snapshot in a solver-agnostic representation."""

    points: np.ndarray
    pressure: np.ndarray
    velocity: np.ndarray
    geometry: np.ndarray
    source_name: str = ""


@dataclass(frozen=True)
class SimulationOutput:
    """Standardized CFD solver output contract consumed by PhysicsCoefficientEngine."""

    status: str
    output_dir: Path
    flow_frames: Optional[List[FlowFrame]] = None
    cd_series: Optional[np.ndarray] = None
    diverged: bool = False


@dataclass(frozen=True)
class TrainingSnapshot:
    """Read-only snapshot of optimization state pushed to monitoring UIs."""

    epoch: int = 0
    max_generations: int = 0
    candidate_idx: int = 0
    batch_size: int = 0
    num_nodes: int = 0
    num_cases: int = 0
    best_cd: float = float("inf")
    current_epoch_mean_cd: float = 100.0
    sigma: float = 0.0
    history_generations: List[int] = field(default_factory=list)
    history_best_cd: List[float] = field(default_factory=list)
    history_mean_cd: List[float] = field(default_factory=list)
    history_sigma: List[float] = field(default_factory=list)
    epoch_times: List[float] = field(default_factory=list)
    candidate_times: List[float] = field(default_factory=list)
    domain_bounds: Optional[DomainBounds] = None
    workspace_base: Optional[Path] = None
    study_dir: Optional[Path] = None
    latest_mask: Optional[np.ndarray] = None
