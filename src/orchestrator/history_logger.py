"""Persistence helpers for logging GNN training and inference predictions."""

import json
from pathlib import Path
from typing import Optional, Union

import numpy as np


def log_geometry_prediction(
    study_dir: Path,
    geometry_id: Union[int, str],
    payload_coords: np.ndarray,
    constraint_coords: np.ndarray,
    boundary_coords: np.ndarray,
    predicted_radii: np.ndarray,
    epoch: int,
    candidate: Optional[int] = None,
    cd: Optional[float] = None,
) -> None:
    """Log a GNN prediction, epoch index, candidate index, and drag (Cd) to geometries.json."""
    geometry_dir = Path(study_dir) / "geometry"
    geometry_dir.mkdir(parents=True, exist_ok=True)
    geometries_json_path = geometry_dir / "geometries.json"

    geometries_data = []
    if geometries_json_path.exists():
        try:
            with open(geometries_json_path, "r", encoding="utf-8") as f:
                geometries_data = json.load(f)
        except Exception:
            geometries_data = []

    existing_entry = None
    for entry in geometries_data:
        if entry.get("id") == geometry_id:
            existing_entry = entry
            break

    if existing_entry is None:
        existing_entry = {
            "id": geometry_id,
            "input": {
                "payload_coords": np.asarray(payload_coords).tolist(),
                "constraint_coords": np.asarray(constraint_coords).tolist(),
                "boundary_coords": np.asarray(boundary_coords).tolist(),
            },
            "epochs": [],
        }
        geometries_data.append(existing_entry)

    if "epochs" not in existing_entry:
        existing_entry["epochs"] = []

    # Remove duplicate records for this specific epoch and candidate if they exist
    existing_entry["epochs"] = [
        ep
        for ep in existing_entry["epochs"]
        if not (ep.get("epoch") == epoch and ep.get("candidate") == candidate)
    ]

    epoch_entry = {
        "epoch": epoch,
        "predicted_radii": np.asarray(predicted_radii).tolist(),
    }
    if candidate is not None:
        epoch_entry["candidate"] = candidate
    if cd is not None:
        epoch_entry["cd"] = float(cd)

    existing_entry["epochs"].append(epoch_entry)

    with open(geometries_json_path, "w", encoding="utf-8") as f:
        json.dump(geometries_data, f, indent=4)
