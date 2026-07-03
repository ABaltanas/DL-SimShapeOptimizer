"""Unit tests for the ControlParametersPredictor module."""

import os
from typing import Any, Tuple

import numpy as np
import pytest
import torch

from src.aerodynamic_optimizer.control_parameters_predictor import (
    ControlParametersPredictor,
    CorrectionFactorToRadiusRangePredictor,
)


@pytest.fixture
def dummy_coordinates() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generates dummy physical geometries for tests.

    Returns
    -------
    payload : np.ndarray
        Dummy payload vertices.
    constraint : np.ndarray
        Dummy constraint bounding box.
    boundary : np.ndarray
        Dummy wind tunnel boundaries.
    """
    payload = np.array([[0.4, 0.6], [0.6, 0.6], [0.6, 0.4], [0.4, 0.4]])
    constraint = np.array([[0.2, 0.8], [0.8, 0.8], [0.8, 0.2], [0.2, 0.2]])
    boundary = np.array([[0.0, 1.5], [3.0, 1.5], [3.0, 0.0], [0.0, 0.0]])
    return payload, constraint, boundary


def test_prepare_graph_input(
    dummy_coordinates: Tuple[np.ndarray, np.ndarray, np.ndarray]
) -> None:
    """Verifies that prepare_graph_input correctly constructs GNN inputs."""
    payload, constraint, boundary = dummy_coordinates
    x, edge_index = ControlParametersPredictor.prepare_graph_input(
        payload, constraint, boundary
    )

    # 12 nodes, 3 features each (scaled X, scaled Y, type ID)
    assert x.shape == (12, 3)
    # Check node types
    assert torch.all(x[0:4, 2] == 0.0)
    assert torch.all(x[4:8, 2] == 1.0)
    assert torch.all(x[8:12, 2] == 2.0)

    # Scale check: y-span is 1.5, so scaled coords should be divided by 1.5
    # payload TL y-coordinate is 0.6 -> scaled is 0.6 / 1.5 = 0.4
    assert pytest.approx(x[0, 1].item()) == 0.4

    # Undirected connections: each edge represented in both directions
    # 12 intra-group loop edges + 8 corner edges = 20 edges undirected -> 40 directed
    assert edge_index.shape == (2, 40)


def test_predictor_learning_initialization(tmp_path: Any) -> None:
    """Checks that model initializes correctly in learning mode."""
    study_dir = str(tmp_path / "test_study_init")
    os.makedirs(study_dir, exist_ok=True)
    predictor = ControlParametersPredictor(weights_path=study_dir, mode="learning")
    assert predictor.mode == "learning"
    assert predictor.training
    assert predictor.weights_path is not None
    assert "test_study_init" in predictor.weights_path


def test_predictor_execution_mode_error() -> None:
    """Confirms execution mode requires a weights path."""
    with pytest.raises(ValueError, match="weights_path must be specified"):
        ControlParametersPredictor(mode="execution")


def test_forward_pass(
    tmp_path: Any,
    dummy_coordinates: Tuple[np.ndarray, np.ndarray, np.ndarray]
) -> None:
    """Ensures model outputs exactly 6 non-negative values."""
    payload, constraint, boundary = dummy_coordinates
    x, edge_index = ControlParametersPredictor.prepare_graph_input(
        payload, constraint, boundary
    )

    study_dir = str(tmp_path / "test_study_forward")
    os.makedirs(study_dir, exist_ok=True)
    predictor = ControlParametersPredictor(weights_path=study_dir, mode="learning")
    with torch.no_grad():
        out = predictor(x, edge_index)

    assert out.shape == (6,)
    # Output activation should guarantee non-negative values
    assert torch.all(out >= 0.0)


def test_weights_vector_manipulation(tmp_path: Any) -> None:
    """Tests getter and setter functions for model weight vectors."""
    study_dir = str(tmp_path / "test_study_weights")
    os.makedirs(study_dir, exist_ok=True)
    predictor = ControlParametersPredictor(weights_path=study_dir, mode="learning")
    weights = predictor.get_weights_vector()

    assert isinstance(weights, np.ndarray)
    assert weights.ndim == 1

    # Mutate weights and set them
    new_weights = weights + 0.1
    predictor.set_weights_vector(new_weights)

    updated_weights = predictor.get_weights_vector()
    assert np.allclose(updated_weights, new_weights)


def test_save_and_load_weights(
    tmp_path: Any,
    dummy_coordinates: Tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Ensures serialization checkpoint saves and loads parameters correctly."""
    payload, constraint, boundary = dummy_coordinates
    x, edge_index = ControlParametersPredictor.prepare_graph_input(
        payload, constraint, boundary
    )

    # Instantiate model A, run inference
    study_dir_a = str(tmp_path / "test_study_save_a")
    os.makedirs(study_dir_a, exist_ok=True)
    model_a = ControlParametersPredictor(weights_path=study_dir_a, mode="learning")
    with torch.no_grad():
        out_a = model_a(x, edge_index)

    # Save A's weights to temporary file
    checkpoint_file = str(tmp_path / "model_weights.pt")
    model_a.save_weights(checkpoint_file)
    assert os.path.exists(checkpoint_file)

    # Instantiate model B, load weights, verify outputs match
    model_b = ControlParametersPredictor(
        weights_path=checkpoint_file, mode="execution"
    )
    with torch.no_grad():
        out_b = model_b(x, edge_index)

    assert torch.allclose(out_a, out_b)


def test_execution_mode_weights_modification_error(tmp_path: Any) -> None:
    """Ensures weight modification is strictly prohibited in execution mode."""
    checkpoint_file = str(tmp_path / "model_weights.pt")
    study_dir = str(tmp_path / "learning_study")
    os.makedirs(study_dir, exist_ok=True)
    model_a = ControlParametersPredictor(weights_path=study_dir, mode="learning")
    model_a.save_weights(checkpoint_file)

    model_b = ControlParametersPredictor(
        weights_path=checkpoint_file, mode="execution"
    )

    # Calling set_weights_vector should raise PermissionError
    weights = model_b.get_weights_vector()
    with pytest.raises(PermissionError, match="Weight modification is only allowed"):
        model_b.set_weights_vector(weights)

    # Calling save_weights should raise PermissionError
    with pytest.raises(PermissionError, match="Saving weights is only allowed"):
        model_b.save_weights(checkpoint_file)


def test_load_geometry_and_simulation(tmp_path: Any) -> None:
    """Tests load_geometry_and_simulation in both learning and execution modes."""
    import json

    # 1. Prepare dummy geometries.json content
    geom_data = [
        {
            "id": 42,
            "input": {
                "payload_coords": [[0.4, 0.6], [0.6, 0.6], [0.6, 0.4], [0.4, 0.4]],
                "constraint_coords": [[0.2, 0.8], [0.8, 0.8], [0.8, 0.2], [0.2, 0.2]],
                "boundary_coords": [[0.0, 1.5], [3.0, 1.5], [3.0, 0.0], [0.0, 0.0]],
            }
        }
    ]

    # Create dummy study folders
    study_dir = str(tmp_path / "test_study")
    os.makedirs(os.path.join(study_dir, "geometry"), exist_ok=True)
    os.makedirs(os.path.join(study_dir, "simulation"), exist_ok=True)

    json_path = os.path.join(study_dir, "geometry", "geometries.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(geom_data, f)

    dat_path = os.path.join(study_dir, "simulation", "ChannelWithObstacle.dat")
    with open(dat_path, "w", encoding="utf-8") as f:
        f.write("GridSize: 100 50\n")

    # Instantiate in learning mode
    predictor_l = ControlParametersPredictor(weights_path=study_dir, mode="learning")
    coords, dat_file = predictor_l.load_geometry_and_simulation(geometry_id=42)

    assert isinstance(coords, tuple)
    assert coords[0].shape == (4, 2)
    assert dat_file == dat_path

    # Check that asking for non-existing ID raises error
    with pytest.raises(ValueError, match="Geometry with ID 999 not found"):
        predictor_l.load_geometry_and_simulation(geometry_id=999)

    # Save weights so they exist for execution mode
    predictor_l.save_weights()

    # Instantiate in execution mode
    predictor_e = ControlParametersPredictor(weights_path=study_dir, mode="execution")

    # Requires explicit paths
    with pytest.raises(ValueError, match="geometry_path and dat_path must be specified"):
        predictor_e.load_geometry_and_simulation()

    # Load successfully with explicit paths
    coords_e, dat_file_e = predictor_e.load_geometry_and_simulation(
        geometry_path=json_path, dat_path=dat_path
    )
    assert np.allclose(coords_e[0], coords[0])
    assert dat_file_e == dat_path


def test_predicted_values(tmp_path: Any) -> None:
    """Tests the predicted_values (and predictedValues alias) method."""
    import json

    # Prepare dummy study folders
    study_dir = str(tmp_path / "test_study_predicted")
    os.makedirs(os.path.join(study_dir, "geometry"), exist_ok=True)
    os.makedirs(os.path.join(study_dir, "simulation"), exist_ok=True)

    geom_data = [
        {
            "id": 100,
            "input": {
                "payload_coords": [[0.4, 0.6], [0.6, 0.6], [0.6, 0.4], [0.4, 0.4]],
                "constraint_coords": [[0.2, 0.8], [0.8, 0.8], [0.8, 0.2], [0.2, 0.2]],
                "boundary_coords": [[0.0, 1.5], [3.0, 1.5], [3.0, 0.0], [0.0, 0.0]],
            }
        }
    ]

    json_path = os.path.join(study_dir, "geometry", "geometries.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(geom_data, f)

    dat_path = os.path.join(study_dir, "simulation", "ChannelWithObstacle.dat")
    with open(dat_path, "w", encoding="utf-8") as f:
        f.write("GridSize: 100 50\n")

    predictor_l = ControlParametersPredictor(weights_path=study_dir, mode="learning")
    predictor_l.save_weights()

    # Learning mode: can load coordinates from json automatically by ID
    radii = predictor_l.predicted_values(geometry_id=100)
    assert radii.shape == (6,)
    
    # Verify geometries.json was NOT modified in learning mode under decoupled Option 1
    with open(json_path, "r", encoding="utf-8") as f:
        updated_data = json.load(f)
    assert "epochs" not in updated_data[0]

    # Test camelCase alias and kwargs spelling variants
    radii2 = predictor_l.predictedValues(goemtryID=100)
    assert np.allclose(radii2, radii)
    
    with open(json_path, "r", encoding="utf-8") as f:
        updated_data2 = json.load(f)
    assert "epochs" not in updated_data2[0]

    # Test passing custom parameters doesn't write to file either
    radii3 = predictor_l.predictedValues(goemtryID=100, epoch=42)
    assert np.allclose(radii3, radii)
    with open(json_path, "r", encoding="utf-8") as f:
        updated_data3 = json.load(f)
    assert "epochs" not in updated_data3[0]

    # Execution mode: requires explicit coords passed
    predictor_e = ControlParametersPredictor(weights_path=study_dir, mode="execution")
    with pytest.raises(ValueError, match="must be provided in execution mode"):
        predictor_e.predicted_values(geometry_id=100)

    # Run successfully with explicit coords in execution mode
    payload = np.array([[0.4, 0.6], [0.6, 0.6], [0.6, 0.4], [0.4, 0.4]])
    constraint = np.array([[0.2, 0.8], [0.8, 0.8], [0.8, 0.2], [0.2, 0.2]])
    boundary = np.array([[0.0, 1.5], [3.0, 1.5], [3.0, 0.0], [0.0, 0.0]])
    
    radii_e = predictor_e.predicted_values(
        geometry_id=100,
        payload_coords=payload,
        constraint_coords=constraint,
        boundary_coords=boundary,
    )
    assert radii_e.shape == (6,)

    # Verify that geometries.json was NOT modified in execution mode
    with open(json_path, "r", encoding="utf-8") as f:
        updated_data3 = json.load(f)
    assert "epochs" not in updated_data3[0]


def test_correction_factor_predictor_layers(tmp_path: Any) -> None:
    """Verifies that CorrectionFactorToRadiusRangePredictor uses Sigmoid activation."""
    study_dir = str(tmp_path / "test_study_correction_layers")
    os.makedirs(study_dir, exist_ok=True)
    predictor = CorrectionFactorToRadiusRangePredictor(weights_path=study_dir, mode="learning")
    
    # Check that the last activation is Sigmoid
    last_layer = predictor.mlp_layers[-1]
    assert isinstance(last_layer, torch.nn.Sigmoid)


def test_correction_factor_predictor_range_mapping(tmp_path: Any) -> None:
    """Tests that predicted values are correctly mapped and bounded in [r_min, r_max]."""
    study_dir = str(tmp_path / "test_study_correction_mapping")
    os.makedirs(os.path.join(study_dir, "geometry"), exist_ok=True)
    os.makedirs(os.path.join(study_dir, "simulation"), exist_ok=True)

    geom_data = [
        {
            "id": 1,
            "input": {
                "payload_coords": [[4.8, 0.9], [5.2, 0.9], [5.2, 1.1], [4.8, 1.1]],
                "constraint_coords": [[3.5, 0.4], [6.5, 0.4], [6.5, 1.6], [3.5, 1.6]],
                "boundary_coords": [[0.0, 0.0], [10.0, 0.0], [10.0, 2.0], [0.0, 2.0]],
            }
        }
    ]

    with open(os.path.join(study_dir, "geometry", "geometries.json"), "w", encoding="utf-8") as f:
        import json
        json.dump(geom_data, f)

    # Mock template .dat file to verify bounds parsing
    dat_path = os.path.join(study_dir, "simulation", "ChannelWithObstacle.dat")
    with open(dat_path, "w", encoding="utf-8") as f:
        f.write("xlength 10.0\nylength 2.0\nimax 100\njmax 20\n")

    predictor = CorrectionFactorToRadiusRangePredictor(weights_path=study_dir, mode="learning")
    predictor.save_weights()

    # Call predicted_values and verify bounds
    payload = np.array(geom_data[0]["input"]["payload_coords"])
    constraint = np.array(geom_data[0]["input"]["constraint_coords"])
    
    radii = predictor.predicted_values(
        geometry_id=1,
        payload_coords=payload,
        constraint_coords=constraint,
    )
    
    assert radii.shape == (6,)
    
    r_min, r_max = predictor._calculate_radial_constraints_in_predictor(payload, constraint)
    for idx, val in enumerate(radii):
        assert r_min[idx] <= val <= r_max[idx]


