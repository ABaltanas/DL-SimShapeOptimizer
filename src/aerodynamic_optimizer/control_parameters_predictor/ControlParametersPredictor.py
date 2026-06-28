"""Module containing the Graph Neural Network control parameters predictor class."""

import os
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch_geometric.nn as pyg_nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters

# Default architecture layout fallback
DEFAULT_CONFIG: Dict[str, Any] = {
    "architecture": {
        "gnn": {
            "conv_type": "GCNConv",
            "input_features": 3,
            "hidden_channels": [16, 32],
            "dropout": 0.0,
            "pooling": "global_mean_pool",
        },
        "mlp": {
            "hidden_channels": [16],
            "activation": "ReLU",
            "output_features": 6,
        },
    }
}


class ControlParametersPredictor(torch.nn.Module):
    """GNN+MLP architecture to predict fairing control parameters from graph shapes.

    Supports both 'execution' (inference only, frozen weights) and 'learning'
    (trainable, dynamic weights interfacing with CMA-ES optimizer) modes.
    """

    def __init__(
        self,
        weights_path: Optional[str] = None,
        mode: str = "execution",
        config_path: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        """Initializes the predictor model layers and loads configuration.

        Parameters
        ----------
        weights_path : Optional[str]
            Path to model serialization checkpoint (.pt or .pth).
        mode : str
            Initialization mode. Must be "execution" or "learning".
        config_path : Optional[str]
            Path to YAML configuration file detailing network structure.
        kwargs : Any
            Hyperparameter overrides (e.g. conv_type, hidden_channels).
        """
        super().__init__()
        self.mode = mode.lower()
        if self.mode not in ("learning", "execution"):
            raise ValueError(
                f"Invalid mode: {mode}. Must be 'learning' or 'execution'."
            )

        self._setup_study_directory(weights_path)

        self.device = torch.device("cpu")
        if torch.cuda.is_available():
            try:
                x_test = torch.zeros(1, device="cuda")
                _ = x_test + 1
                self.device = torch.device("cuda")
            except Exception:
                pass

        # Load YAML config or fallback to defaults
        self.config = DEFAULT_CONFIG.copy()
        resolved_config_path = config_path
        if resolved_config_path is None:
            study_config = os.path.join(self.study_dir, "config.yaml")
            if os.path.exists(study_config):
                resolved_config_path = study_config

        if resolved_config_path is not None:
            import yaml

            with open(resolved_config_path, "r", encoding="utf-8") as f:
                loaded_config = yaml.safe_load(f)
                if loaded_config:
                    self.config = loaded_config

        # Apply keyword overrides
        for k, v in kwargs.items():
            if k == "conv_type":
                self.config["architecture"]["gnn"]["conv_type"] = v
            elif k == "gnn_hidden":
                self.config["architecture"]["gnn"]["hidden_channels"] = v
            elif k == "mlp_hidden":
                self.config["architecture"]["mlp"]["hidden_channels"] = v
            elif k == "dropout":
                self.config["architecture"]["gnn"]["dropout"] = v
            elif k == "pooling":
                self.config["architecture"]["gnn"]["pooling"] = v
            elif k == "activation":
                self.config["architecture"]["mlp"]["activation"] = v

        # In learning mode, save the final config to self.study_dir/config.yaml
        if self.mode == "learning":
            import yaml
            study_config_path = os.path.join(self.study_dir, "config.yaml")
            os.makedirs(self.study_dir, exist_ok=True)
            with open(study_config_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(self.config, f)

        self._build_network()
        self.to(self.device)

        if self.mode == "execution":
            if not weights_path:
                raise ValueError("weights_path must be specified in execution mode.")
            self.load_weights(weights_path)
            self.eval()
            for param in self.parameters():
                param.requires_grad = False
        else:
            if weights_path:
                resolved_weights_path = weights_path
                if os.path.isdir(weights_path) or not weights_path.endswith((".pt", ".pth")):
                    resolved_weights_path = os.path.join(weights_path, "weights", "best_weights.pt")
                if os.path.exists(resolved_weights_path):
                    self.load_weights(resolved_weights_path)
            self.train()

    def _setup_study_directory(self, path: Optional[str]) -> None:
        """Sets up the study directory and its subdirectories."""
        base_default = "data/DeepLearning"
        
        if not path:
            if self.mode == "learning":
                raise ValueError("weights_path must be specified in learning mode.")
            else:
                self.study_dir = self._get_latest_study_dir(base_default)
        else:
            # Check if the path specifies a directory or a file
            if os.path.isdir(path) or "weight_study" in os.path.basename(path) or not path.endswith((".pt", ".pth")):
                self.study_dir = path
            else:
                self.study_dir = os.path.dirname(os.path.dirname(path))
        
        # In learning mode, strictly require the study directory to exist
        if self.mode == "learning" and not os.path.exists(self.study_dir):
            raise FileNotFoundError(f"Study directory does not exist: {self.study_dir}")

        # Create subdirectories paths
        self.weights_dir = os.path.join(self.study_dir, "weights")
        self.geometry_dir = os.path.join(self.study_dir, "geometry")
        self.simulation_dir = os.path.join(self.study_dir, "simulation")
        self.plots_geometry_dir = os.path.join(self.study_dir, "plots", "geometry")
        self.plots_results_dir = os.path.join(self.study_dir, "plots", "results")

        if self.mode == "learning":
            os.makedirs(self.weights_dir, exist_ok=True)
            os.makedirs(self.geometry_dir, exist_ok=True)
            os.makedirs(self.simulation_dir, exist_ok=True)
            os.makedirs(self.plots_geometry_dir, exist_ok=True)
            os.makedirs(self.plots_results_dir, exist_ok=True)

        self.weights_path = os.path.join(self.weights_dir, "best_weights.pt")

    def _get_next_study_dir(self, target_dir: str) -> str:
        """Finds the next available study directory if target_dir or matches already exist."""
        import re
        parent_dir = os.path.dirname(target_dir) or "data/DeepLearning"
        base_name = os.path.basename(target_dir)
        
        match = re.match(r"^(.*?)(_?)(\d+)$", base_name)
        if match:
            prefix = match.group(1)
            separator = match.group(2)
            num = int(match.group(3))
        else:
            prefix = base_name
            separator = "_"
            num = 1
            
        while True:
            candidate_name = f"{prefix}{separator}{num}"
            candidate_path = os.path.join(parent_dir, candidate_name)
            if not os.path.exists(candidate_path):
                return candidate_path
            num += 1

    def _get_latest_study_dir(self, base_dir: str) -> str:
        """Finds the latest existing study directory for inference fallback."""
        import re
        if not os.path.exists(base_dir):
            return os.path.join(base_dir, "weight_study_1")
        studies = []
        for item in os.listdir(base_dir):
            path = os.path.join(base_dir, item)
            if os.path.isdir(path):
                match = re.match(r"^weight_study_(\d+)$", item)
                if match:
                    studies.append(int(match.group(1)))
        if not studies:
            return os.path.join(base_dir, "weight_study_1")
        return os.path.join(base_dir, f"weight_study_{max(studies)}")

    def _build_network(self) -> None:
        """Constructs GNN and MLP layers based on the loaded configuration."""
        gnn_config = self.config["architecture"]["gnn"]
        conv_class_name = gnn_config.get("conv_type", "GCNConv")
        conv_class = getattr(pyg_nn, conv_class_name, None)
        if conv_class is None:
            raise ValueError(
                f"Unsupported graph convolution type: {conv_class_name}"
            )

        # Build GNN message-passing layers
        self.gnn_layers = torch.nn.ModuleList()
        in_ch = gnn_config.get("input_features", 3)
        hidden_channels = gnn_config.get("hidden_channels", [16, 32])
        for out_ch in hidden_channels:
            self.gnn_layers.append(conv_class(in_ch, out_ch))
            in_ch = out_ch

        # Setup pooling function
        pooling_name = gnn_config.get("pooling", "global_mean_pool")
        self.pooling_fn = getattr(pyg_nn, pooling_name, None)
        if self.pooling_fn is None:
            raise ValueError(f"Unsupported pooling function: {pooling_name}")

        # Build MLP decoding layers
        mlp_config = self.config["architecture"]["mlp"]
        mlp_hidden = mlp_config.get("hidden_channels", [16])
        mlp_activation_name = mlp_config.get("activation", "ReLU")
        mlp_activation = getattr(torch.nn, mlp_activation_name, None)
        if mlp_activation is None:
            raise ValueError(
                f"Unsupported MLP activation: {mlp_activation_name}"
            )

        mlp_layers = []
        in_ch = hidden_channels[-1]
        for out_ch in mlp_hidden:
            mlp_layers.append(torch.nn.Linear(in_ch, out_ch))
            mlp_layers.append(mlp_activation())
            in_ch = out_ch

        output_features = mlp_config.get("output_features", 6)
        mlp_layers.append(torch.nn.Linear(in_ch, output_features))
        mlp_layers.append(torch.nn.ReLU())  # Guarantee non-negative radii r >= 0

        self.mlp_layers = torch.nn.Sequential(*mlp_layers)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Executes forward propagation through the GNN+MLP.

        Parameters
        ----------
        x : torch.Tensor
            Node feature matrix of shape (num_nodes, 3).
        edge_index : torch.Tensor
            Adjacency matrix of shape (2, num_edges).
        batch : Optional[torch.Tensor]
            Graph-to-node mapping vector.

        Returns
        -------
        torch.Tensor
            Predicted parameters of shape (num_graphs, 6) or (6,).
        """
        x = x.to(self.device)
        edge_index = edge_index.to(self.device)
        if batch is not None:
            batch = batch.to(self.device)
        out = x
        gnn_config = self.config["architecture"]["gnn"]
        dropout_rate = gnn_config.get("dropout", 0.0)

        # 1. GNN layers
        for layer in self.gnn_layers:
            out = layer(out, edge_index)
            if dropout_rate > 0.0:
                out = torch.nn.functional.dropout(
                    out, p=dropout_rate, training=self.training
                )

        # 2. Pooling layer
        if batch is None:
            batch = torch.zeros(out.size(0), dtype=torch.long, device=out.device)
            is_single_graph = True
        else:
            is_single_graph = False

        out = self.pooling_fn(out, batch)

        # 3. MLP decoding
        out = self.mlp_layers(out)

        if is_single_graph:
            out = out.squeeze(0)

        return out

    def get_weights_vector(self) -> np.ndarray:
        """Flattens all parameters into a 1D NumPy array for CMA-ES.

        Returns
        -------
        np.ndarray
            1D array containing all model parameter tensors.
        """
        with torch.no_grad():
            vec = parameters_to_vector(self.parameters())
            return vec.cpu().numpy()

    def set_weights_vector(self, weights: np.ndarray) -> None:
        """Injects a flat 1D array of weights back into parameter tensors.

        Parameters
        ----------
        weights : np.ndarray
            Flat weights array matching parameter count.
        """
        if self.mode != "learning":
            raise PermissionError("Weight modification is only allowed in 'learning' mode.")
        with torch.no_grad():
            tensor_weights = torch.tensor(
                weights, dtype=torch.float32, device=self.device
            )
            vector_to_parameters(tensor_weights, self.parameters())

    def save_weights(self, path: Optional[str] = None) -> None:
        """Saves current state dict checkpoints to disk.

        Parameters
        ----------
        path : Optional[str]
            Path to serialize weights or base study directory. Defaults to self.weights_path.
        """
        if self.mode != "learning":
            raise PermissionError("Saving weights is only allowed in 'learning' mode.")
        save_path = path or self.weights_path
        if save_path is None:
            save_path = "data/DeepLearning/weight_study_1/weights/best_weights.pt"
        
        # If the path is a directory (or looks like a directory), save inside weights/best_weights.pt
        if os.path.isdir(save_path) or not save_path.endswith((".pt", ".pth")):
            save_path = os.path.join(save_path, "weights", "best_weights.pt")

        parent_dir = os.path.dirname(save_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

        torch.save(self.state_dict(), save_path)

    def load_weights(self, path: str) -> None:
        """Loads state dictionary parameters from checkpoint path.

        Parameters
        ----------
        path : str
            Path to state dict checkpoint file or base study directory.
        """
        resolved_path = path
        if os.path.isdir(path) or not path.endswith((".pt", ".pth")):
            resolved_path = os.path.join(path, "weights", "best_weights.pt")
        state_dict = torch.load(resolved_path, map_location=self.device, weights_only=True)
        self.load_state_dict(state_dict)

    def load_geometry_and_simulation(
        self,
        geometry_id: Optional[int] = None,
        geometry_path: Optional[str] = None,
        dat_path: Optional[str] = None,
    ) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], str]:
        """Loads geometry coordinates and the Fluidchen .dat simulation file path.

        Under 'learning' mode, this loads directly from the study's geometries.json
        (using the geometry_id) and looks for the .dat file in the study's simulation/ directory.
        Under 'execution' (non-learning) mode, it requires geometry_path and dat_path to be specified.

        Parameters
        ----------
        geometry_id : Optional[int]
            The geometry ID to load. Required in 'learning' mode.
        geometry_path : Optional[str]
            Path to the geometry JSON file. Required in non-learning/execution mode.
        dat_path : Optional[str]
            Path to the Fluidchen .dat configuration file. Required in non-learning/execution mode.

        Returns
        -------
        coords : Tuple[np.ndarray, np.ndarray, np.ndarray]
            A tuple containing (payload_coords, constraint_coords, boundary_coords).
        dat_file_path : str
            The path to the Fluidchen solver .dat configuration file.
        """
        import json

        if self.mode == "learning":
            if geometry_id is None:
                raise ValueError("geometry_id must be specified in 'learning' mode to load from geometries.json.")

            geometries_json_path = os.path.join(self.geometry_dir, "geometries.json")
            if not os.path.exists(geometries_json_path):
                raise FileNotFoundError(f"Geometries JSON file not found at: {geometries_json_path}")

            with open(geometries_json_path, "r", encoding="utf-8") as f:
                geometries_data = json.load(f)

            # Find matching geometry ID
            selected_geometry = None
            for entry in geometries_data:
                if entry.get("id") == geometry_id:
                    selected_geometry = entry
                    break

            if selected_geometry is None:
                raise ValueError(f"Geometry with ID {geometry_id} not found in {geometries_json_path}")

            # Parse inputs
            geom_input = selected_geometry.get("input", selected_geometry)
            try:
                payload_coords = np.array(geom_input["payload_coords"])
                constraint_coords = np.array(geom_input["constraint_coords"])
                boundary_coords = np.array(geom_input["boundary_coords"])
            except KeyError as e:
                raise KeyError(f"Failed to find coordinate key {e} in geometry ID {geometry_id}")

            # Find .dat file in simulation/ directory
            if not os.path.exists(self.simulation_dir):
                raise FileNotFoundError(f"Simulation directory not found: {self.simulation_dir}")

            dat_files = [f for f in os.listdir(self.simulation_dir) if f.endswith(".dat")]
            if not dat_files:
                raise FileNotFoundError(f"No .dat solver configuration file found in {self.simulation_dir}")

            dat_file_path = os.path.join(self.simulation_dir, dat_files[0])
            return (payload_coords, constraint_coords, boundary_coords), dat_file_path

        else:
            # Execution mode / non-learning mode
            if geometry_path is None or dat_path is None:
                raise ValueError("geometry_path and dat_path must be specified in non-learning mode.")

            if not os.path.exists(geometry_path):
                raise FileNotFoundError(f"Geometry file not found at: {geometry_path}")

            if not os.path.exists(dat_path):
                raise FileNotFoundError(f"Simulation .dat file not found at: {dat_path}")

            with open(geometry_path, "r", encoding="utf-8") as f:
                geom_data = json.load(f)

            # Handle case if it's a list (like geometries.json) or a single geometry
            if isinstance(geom_data, list):
                if not geom_data:
                    raise ValueError(f"Geometry file {geometry_path} is an empty list.")
                # If geometry_id is specified, find it; otherwise default to first element
                selected_geom = None
                if geometry_id is not None:
                    for entry in geom_data:
                        if entry.get("id") == geometry_id:
                            selected_geom = entry
                            break
                    if selected_geom is None:
                        raise ValueError(f"Geometry ID {geometry_id} not found in list in {geometry_path}")
                else:
                    selected_geom = geom_data[0]
            else:
                selected_geom = geom_data

            # Extract inputs
            geom_input = selected_geom.get("input", selected_geom)
            try:
                payload_coords = np.array(geom_input["payload_coords"])
                constraint_coords = np.array(geom_input["constraint_coords"])
                boundary_coords = np.array(geom_input["boundary_coords"])
            except KeyError as e:
                raise KeyError(f"Failed to find coordinate key {e} in geometry file {geometry_path}")

            return (payload_coords, constraint_coords, boundary_coords), dat_path

    @staticmethod
    def prepare_graph_input(
        payload_coords: np.ndarray,
        constraint_coords: np.ndarray,
        boundary_coords: np.ndarray,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Translates raw spatial geometries into dimensionless tensors.

        Parameters
        ----------
        payload_coords : np.ndarray
            Continuous spatial vertices of payload, shape (4, 2).
        constraint_coords : np.ndarray
            Continuous spatial vertices of constraint bounding box, shape (4, 2).
        boundary_coords : np.ndarray
            Continuous spatial vertices of boundary tunnel, shape (4, 2).

        Returns
        -------
        x : torch.Tensor
            Node features matrix of shape (12, 3).
        edge_index : torch.Tensor
            Adjacency matrix of shape (2, E).
        """
        # Determine tunnel height for adimensional scaling
        y_max = np.max(boundary_coords[:, 1])
        y_min = np.min(boundary_coords[:, 1])
        height = y_max - y_min
        if height <= 0.0:
            raise ValueError(
                "Wind tunnel boundary height span must be greater than 0."
            )

        # Scale spatial geometries
        scaled_payload = payload_coords / height
        scaled_constraint = constraint_coords / height
        scaled_boundary = boundary_coords / height

        # Node features sequence: payload(0-3), constraint(4-7), boundary(8-11)
        features = []
        for pt in scaled_payload:
            features.append([pt[0], pt[1], 0.0])
        for pt in scaled_constraint:
            features.append([pt[0], pt[1], 1.0])
        for pt in scaled_boundary:
            features.append([pt[0], pt[1], 2.0])

        x = torch.tensor(features, dtype=torch.float32)

        # Static graph structure
        undirected_edges = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),  # Payload loop
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),  # Constraint loop
            (8, 9),
            (9, 10),
            (10, 11),
            (11, 8),  # Boundary loop
            (8, 4),
            (4, 0),  # TL corner
            (9, 5),
            (5, 1),  # TR corner
            (10, 6),
            (6, 2),  # BR corner
            (11, 7),
            (7, 3),  # BL corner
        ]

        edges_list = []
        for u, v in undirected_edges:
            edges_list.append([u, v])
            edges_list.append([v, u])

        edge_index = torch.tensor(edges_list, dtype=torch.long).t().contiguous()
        return x, edge_index

    def predicted_values(
        self,
        geometry_id: Optional[int] = None,
        payload_coords: Optional[np.ndarray] = None,
        constraint_coords: Optional[np.ndarray] = None,
        boundary_coords: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Executes forward propagation for the geometry, saves/appends output to geometry/geometries.json, and returns predicted radii.

        Parameters
        ----------
        geometry_id : Optional[int]
            The geometry ID. Can also be passed as 'geometryID' or 'goemtryID'.
        payload_coords : Optional[np.ndarray]
            Payload spatial coordinates [4, 2]. Required if not in learning mode.
        constraint_coords : Optional[np.ndarray]
            Constraint coordinates [4, 2]. Required if not in learning mode.
        boundary_coords : Optional[np.ndarray]
            Boundary coordinates [4, 2]. Required if not in learning mode.

        Returns
        -------
        np.ndarray
            The predicted radial parameters [6] as a numpy array.
        """
        import json

        # Resolve geometry_id with spelling variations
        gid = geometry_id
        if gid is None:
            gid = kwargs.get("geometryID", kwargs.get("goemtryID", kwargs.get("geometry_id")))
        if gid is None:
            raise ValueError("geometry_id (or geometryID / goemtryID) must be specified.")

        # Load coordinates if not provided (only possible in learning mode)
        if payload_coords is None or constraint_coords is None or boundary_coords is None:
            if self.mode == "learning":
                (payload_coords, constraint_coords, boundary_coords), _ = self.load_geometry_and_simulation(geometry_id=gid)
            else:
                raise ValueError("Coordinates (payload_coords, constraint_coords, boundary_coords) must be provided in execution mode.")

        # Prepare GNN graph input
        x, edge_index = self.prepare_graph_input(payload_coords, constraint_coords, boundary_coords)
        x = x.to(self.device)
        edge_index = edge_index.to(self.device)

        # Run forward propagation
        with torch.no_grad():
            predicted_radii_tensor = self(x, edge_index)

        predicted_radii_np = predicted_radii_tensor.cpu().numpy()

        if self.mode != "learning":
            return predicted_radii_np

        # Update geometry/geometries.json
        os.makedirs(self.geometry_dir, exist_ok=True)
        geometries_json_path = os.path.join(self.geometry_dir, "geometries.json")

        geometries_data = []
        if os.path.exists(geometries_json_path):
            try:
                with open(geometries_json_path, "r", encoding="utf-8") as f:
                    geometries_data = json.load(f)
            except Exception:
                geometries_data = []

        # Find if this geometry ID already exists in the list
        existing_entry = None
        for entry in geometries_data:
            if entry.get("id") == gid:
                existing_entry = entry
                break

        if existing_entry is None:
            # Create a new entry with input values
            existing_entry = {
                "id": gid,
                "input": {
                    "payload_coords": payload_coords.tolist(),
                    "constraint_coords": constraint_coords.tolist(),
                    "boundary_coords": boundary_coords.tolist()
                },
                "epochs": []
            }
            geometries_data.append(existing_entry)

        if "epochs" not in existing_entry:
            existing_entry["epochs"] = []

        # Determine epoch number
        epoch_num = kwargs.get("epoch", kwargs.get("epoch_num", len(existing_entry["epochs"]) + 1))

        # Append epoch outputs (predicted radii)
        existing_entry["epochs"].append({
            "epoch": epoch_num,
            "predicted_radii": predicted_radii_np.tolist()
        })

        # Save back to geometries.json
        with open(geometries_json_path, "w", encoding="utf-8") as f:
            json.dump(geometries_data, f, indent=4)

        return predicted_radii_np

    def predictedValues(self, *args: Any, **kwargs: Any) -> np.ndarray:
        """Alias for predicted_values matching camelCase user preference."""
        return self.predicted_values(*args, **kwargs)
