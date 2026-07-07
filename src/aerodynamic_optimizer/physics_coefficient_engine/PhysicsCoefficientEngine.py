import os
import glob
import re
import numpy as np
from abc import ABC, abstractmethod

class BaseVtkParser(ABC):
    @abstractmethod
    def parse(self, file_path: str) -> dict:
        """
        Parses a VTK simulation snapshot.

        Args:
            file_path (str): Path to the VTK file.

        Returns:
            dict: Structured data dictionary containing:
                  - 'points': np.ndarray of shape (Ny, Nx, 3)
                  - 'pressure': np.ndarray of shape (Ny-1, Nx-1)
                  - 'geometry': np.ndarray of shape (Ny-1, Nx-1) (obstacle mask)
                  - 'dimensions': tuple (Nx, Ny, Nz)
                  - 'velocity': np.ndarray of shape (Ny-1, Nx-1, 3)
        """
        pass

class CustomASCIIParser(BaseVtkParser):
    def parse(self, file_path: str) -> dict:
        """
        Reads plain-text ASCII VTK structured grid files and parses 'pressure',
        'geometry', 'velocity', and 'POINTS' directly into NumPy arrays without external libraries.
        
        Coordinates are scaled dynamically so that the altitude span (y-direction) is always 1.0.
        """
        print(f"[DEBUG] CustomASCIIParser: Parsing VTK file: {file_path}")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"VTK file not found: {file_path}")

        def _token_generator(path):
            with open(path, 'r') as f:
                for line in f:
                    for token in line.split():
                        yield token

        tokens = _token_generator(file_path)
        
        nx = ny = nz = 0
        points = None
        cell_fields = {}
        point_fields = {}
        current_data_type = None
        
        try:
            while True:
                token = next(tokens)
                if token == "DIMENSIONS":
                    nx = int(next(tokens))
                    ny = int(next(tokens))
                    nz = int(next(tokens))
                    print(f"[DEBUG] CustomASCIIParser: Grid dimensions found: Nx={nx}, Ny={ny}, Nz={nz}")
                elif token == "POINTS":
                    num_points = int(next(tokens))
                    _ = next(tokens)  # data type (e.g. float)
                    pts_flat = np.empty(num_points * 3, dtype=np.float64)
                    for idx in range(num_points * 3):
                        pts_flat[idx] = float(next(tokens))
                    points = pts_flat.reshape((num_points, 3))
                    print(f"[DEBUG] CustomASCIIParser: Successfully parsed {num_points} POINTS coordinates.")
                elif token == "CELL_DATA":
                    num_cells = int(next(tokens))
                    current_data_type = "cell"
                    print(f"[DEBUG] CustomASCIIParser: Section CELL_DATA found with {num_cells} cells.")
                elif token == "POINT_DATA":
                    num_pts = int(next(tokens))
                    current_data_type = "point"
                    print(f"[DEBUG] CustomASCIIParser: Section POINT_DATA found with {num_pts} points.")
                elif token == "FIELD":
                    field_data_name = next(tokens)
                    num_fields = int(next(tokens))
                    print(f"[DEBUG] CustomASCIIParser: Parsing FIELD {field_data_name} with {num_fields} attributes...")
                    for _ in range(num_fields):
                        field_name = next(tokens)
                        num_components = int(next(tokens))
                        num_tuples = int(next(tokens))
                        _ = next(tokens)  # data type
                        
                        vals = np.empty(num_tuples * num_components, dtype=np.float64)
                        for idx in range(num_tuples * num_components):
                            vals[idx] = float(next(tokens))
                        
                        if num_components > 1:
                            arr = vals.reshape((num_tuples, num_components))
                        else:
                            arr = vals
                        
                        print(f"  - Parsed '{field_name}' ({current_data_type} field): components={num_components}, shape={arr.shape}")
                        
                        if current_data_type == "cell":
                            cell_fields[field_name] = arr
                        elif current_data_type == "point":
                            point_fields[field_name] = arr
        except StopIteration:
            pass
            
        if points is None:
            raise ValueError(f"VTK file '{file_path}' does not contain valid points data.")
        
        # Reshape coordinates and variables to match structured grid mapping
        points = points.reshape((ny, nx, 3))
        
        # Scale coordinates: divide coordinates by the y-span (altitude height) to force y-span = 1.0
        y_span = points[:, :, 1].max() - points[:, :, 1].min()
        if y_span > 0.0:
            print(f"[DEBUG] CustomASCIIParser: Scaling points grid by y-span = {y_span} (forcing altitude length = 1.0)")
            points = points / y_span
        else:
            print("[WARNING] CustomASCIIParser: Grid y-span is zero. Skipping scaling.")
        
        pressure = cell_fields.get("pressure", None)
        if pressure is not None:
            pressure = pressure.reshape((ny - 1, nx - 1))
            
        geometry = cell_fields.get("geometry", None)
        if geometry is not None:
            geometry = geometry.reshape((ny - 1, nx - 1))
            
        velocity = cell_fields.get("velocity", None)
        if velocity is not None:
            velocity = velocity.reshape((ny - 1, nx - 1, 3))
            
        print(f"[DEBUG] CustomASCIIParser: Completed parsing {file_path}. Points grid shape: {points.shape}, Pressure cell shape: {pressure.shape if pressure is not None else 'None'}")
            
        return {
            "points": points,
            "pressure": pressure,
            "geometry": geometry,
            "velocity": velocity,
            "dimensions": (nx, ny, nz),
            "cell_fields": cell_fields,
            "point_fields": point_fields
        }

class PyVistaParser(BaseVtkParser):
    def parse(self, file_path: str) -> dict:
        """
        Alternative parser that uses the pyvista library under the hood.
        """
        raise NotImplementedError("PyVistaParser is a future option and is not yet implemented.")

class BaseCoefficientEvaluator(ABC):
    @abstractmethod
    def evaluate(
        self,
        parsed_data: dict,
        fluid_density: float,
    ) -> float:
        """
        Evaluates a physical coefficient from the parsed grid data.

        Args:
            parsed_data (dict): Parsed snapshot data containing grid variables.
            fluid_density (float): Fluid density (rho).

        Returns:
            float: Evaluated dimensionless coefficient.
        """
        pass

class DragCoefficientEvaluator(BaseCoefficientEvaluator):
    def evaluate(
        self,
        parsed_data: dict,
        fluid_density: float,
    ) -> float:
        """
        Extracts horizontal drag force (Fx) and normalizes it to compute the
        drag coefficient (Cd) using the aerodynamic formula.
        
        Ref_area is dynamically calculated as: 
        (1.0 / cells_in_altitude) * solid_cells_in_altitude.
        
        Inflow velocity is extracted from the inlet cells (first column of cell velocity).
        """
        points = parsed_data['points']
        pressure = parsed_data['pressure']
        geometry = parsed_data['geometry']
        velocity = parsed_data.get('velocity', None)
        
        if pressure is None or geometry is None:
            raise ValueError("Parsed snapshot data is missing cell fields ('pressure' or 'geometry').")
            
        # 1. Extract inflow velocity from the first column of the cell velocity field (inlet)
        if velocity is not None:
            # velocity has shape (ny-1, nx-1, 3). Column 0 is the inlet.
            # We take the mean horizontal (index 0) velocity component at column 0.
            inflow_velocity = float(np.mean(velocity[:, 0, 0]))
        else:
            inflow_velocity = 1.0
            print("[WARNING] DragCoefficientEvaluator: 'velocity' field missing. Defaulting inflow_velocity to 1.0.")
            
        # 2. Extract reference area (frontal projected area) from the solid cells count in altitude
        # Altitude length is always 1.0, so cell height is 1.0 / (ny - 1)
        ny, nx, _ = points.shape
        num_solid_rows = int(np.sum(np.any(geometry == 1.0, axis=1)))
        ref_area = (1.0 / (ny - 1)) * num_solid_rows
        
        print(f"[DEBUG] DragCoefficientEvaluator: Extracted inflow_velocity = {inflow_velocity}, Calculated ref_area = {ref_area} (Solid rows: {num_solid_rows}/{ny-1})")
        
        fx = self._extract_boundary_drag(points, pressure, geometry)
        
        # Calculate Cd (avoiding division by zero)
        denominator = 0.5 * fluid_density * (inflow_velocity ** 2) * ref_area
        if denominator == 0.0:
            raise ZeroDivisionError("Normalizing denominator is zero. Verify density, velocity, and active obstacle cells.")
            
        cd = abs(fx / denominator)
        print(f"[DEBUG] DragCoefficientEvaluator: Fx = {fx}, Denominator = {denominator}, Cd = {cd}")
        return cd

    def _extract_boundary_drag(
        self, points: np.ndarray, pressure: np.ndarray, geometry: np.ndarray
    ) -> float:
        """
        Performs 2D surface integration of boundary pressures on vertical walls.
        Matches the corrected physical calculation logic.
        """
        ny, nx = pressure.shape
        fx = 0.0
        
        # Loop through fluid cells to find those adjacent to solid cells horizontally
        for j in range(ny):
            for i in range(nx):
                if geometry[j, i] == 0.0:  # fluid cell
                    # Solid is to the left -> fluid is on the right face of the solid.
                    # Fluid pressure pushes the solid to the left (negative x direction).
                    if i > 0 and geometry[j, i - 1] == 1.0:
                        dy = points[j + 1, i, 1] - points[j, i, 1]
                        fx -= pressure[j, i] * dy
                    # Solid is to the right -> fluid is on the left face of the solid.
                    # Fluid pressure pushes the solid to the right (positive x direction).
                    if i < nx - 1 and geometry[j, i + 1] == 1.0:
                        dy = points[j + 1, i, 1] - points[j, i, 1]
                        fx += pressure[j, i] * dy
                        
        return fx

class ConstantAreaDragCoefficientEvaluator(BaseCoefficientEvaluator):
    def __init__(self, ref_area: float = 1.0):
        """
        Calculates the drag coefficient (Cd) using a fixed/constant reference area
        to prevent the optimizer from 'cheating' by altering the fairing size.
        
        Args:
            ref_area (float): Constant reference area (defaults to 1.0).
        """
        self.ref_area = ref_area

    def evaluate(
        self,
        parsed_data: dict,
        fluid_density: float,
    ) -> float:
        """
        Extracts horizontal drag force (Fx) and normalizes it using the fixed reference area.
        """
        points = parsed_data['points']
        pressure = parsed_data['pressure']
        geometry = parsed_data['geometry']
        velocity = parsed_data.get('velocity', None)
        
        if pressure is None or geometry is None:
            raise ValueError("Parsed snapshot data is missing cell fields ('pressure' or 'geometry').")
            
        # 1. Extract inflow velocity from the first column of the cell velocity field (inlet)
        if velocity is not None:
            inflow_velocity = float(np.mean(velocity[:, 0, 0]))
        else:
            inflow_velocity = 1.0
            print("[WARNING] ConstantAreaDragCoefficientEvaluator: 'velocity' field missing. Defaulting inflow_velocity to 1.0.")
            
        fx = self._extract_boundary_drag(points, pressure, geometry)
        
        # Calculate Cd using the fixed reference area
        denominator = 0.5 * fluid_density * (inflow_velocity ** 2) * self.ref_area
        if denominator == 0.0:
            raise ZeroDivisionError("Normalizing denominator is zero. Verify density, velocity, and active obstacle cells.")
            
        cd = abs(fx / denominator)
        print(f"[DEBUG] ConstantAreaDragCoefficientEvaluator: Fx = {fx}, Denominator = {denominator} (Fixed ref_area = {self.ref_area}), Cd = {cd}")
        return cd

    def _extract_boundary_drag(
        self, points: np.ndarray, pressure: np.ndarray, geometry: np.ndarray
    ) -> float:
        """
        Performs 2D surface integration of boundary pressures on vertical walls.
        Matches the corrected physical calculation logic.
        """
        ny, nx = pressure.shape
        fx = 0.0
        
        # Loop through fluid cells to find those adjacent to solid cells horizontally
        for j in range(ny):
            for i in range(nx):
                if geometry[j, i] == 0.0:  # fluid cell
                    # Solid is to the left -> fluid is on the right face of the solid.
                    # Fluid pressure pushes the solid to the left (negative x direction).
                    if i > 0 and geometry[j, i - 1] == 1.0:
                        dy = points[j + 1, i, 1] - points[j, i, 1]
                        fx -= pressure[j, i] * dy
                    # Solid is to the right -> fluid is on the left face of the solid.
                    # Fluid pressure pushes the solid to the right (positive x direction).
                    if i < nx - 1 and geometry[j, i + 1] == 1.0:
                        dy = points[j + 1, i, 1] - points[j, i, 1]
                        fx += pressure[j, i] * dy
                        
        return fx

class LiftCoefficientEvaluator(BaseCoefficientEvaluator):
    def evaluate(
        self,
        parsed_data: dict,
        fluid_density: float,
    ) -> float:
        """
        Integrates vertical pressure forces to compute the Lift Coefficient (Cl).
        """
        raise NotImplementedError("LiftCoefficientEvaluator is a future option and is not yet implemented.")

class PhysicsCoefficientEngine:
    def __init__(
        self,
        parser: BaseVtkParser,
        evaluator: BaseCoefficientEvaluator,
        fluid_density: float = 1.0,
        time_slice_start: float = 0.85,
        time_slice_end: float = 1.00,
        penalty_score: float = 100.0,
    ):
        """
        Orchestrator for transient snapshot evaluations.
        
        Args:
            parser (BaseVtkParser): Injected parser strategy instance.
            evaluator (BaseCoefficientEvaluator): Injected coefficient evaluator instance.
            fluid_density (float): Fluid density (rho, default 1.0).
            time_slice_start (float): Slicing start ratio.
            time_slice_end (float): Slicing end ratio.
            penalty_score (float): Default score returned if simulation diverges.
        """
        self.fluid_density = fluid_density
        self.parser = parser
        self.evaluator = evaluator
        self.time_slice_start = time_slice_start
        self.time_slice_end = time_slice_end
        self.penalty_score = penalty_score

    def calculate_coefficient(self, simulation_dir: str, debug_last_only: bool = False) -> float:
        """
        Loads files, applies time-slice window, parses via the injected parser strategy,
        verifies convergence, evaluates via the injected evaluator strategy, and averages.
        """
        if not os.path.exists(simulation_dir):
            raise FileNotFoundError(f"Simulation output directory not found: {simulation_dir}")

        # Scan and retrieve all VTK files in directory
        pattern = os.path.join(simulation_dir, "*.vtk")
        vtk_files = glob.glob(pattern)
        
        if not vtk_files:
            raise FileNotFoundError(f"No VTK files found matching pattern '{pattern}' in directory: {simulation_dir}")

        # Sort files chronologically based on extracted float timestamps in filenames
        def _extract_time(filename):
            match = re.search(r"_(\d+\.?\d*)\.vtk$", filename)
            if match:
                return float(match.group(1))
            return 0.0

        vtk_files.sort(key=_extract_time)

        # Slice files depending on time_slice bounds or debug_last_only flag
        if debug_last_only:
            sliced_files = [vtk_files[-1]]
            print(f"[DEBUG] debug_last_only is active. Processing only the last VTK snapshot: {sliced_files[0]}")
        else:
            num_files = len(vtk_files)
            start_idx = int(self.time_slice_start * num_files)
            end_idx = int(self.time_slice_end * num_files)
            
            # Bound indices to valid ranges
            start_idx = max(0, min(start_idx, num_files - 1))
            end_idx = max(1, min(end_idx, num_files))
            
            sliced_files = vtk_files[start_idx:end_idx]
            
        if not sliced_files:
            raise ValueError("No VTK files selected for processing.")

        coefficients = []
        for file_path in sliced_files:
            parsed_data = self.parser.parse(file_path)
            
            # Export grid files in debug_last_only mode
            if debug_last_only:
                output_dir = "tests/physics_coefficient_engine"
                os.makedirs(output_dir, exist_ok=True)
                
                pressure_path = os.path.join(output_dir, "pressure.txt")
                geometry_path = os.path.join(output_dir, "geometry.txt")
                
                print(f"[DEBUG] Exporting grid data to {output_dir}...")
                if parsed_data.get("pressure") is not None:
                    np.savetxt(pressure_path, parsed_data["pressure"], fmt='%.6e')
                    print(f"  - Exported pressure grid to: {pressure_path}")
                if parsed_data.get("geometry") is not None:
                    np.savetxt(geometry_path, parsed_data["geometry"], fmt='%d')
                    print(f"  - Exported geometry grid to: {geometry_path}")
            
            # Diverged simulation trapping
            if self._is_diverged(parsed_data):
                # Halt execution loop immediately and return penalty score
                return self.penalty_score
                
            coeff = self.evaluator.evaluate(
                parsed_data,
                self.fluid_density
            )
            coefficients.append(coeff)

        if not coefficients:
            return self.penalty_score

        return float(np.mean(coefficients))

    def _is_diverged(self, parsed_data: dict) -> bool:
        """
        Inspects parsed data structures (e.g., pressure) for NaN or Inf values.
        """
        pressure = parsed_data.get('pressure', None)
        if pressure is None:
            return True
        return np.isnan(pressure).any() or np.isinf(pressure).any()
