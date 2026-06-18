import os
from typing import List, Union
import numpy as np
import pandas as pd


def get_pressure_by_cell_index(
    input_filename: str = "testing.csv",
    target_ids: Union[List[int], np.ndarray] = None,
) -> pd.DataFrame:
    """Busca en el CSV de ParaView los IDs de celda basándose en el índice

    de la fila (orden secuencial nativo de las celdas) y devuelve sus presiones.
    """
    if target_ids is None:
        target_ids = []

    script_dir: str = os.path.dirname(os.path.abspath(__file__))
    input_path: str = os.path.join(script_dir, input_filename)

    if not os.path.exists(input_path):
        raise FileNotFoundError(
            f"El archivo '{input_filename}' no existe en: {script_dir}"
        )

    # 1. Leer el archivo CSV
    df: pd.DataFrame = pd.read_csv(input_path)

    # Asignamos el índice de la fila como el ID de la celda (0 a total_cells - 1)
    df["calculated_cell_id"] = df.index

    # Convertir la entrada a una lista limpia de Python
    ids_to_search: List[int] = (
        list(target_ids) if isinstance(target_ids, np.ndarray) else target_ids
    )

    # 2. Filtrar el DataFrame utilizando el ID calculado por la posición de la fila
    df_filtered: pd.DataFrame = df[
        df["calculated_cell_id"].isin(ids_to_search)
    ].copy()

    # Ordenar el resultado en el mismo orden que solicitaste los IDs
    df_filtered["calculated_cell_id"] = pd.Categorical(
        df_filtered["calculated_cell_id"],
        categories=ids_to_search,
        ordered=True,
    )
    df_result: pd.DataFrame = df_filtered.sort_values(
        "calculated_cell_id"
    ).reset_index(drop=True)

    # 3. Mostrar los resultados por terminal de forma limpia
    print("\n--- Valores de Presión Extraídos (Por Índice de Celda) ---")
    for _, row in df_result.iterrows():
        cell_id: int = int(row["calculated_cell_id"])
        pressure_val: float = float(row["pressure"])
        print(f"Celda ID: {cell_id:<5} -> Presión: {pressure_val:.5f}")
    print("----------------------------------------------------------\n")

    # Devolvemos un DataFrame estructurado con los datos limpios
    df_return: pd.DataFrame = df_result[["calculated_cell_id", "pressure"]].copy()
    df_return.rename(columns={"calculated_cell_id": "cell_id"}, inplace=True)
    return df_return


if __name__ == "__main__":
    # Define aquí las celdas que quieras inspeccionar (del 0 al 1999)
    # Por ejemplo, las primeras celdas que me mostraste en tu ejemplo de texto:
    mis_ids: List[int] = [
    809, 909, 1010, 1111, 1212, 1313, 1414, 
    1419, 1319, 1219, 1119, 1019, 919, 916, 1016,1014,913,812
  ]

    get_pressure_by_cell_index(input_filename="testing.csv", target_ids=mis_ids)