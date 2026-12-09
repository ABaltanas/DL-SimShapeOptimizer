"""Canonical repository, external solver, study, and data directory paths."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_DIR = PROJECT_ROOT / "external"
FLUIDCHEN_SOURCE_DIR = EXTERNAL_DIR / "fluidchen_cpp"
FLUIDCHEN_BUILD_DIR = FLUIDCHEN_SOURCE_DIR / "build"
SU2_BIN_DIR = EXTERNAL_DIR / "su2_bin"
STUDIES_DIR = PROJECT_ROOT / "studies"
DATA_DIR = PROJECT_ROOT / "data"
CASES_DIR = DATA_DIR / "cases"
DEFAULT_TRAINING_CASES_PATH = CASES_DIR / "training_default.json"
DEFAULT_INFERENCE_CASES_PATH = CASES_DIR / "inference_benchmark.json"
DEFAULT_DAT_TEMPLATE = (
    DATA_DIR
    / "Fluidchen"
    / "Example"
    / "ChannelWithObstacle_C1"
    / "input"
    / "ChannelWithObstacle.dat"
)
DEFAULT_WORKSPACE_DIR = PROJECT_ROOT / "tmp" / "run_workspaces"
DEFAULT_CUSTOM_GEOMETRIES_PATH = PROJECT_ROOT / "tmp" / "custom_geometries.json"
