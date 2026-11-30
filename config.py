"""Application configuration and logging setup for the Smart Waste Classification System."""

from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parent
MODELS_DIR: Path = BASE_DIR / "models"
PRIMARY_MODEL_FILENAME: str = "waste_classifier.pkl"
BACKUP_MODEL_FILENAME: str = "testmodel.pkl"
MODEL_METADATA_FILENAME: str = "model_metadata.json"
MODEL_FILENAME: str = os.environ.get("WASTE_MODEL_FILENAME", PRIMARY_MODEL_FILENAME)
MODEL_PATH: Path = Path(os.environ.get("WASTE_MODEL_PATH", str(MODELS_DIR / MODEL_FILENAME)))
BACKUP_MODEL_PATH: Path = MODELS_DIR / BACKUP_MODEL_FILENAME
METADATA_PATH: Path = MODELS_DIR / MODEL_METADATA_FILENAME

DATABASE_DIR: Path = BASE_DIR / "database"
DB_PATH: Path = Path(os.environ.get("WASTE_DB_PATH", str(DATABASE_DIR / "predictions.db")))

LOGS_DIR: Path = BASE_DIR / "logs"
LOG_FILE: Path = LOGS_DIR / "app.log"

EXPERIMENTS_DIR: Path = BASE_DIR / "experiments"
DATASET_DIR: Path = BASE_DIR / "dataset"

# MLX90640 hardware specifications
THERMAL_HEIGHT: int = 24
THERMAL_WIDTH: int = 32
THERMAL_PIXEL_COUNT: int = THERMAL_HEIGHT * THERMAL_WIDTH  # 768
CAMERA_HFOV_DEG: int = 110
CAMERA_VFOV_DEG: int = 75

# Central Region of Interest (ROI) specifications (specimen focused)
# Initial proposed central 50% window: rows 6..18, cols 8..24 (12x16 = 192 features)
ROI_ROW_START: int = int(os.environ.get("ROI_ROW_START", "6"))
ROI_ROW_END: int = int(os.environ.get("ROI_ROW_END", "18"))
ROI_COL_START: int = int(os.environ.get("ROI_COL_START", "8"))
ROI_COL_END: int = int(os.environ.get("ROI_COL_END", "24"))

ROI_HEIGHT: int = ROI_ROW_END - ROI_ROW_START
ROI_WIDTH: int = ROI_COL_END - ROI_COL_START
ROI_FEATURE_COUNT: int = ROI_HEIGHT * ROI_WIDTH


def get_roi_config() -> dict[str, int]:
    """Return current ROI configuration dictionary."""
    return {
        "row_start": ROI_ROW_START,
        "row_end": ROI_ROW_END,
        "col_start": ROI_COL_START,
        "col_end": ROI_COL_END,
        "height": ROI_HEIGHT,
        "width": ROI_WIDTH,
        "features": ROI_FEATURE_COUNT,
        "frame_height": THERMAL_HEIGHT,
        "frame_width": THERMAL_WIDTH,
    }

# Camera polling & error handling
CAMERA_REFRESH_RATE_HZ: float = float(os.environ.get("CAMERA_REFRESH_RATE_HZ", "2"))
CAMERA_RECONNECT_INTERVAL_SEC: float = float(os.environ.get("CAMERA_RECONNECT_INTERVAL_SEC", "3.0"))
CAMERA_MAX_READ_ERRORS_BEFORE_RECONNECT: int = int(
    os.environ.get("CAMERA_MAX_READ_ERRORS_BEFORE_RECONNECT", "5")
)

# Inference cadence (seconds between predictions when fresh frames arrive)
INFERENCE_INTERVAL_SECONDS: float = float(os.environ.get("INFERENCE_INTERVAL_SECONDS", "1.0"))

# Expected classification labels (normalized lowercase)
EXPECTED_CLASSES: tuple[str, str] = ("dry", "wet")

# Web server configuration
APP_NAME: str = "Smart Waste Classification System"
APP_SUBTITLE: str = "AI-Powered Thermal Waste Detection"
HOST: str = os.environ.get("HOST", "0.0.0.0")
PORT: int = int(os.environ.get("PORT", "5000"))

# Pagination and chart history limits
HISTORY_DEFAULT_LIMIT: int = 50
HISTORY_MAX_LIMIT: int = 200
CHART_HISTORY_LIMIT: int = 60

# SSE streaming settings
SSE_HEARTBEAT_SECONDS: float = 15.0
SSE_CLIENT_QUEUE_SIZE: int = 16


def ensure_runtime_directories() -> None:
    """Create required runtime directories if they do not already exist."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure root and application logging with rotating file and console handlers."""
    ensure_runtime_directories()
    root_logger = logging.getLogger("waste_classifier")
    if root_logger.handlers:
        return root_logger

    root_logger.setLevel(level)
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = RotatingFileHandler(
        LOG_FILE,
        maxBytes=2 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(level)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(level)

    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)
    return root_logger
