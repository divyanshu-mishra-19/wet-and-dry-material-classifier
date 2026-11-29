"""Thermal camera hardware abstraction and frame processing package."""

from camera.mlx90640 import (
    CameraConnectionError,
    CameraError,
    CameraInterface,
    CameraReadError,
    MLX90640Camera,
)
from camera.thermal_processor import ThermalFrame, ThermalProcessor

__all__ = [
    "CameraConnectionError",
    "CameraError",
    "CameraInterface",
    "CameraReadError",
    "MLX90640Camera",
    "ThermalFrame",
    "ThermalProcessor",
]
