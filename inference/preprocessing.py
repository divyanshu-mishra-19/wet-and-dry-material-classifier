"""Fixed model input contract preprocessing for MLX90640 thermal frames.

Contract:
    - Input frame: raw Celsius temperature matrix of shape (24, 32)
    - Output features: 2D NumPy array of shape (1, 768), dtype float32, row-major ('C') order
    - No ad-hoc scaling, normalization, or feature extraction is applied here;
      any model-specific preprocessing must live inside the serialized scikit-learn Pipeline.
"""

from __future__ import annotations

import numpy as np

import config


class ThermalPreprocessor:
    """Converts a raw 24x32 Celsius thermal matrix into the fixed (1, 768) float32 contract."""

    EXPECTED_SHAPE = (config.THERMAL_HEIGHT, config.THERMAL_WIDTH)
    EXPECTED_FEATURES = config.THERMAL_PIXEL_COUNT

    @classmethod
    def prepare_input(cls, thermal_matrix: np.ndarray) -> np.ndarray:
        """Validate and flatten a raw 24x32 Celsius matrix into shape (1, 768) float32 C-order."""
        arr = np.asarray(thermal_matrix, dtype=np.float32)

        if arr.shape != cls.EXPECTED_SHAPE:
            raise ValueError(
                f"Expected thermal matrix of shape {cls.EXPECTED_SHAPE}, got {arr.shape}."
            )

        if not np.all(np.isfinite(arr)):
            raise ValueError("Thermal matrix contains non-finite values (NaN or Inf).")

        contiguous = np.ascontiguousarray(arr, dtype=np.float32)
        flattened = contiguous.reshape((1, cls.EXPECTED_FEATURES), order="C")
        return flattened
