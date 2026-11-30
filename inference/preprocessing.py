"""Central Region of Interest (ROI) extraction and preprocessing for MLX90640 thermal frames.

Contract:
    - Input frame: raw Celsius temperature matrix of shape (24, 32) or 768-element 1D array
    - Central ROI: rows [6:18], cols [8:24] by default (configurable in config.py)
    - ROI shape: (12, 16)
    - Output features: 2D NumPy array of shape (1, 192), dtype float32, row-major ('C') order
    - Shared: The exact same function is used across dataset audit, model training, and live inference.
"""

from __future__ import annotations

import numpy as np

import config


def extract_roi(
    frame: np.ndarray | list[float],
    row_start: int | None = None,
    row_end: int | None = None,
    col_start: int | None = None,
    col_end: int | None = None,
) -> np.ndarray:
    """Extract a 2D central Region of Interest (ROI) matrix from a thermal frame.

    Args:
        frame: 2D array of shape (24, 32) or 1D array of length 768 containing Celsius readings.
        row_start: Starting row index (default config.ROI_ROW_START).
        row_end: Ending row index exclusive (default config.ROI_ROW_END).
        col_start: Starting column index (default config.ROI_COL_START).
        col_end: Ending column index exclusive (default config.ROI_COL_END).

    Returns:
        2D NumPy array of shape (height, width) with float32 values.
    """
    arr = np.asarray(frame, dtype=np.float32)

    if arr.ndim == 1:
        if arr.size != config.THERMAL_PIXEL_COUNT:
            raise ValueError(
                f"Expected thermal frame shape ({config.THERMAL_HEIGHT}, {config.THERMAL_WIDTH}) "
                f"or 1D array of size {config.THERMAL_PIXEL_COUNT}, got size {arr.size}."
            )
        matrix = arr.reshape((config.THERMAL_HEIGHT, config.THERMAL_WIDTH), order="C")
    elif arr.shape == (config.THERMAL_HEIGHT, config.THERMAL_WIDTH):
        matrix = arr
    else:
        raise ValueError(
            f"Expected thermal frame shape ({config.THERMAL_HEIGHT}, {config.THERMAL_WIDTH}) "
            f"or ({config.THERMAL_PIXEL_COUNT},), got {arr.shape}."
        )

    if not np.all(np.isfinite(matrix)):
        raise ValueError("Thermal frame contains non-finite values (NaN or Inf).")

    r_s = config.ROI_ROW_START if row_start is None else int(row_start)
    r_e = config.ROI_ROW_END if row_end is None else int(row_end)
    c_s = config.ROI_COL_START if col_start is None else int(col_start)
    c_e = config.ROI_COL_END if col_end is None else int(col_end)

    if not (0 <= r_s < r_e <= config.THERMAL_HEIGHT):
        raise ValueError(f"Invalid row slice [{r_s}:{r_e}] for frame height {config.THERMAL_HEIGHT}.")
    if not (0 <= c_s < c_e <= config.THERMAL_WIDTH):
        raise ValueError(f"Invalid col slice [{c_s}:{c_e}] for frame width {config.THERMAL_WIDTH}.")

    roi = matrix[r_s:r_e, c_s:c_e]
    return np.ascontiguousarray(roi, dtype=np.float32)


def extract_roi_features(
    frame: np.ndarray | list[float],
    row_start: int | None = None,
    row_end: int | None = None,
    col_start: int | None = None,
    col_end: int | None = None,
) -> np.ndarray:
    """Extract flattened 1D ROI features in row-major order.

    Returns:
        1D NumPy array of shape (ROI_FEATURE_COUNT,), dtype float32.
    """
    roi_2d = extract_roi(
        frame,
        row_start=row_start,
        row_end=row_end,
        col_start=col_start,
        col_end=col_end,
    )
    return roi_2d.flatten(order="C")


class ThermalPreprocessor:
    """Unified preprocessor converting a raw 24x32 thermal matrix into ROI features."""

    EXPECTED_FRAME_SHAPE = (config.THERMAL_HEIGHT, config.THERMAL_WIDTH)
    ROI_SHAPE = (config.ROI_HEIGHT, config.ROI_WIDTH)
    EXPECTED_FEATURES = config.ROI_FEATURE_COUNT

    @classmethod
    def extract_roi(cls, thermal_matrix: np.ndarray) -> np.ndarray:
        """Extract 2D central ROI matrix of shape (12, 16)."""
        return extract_roi(thermal_matrix)

    @classmethod
    def prepare_input(cls, thermal_matrix: np.ndarray) -> np.ndarray:
        """Validate, extract central ROI, and flatten to shape (1, 192) float32 in C-order."""
        features_1d = extract_roi_features(thermal_matrix)
        flattened = features_1d.reshape((1, cls.EXPECTED_FEATURES), order="C")
        return flattened
