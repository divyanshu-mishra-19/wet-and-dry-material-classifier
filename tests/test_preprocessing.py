"""Tests for central ROI extraction and (1, 192) float32 row-major preprocessing contract."""

from __future__ import annotations

import numpy as np
import pytest

import config
from inference.preprocessing import ThermalPreprocessor, extract_roi, extract_roi_features


def test_extract_roi_from_2d_and_1d_frame() -> None:
    # Create 24x32 frame with values = row * 32 + col
    grid = np.arange(768, dtype=np.float32).reshape((24, 32), order="C")

    # 1. Test 2D matrix input
    roi_2d = extract_roi(grid)
    assert roi_2d.shape == (12, 16)
    assert roi_2d.dtype == np.float32
    assert roi_2d.flags["C_CONTIGUOUS"]

    # Verify boundaries: rows 6..18, cols 8..24
    assert roi_2d[0, 0] == grid[6, 8]
    assert roi_2d[-1, -1] == grid[17, 23]
    assert roi_2d[0, 0] == float(6 * 32 + 8)

    # 2. Test 1D array input (768 elements)
    grid_1d = grid.flatten(order="C")
    roi_from_1d = extract_roi(grid_1d)
    assert np.array_equal(roi_2d, roi_from_1d)


def test_extract_roi_features_and_preprocessor_prepare_input() -> None:
    matrix = np.arange(768, dtype=np.float32).reshape((24, 32), order="C")
    fortran_view = np.asfortranarray(matrix)

    # extract_roi_features returns 1D array of shape (192,)
    features_1d = extract_roi_features(fortran_view)
    assert features_1d.shape == (192,)
    assert features_1d.dtype == np.float32

    # ThermalPreprocessor.prepare_input returns 2D array of shape (1, 192) in C-order
    model_input = ThermalPreprocessor.prepare_input(fortran_view)
    assert model_input.shape == (1, 192)
    assert model_input.dtype == np.float32
    assert model_input.flags["C_CONTIGUOUS"]
    assert model_input[0, 0] == matrix[6, 8]


def test_preprocessing_rejects_wrong_dimensions_or_nan() -> None:
    with pytest.raises(ValueError, match="Expected thermal frame shape"):
        ThermalPreprocessor.prepare_input(np.zeros((12, 64), dtype=np.float32))

    with pytest.raises(ValueError, match="Expected thermal frame shape"):
        ThermalPreprocessor.prepare_input(np.zeros((500,), dtype=np.float32))

    bad = np.ones((24, 32), dtype=np.float32)
    bad[6, 8] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        ThermalPreprocessor.prepare_input(bad)


def test_custom_roi_boundary_support() -> None:
    matrix = np.arange(768, dtype=np.float32).reshape((24, 32))
    custom_roi = extract_roi(matrix, row_start=4, row_end=20, col_start=6, col_end=26)
    assert custom_roi.shape == (16, 20)

    with pytest.raises(ValueError, match="Invalid row slice"):
        extract_roi(matrix, row_start=20, row_end=10)
