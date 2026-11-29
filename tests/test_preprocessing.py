"""Tests for the fixed (1, 768) float32 row-major preprocessing contract."""

from __future__ import annotations

import numpy as np
import pytest

from inference.preprocessing import ThermalPreprocessor


def test_preprocessing_preserves_row_major_order_and_dtype() -> None:
    matrix = np.arange(768, dtype=np.float32).reshape((24, 32), order="C")
    # Pass a Fortran-ordered view to ensure preprocessor enforces row-major C order
    fortran_view = np.asfortranarray(matrix)

    features = ThermalPreprocessor.prepare_input(fortran_view)
    assert features.shape == (1, 768)
    assert features.dtype == np.float32
    assert features.flags["C_CONTIGUOUS"]

    # Verify exact pixel-by-pixel row-major mapping without scaling or normalization
    for row in range(24):
        for col in range(32):
            expected_val = float(row * 32 + col)
            assert features[0, row * 32 + col] == pytest.approx(expected_val)


def test_preprocessing_rejects_wrong_dimensions_or_nan() -> None:
    with pytest.raises(ValueError, match="Expected thermal matrix of shape"):
        ThermalPreprocessor.prepare_input(np.zeros((12, 64), dtype=np.float32))

    bad = np.ones((24, 32), dtype=np.float32)
    bad[0, 0] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        ThermalPreprocessor.prepare_input(bad)
