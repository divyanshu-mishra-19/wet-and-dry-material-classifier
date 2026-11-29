"""Thermal frame validation, metadata packaging, and summary statistics."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import time
from typing import Any

import numpy as np

import config


@dataclass(frozen=True)
class ThermalFrame:
    """Immutable container for a single validated 24x32 thermal frame."""

    frame_id: int
    timestamp: str
    captured_at: float
    matrix: np.ndarray  # shape: (24, 32), dtype: float32, C-contiguous
    min_temp: float
    max_temp: float
    avg_temp: float

    def to_payload(self) -> dict[str, Any]:
        """Serialize frame for JSON API and real-time dashboard streaming."""
        rounded_matrix = np.round(self.matrix, 2).tolist()
        return {
            "frame_id": self.frame_id,
            "timestamp": self.timestamp,
            "shape": [config.THERMAL_HEIGHT, config.THERMAL_WIDTH],
            "min_temp": round(self.min_temp, 2),
            "max_temp": round(self.max_temp, 2),
            "avg_temp": round(self.avg_temp, 2),
            "matrix": rounded_matrix,
        }


class ThermalProcessor:
    """Validates raw MLX90640 frames and computes thermal statistics."""

    def __init__(self) -> None:
        self._frame_counter: int = 0

    def process(self, raw_frame: np.ndarray | list[float]) -> ThermalFrame:
        """Validate a raw 24x32 or 768-element frame into a ThermalFrame."""
        arr = np.asarray(raw_frame, dtype=np.float32)

        if arr.ndim == 1 and arr.size == config.THERMAL_PIXEL_COUNT:
            arr = arr.reshape((config.THERMAL_HEIGHT, config.THERMAL_WIDTH))
        elif arr.shape != (config.THERMAL_HEIGHT, config.THERMAL_WIDTH):
            raise ValueError(
                f"Invalid thermal frame shape {arr.shape}; expected "
                f"({config.THERMAL_HEIGHT}, {config.THERMAL_WIDTH}) or ({config.THERMAL_PIXEL_COUNT},)."
            )

        if not np.all(np.isfinite(arr)):
            raise ValueError("Thermal frame contains non-finite values (NaN or Inf).")

        matrix = np.ascontiguousarray(arr, dtype=np.float32)
        matrix.setflags(write=False)

        self._frame_counter += 1
        now_utc = datetime.now(timezone.utc)
        return ThermalFrame(
            frame_id=self._frame_counter,
            timestamp=now_utc.isoformat(),
            captured_at=time.monotonic(),
            matrix=matrix,
            min_temp=float(np.min(matrix)),
            max_temp=float(np.max(matrix)),
            avg_temp=float(np.mean(matrix)),
        )
