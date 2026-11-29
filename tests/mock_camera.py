"""Mock thermal camera strictly for software testing (never used in production)."""

from __future__ import annotations

import numpy as np

from camera.mlx90640 import CameraConnectionError, CameraInterface, CameraReadError
import config


class MockThermalCamera(CameraInterface):
    """Deterministic test camera producing 24x32 float32 Celsius frames."""

    def __init__(
        self,
        *,
        fail_connect: bool = False,
        fail_reads_remaining: int = 0,
        base_min: float = 25.82,
        base_max: float = 32.07,
    ) -> None:
        self.fail_connect = fail_connect
        self.fail_reads_remaining = fail_reads_remaining
        self.base_min = base_min
        self.base_max = base_max
        self._connected = False
        self.read_count = 0
        self.close_count = 0

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self) -> None:
        if self.fail_connect:
            raise CameraConnectionError("Simulated I2C connection failure")
        self._connected = True

    def read_frame(self) -> np.ndarray:
        if not self._connected:
            raise CameraReadError("Mock camera not connected")
        if self.fail_reads_remaining > 0:
            self.fail_reads_remaining -= 1
            raise CameraReadError("Simulated transient MLX90640 read error")

        self.read_count += 1
        # Deterministic gradient matching realistic room/waste temperatures (25.82C .. 32.07C)
        gradient = np.linspace(
            self.base_min,
            self.base_max,
            config.THERMAL_PIXEL_COUNT,
            dtype=np.float32,
        )
        # Shift slightly per frame so successive frames differ deterministically
        shift = np.float32((self.read_count % 5) * 0.05)
        return np.ascontiguousarray(
            (gradient + shift).reshape((config.THERMAL_HEIGHT, config.THERMAL_WIDTH)),
            dtype=np.float32,
        )

    def close(self) -> None:
        self._connected = False
        self.close_count += 1
