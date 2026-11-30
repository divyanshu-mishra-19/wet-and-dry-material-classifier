"""MLX90640 thermal camera driver wrapper using Adafruit CircuitPython MLX90640."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

import config

logger = logging.getLogger("waste_classifier.camera.mlx90640")


class CameraError(Exception):
    """Base exception for thermal camera failures."""


class CameraConnectionError(CameraError):
    """Raised when the thermal camera cannot be initialized or connected."""


class CameraReadError(CameraError):
    """Raised when reading a frame from the thermal camera fails."""


class CameraInterface(ABC):
    """Abstract interface implemented by hardware and test thermal cameras."""

    @abstractmethod
    def connect(self) -> None:
        """Open connection to the thermal sensor."""

    @abstractmethod
    def read_frame(self) -> np.ndarray:
        """Read a single 24x32 float32 Celsius thermal matrix."""

    @abstractmethod
    def close(self) -> None:
        """Release camera and bus resources cleanly."""

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        """Return whether the camera is currently connected."""


class MLX90640Camera(CameraInterface):
    """Hardware driver wrapper for the 7Semi / Melexis MLX90640 over I2C."""

    _REFRESH_RATE_ATTRS = {
        0.5: "REFRESH_0_5_HZ",
        1: "REFRESH_1_HZ",
        2: "REFRESH_2_HZ",
        4: "REFRESH_4_HZ",
        8: "REFRESH_8_HZ",
        16: "REFRESH_16_HZ",
        32: "REFRESH_32_HZ",
        64: "REFRESH_64_HZ",
    }

    def __init__(self, refresh_rate_hz: float = config.CAMERA_REFRESH_RATE_HZ) -> None:
        self.refresh_rate_hz = refresh_rate_hz
        self._i2c: Any = None
        self._mlx: Any = None
        self._connected: bool = False
        self._frame_buffer: list[float] = [0.0] * config.THERMAL_PIXEL_COUNT

    @property
    def is_connected(self) -> bool:
        """Return True when the MLX90640 sensor is initialized."""
        return self._connected and self._mlx is not None

    def connect(self) -> None:
        """Initialize I2C via busio.I2C(board.SCL, board.SDA, frequency=400000) and configure Adafruit MLX90640."""
        if self.is_connected:
            return

        try:
            import adafruit_mlx90640  # type: ignore[import-not-found]
            import board  # type: ignore[import-not-found]
            import busio  # type: ignore[import-not-found]
        except ImportError as exc:
            self._connected = False
            raise CameraConnectionError(
                f"Adafruit MLX90640 dependencies unavailable: {exc}"
            ) from exc

        try:
            # Verified initialization method matching standalone camera test:
            # Explicit busio.I2C on board SCL and SDA pins with 400kHz fast mode
            self._i2c = busio.I2C(
                board.SCL,
                board.SDA,
                frequency=400000,
            )
            self._mlx = adafruit_mlx90640.MLX90640(self._i2c)
            self._configure_refresh_rate(adafruit_mlx90640)
            self._connected = True
            logger.info(
                "Connected to MLX90640 thermal camera (refresh_rate=%.1f Hz, frequency=400kHz).",
                self.refresh_rate_hz,
            )
        except Exception as exc:
            self._cleanup_handles()
            self._connected = False
            raise CameraConnectionError(f"Failed to initialize MLX90640: {exc}") from exc

    def _configure_refresh_rate(self, adafruit_mlx90640_mod: Any) -> None:
        """Apply the configured MLX90640 refresh rate safely."""
        rate_key = int(self.refresh_rate_hz) if self.refresh_rate_hz >= 1 else self.refresh_rate_hz
        attr_name = self._REFRESH_RATE_ATTRS.get(rate_key, "REFRESH_2_HZ")
        refresh_enum = getattr(adafruit_mlx90640_mod, "RefreshRate", None)
        if refresh_enum is not None and hasattr(refresh_enum, attr_name):
            self._mlx.refresh_rate = getattr(refresh_enum, attr_name)
        else:
            logger.warning(
                "RefreshRate.%s not found on adafruit_mlx90640; keeping sensor default.",
                attr_name,
            )

    def read_frame(self) -> np.ndarray:
        """Read 768 temperatures from MLX90640 and return a (24, 32) float32 array."""
        if not self.is_connected:
            raise CameraReadError("Camera is not connected.")

        try:
            self._mlx.getFrame(self._frame_buffer)
        except (ValueError, RuntimeError, OSError) as exc:
            raise CameraReadError(f"MLX90640 frame read error: {exc}") from exc
        except Exception as exc:
            raise CameraReadError(f"Unexpected MLX90640 read failure: {exc}") from exc

        if len(self._frame_buffer) != config.THERMAL_PIXEL_COUNT:
            raise CameraReadError(
                f"Expected {config.THERMAL_PIXEL_COUNT} pixels, received {len(self._frame_buffer)}."
            )

        matrix = np.asarray(self._frame_buffer, dtype=np.float32).reshape(
            (config.THERMAL_HEIGHT, config.THERMAL_WIDTH)
        )

        if not np.all(np.isfinite(matrix)):
            raise CameraReadError("MLX90640 frame contains non-finite values (NaN or Inf).")

        return np.ascontiguousarray(matrix, dtype=np.float32)

    def close(self) -> None:
        """Release MLX90640 and I2C resources."""
        self._cleanup_handles()
        self._connected = False
        logger.info("MLX90640 camera resources released.")

    def _cleanup_handles(self) -> None:
        """Safely deinitialize underlying I2C handle when supported."""
        if self._i2c is not None and hasattr(self._i2c, "deinit"):
            try:
                self._i2c.deinit()
            except Exception as exc:  # pragma: no cover - hardware-specific cleanup
                logger.debug("Ignoring error during I2C deinit: %s", exc)
        self._mlx = None
        self._i2c = None
