"""Single-owner background camera service managing MLX90640 reads and recovery."""

from __future__ import annotations

from enum import Enum
import logging
import threading
import time
from typing import Any

import config
from camera.mlx90640 import (
    CameraConnectionError,
    CameraInterface,
    CameraReadError,
    MLX90640Camera,
)
from camera.thermal_processor import ThermalFrame, ThermalProcessor
from services.event_bus import EventBus

logger = logging.getLogger("waste_classifier.services.camera")


class CameraState(str, Enum):
    """Operational states of the thermal camera service."""

    STOPPED = "STOPPED"
    CONNECTING = "CONNECTING"
    CONNECTED = "CONNECTED"
    ERROR = "ERROR"


class CameraService:
    """Owns the single MLX90640 sensor connection and publishes live ThermalFrames."""

    def __init__(
        self,
        camera: CameraInterface | None = None,
        event_bus: EventBus | None = None,
        refresh_rate_hz: float = config.CAMERA_REFRESH_RATE_HZ,
        reconnect_interval_sec: float = config.CAMERA_RECONNECT_INTERVAL_SEC,
        max_errors_before_reconnect: int = config.CAMERA_MAX_READ_ERRORS_BEFORE_RECONNECT,
    ) -> None:
        self._camera: CameraInterface = camera or MLX90640Camera(refresh_rate_hz=refresh_rate_hz)
        self._processor = ThermalProcessor()
        self._event_bus = event_bus
        self._refresh_rate_hz = max(0.5, float(refresh_rate_hz))
        self._frame_interval = 1.0 / self._refresh_rate_hz
        self._reconnect_interval = reconnect_interval_sec
        self._max_errors_before_reconnect = max_errors_before_reconnect

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._state: CameraState = CameraState.STOPPED
        self._latest_frame: ThermalFrame | None = None
        self._last_error: str | None = None
        self._consecutive_errors: int = 0
        self._total_frames: int = 0

    def start(self) -> None:
        """Start the single background capture thread."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._set_state(CameraState.CONNECTING, None)
            self._thread = threading.Thread(
                target=self._capture_loop,
                name="mlx90640-camera-service",
                daemon=True,
            )
            self._thread.start()
            logger.info("CameraService started (target=%.1f Hz).", self._refresh_rate_hz)

    def stop(self, timeout: float = 3.0) -> None:
        """Stop the background thread and release camera hardware resources."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        with self._lock:
            try:
                self._camera.close()
            except Exception as exc:
                logger.warning("Error while closing camera: %s", exc)
            self._set_state(CameraState.STOPPED, None)
        logger.info("CameraService stopped.")

    def get_latest_frame(self) -> ThermalFrame | None:
        """Return the most recent validated ThermalFrame without hitting I2C."""
        with self._lock:
            return self._latest_frame

    def get_status(self) -> dict[str, Any]:
        """Return camera connection, rate, and error status."""
        with self._lock:
            latest = self._latest_frame
            return {
                "state": self._state.value,
                "connected": self._state == CameraState.CONNECTED and self._camera.is_connected,
                "refresh_rate_hz": self._refresh_rate_hz,
                "resolution": f"{config.THERMAL_WIDTH}x{config.THERMAL_HEIGHT}",
                "pixel_count": config.THERMAL_PIXEL_COUNT,
                "fov": f"{config.CAMERA_HFOV_DEG}° × {config.CAMERA_VFOV_DEG}°",
                "total_frames": self._total_frames,
                "consecutive_errors": self._consecutive_errors,
                "last_error": self._last_error,
                "last_frame_timestamp": latest.timestamp if latest is not None else None,
                "last_frame_id": latest.frame_id if latest is not None else None,
            }

    def _set_state(self, state: CameraState, error_msg: str | None) -> None:
        """Update state and emit a status event when state or error changes."""
        changed = (self._state != state) or (self._last_error != error_msg)
        self._state = state
        self._last_error = error_msg
        if changed and self._event_bus is not None:
            self._event_bus.publish("camera_status", self.get_status())

    def _capture_loop(self) -> None:
        """Continuously connect and read MLX90640 frames on a single thread."""
        while not self._stop_event.is_set():
            if not self._camera.is_connected:
                if not self._attempt_connect():
                    self._stop_event.wait(self._reconnect_interval)
                    continue

            cycle_start = time.monotonic()
            try:
                raw_frame = self._camera.read_frame()
                thermal_frame = self._processor.process(raw_frame)
                with self._lock:
                    self._latest_frame = thermal_frame
                    self._total_frames += 1
                    self._consecutive_errors = 0
                    self._set_state(CameraState.CONNECTED, None)

                if self._event_bus is not None:
                    self._event_bus.publish("thermal", thermal_frame.to_payload())

            except (CameraReadError, ValueError) as exc:
                self._handle_read_error(str(exc))
            except Exception as exc:
                logger.exception("Unexpected camera capture error")
                self._handle_read_error(f"Unexpected capture error: {exc}")

            elapsed = time.monotonic() - cycle_start
            sleep_time = (
                max(0.005, self._frame_interval - elapsed)
                if elapsed < self._frame_interval
                else 0.002
            )
            self._stop_event.wait(sleep_time)

    def _attempt_connect(self) -> bool:
        """Try connecting to the camera sensor safely."""
        with self._lock:
            self._set_state(CameraState.CONNECTING, self._last_error)
        try:
            self._camera.connect()
            with self._lock:
                self._consecutive_errors = 0
                self._set_state(CameraState.CONNECTED, None)
            return True
        except CameraConnectionError as exc:
            logger.warning("Camera connection failed: %s", exc)
            with self._lock:
                self._set_state(CameraState.ERROR, str(exc))
            return False
        except Exception as exc:
            logger.exception("Unexpected camera connection error")
            with self._lock:
                self._set_state(CameraState.ERROR, f"Camera connection failed: {exc}")
            return False

    def _handle_read_error(self, message: str) -> None:
        """Track consecutive read failures and trigger reconnect if threshold reached."""
        reconnect_needed = False
        with self._lock:
            self._consecutive_errors += 1
            logger.warning(
                "Camera read failure (%d/%d): %s",
                self._consecutive_errors,
                self._max_errors_before_reconnect,
                message,
            )
            if self._consecutive_errors >= self._max_errors_before_reconnect:
                reconnect_needed = True
            self._set_state(CameraState.ERROR, message)

        if reconnect_needed:
            try:
                self._camera.close()
            except Exception:
                pass
            self._stop_event.wait(0.25)
