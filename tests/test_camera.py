"""Tests for thermal matrix dimensions, ThermalProcessor, and CameraService recovery."""

from __future__ import annotations

import time

import numpy as np
import pytest

from camera.thermal_processor import ThermalProcessor
import config
from services.camera_service import CameraService, CameraState
from services.event_bus import EventBus
from tests.mock_camera import MockThermalCamera


def test_thermal_processor_accepts_24x32_and_768_frames() -> None:
    processor = ThermalProcessor()

    raw_1d = np.linspace(25.82, 32.07, 768, dtype=np.float32)
    frame_1 = processor.process(raw_1d)
    assert frame_1.matrix.shape == (24, 32)
    assert frame_1.matrix.dtype == np.float32
    assert frame_1.matrix.flags["C_CONTIGUOUS"]
    assert frame_1.frame_id == 1
    assert frame_1.min_temp == pytest.approx(25.82, abs=1e-4)
    assert frame_1.max_temp == pytest.approx(32.07, abs=1e-4)
    assert frame_1.avg_temp == pytest.approx(float(np.mean(raw_1d)), abs=1e-4)

    raw_2d = np.full((24, 32), 28.47, dtype=np.float64)
    frame_2 = processor.process(raw_2d)
    assert frame_2.frame_id == 2
    assert frame_2.matrix.shape == (24, 32)
    assert frame_2.matrix.dtype == np.float32
    assert frame_2.avg_temp == pytest.approx(28.47, abs=1e-4)


def test_thermal_processor_rejects_invalid_shape_and_non_finite() -> None:
    processor = ThermalProcessor()

    with pytest.raises(ValueError, match="Invalid thermal frame shape"):
        processor.process(np.zeros((16, 16), dtype=np.float32))

    bad_frame = np.full((24, 32), 25.0, dtype=np.float32)
    bad_frame[3, 7] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        processor.process(bad_frame)


def test_camera_service_captures_frames_and_recovers_from_read_errors() -> None:
    mock_cam = MockThermalCamera(fail_reads_remaining=2)
    bus = EventBus()
    service = CameraService(
        camera=mock_cam,
        event_bus=bus,
        refresh_rate_hz=20.0,
        reconnect_interval_sec=0.05,
        max_errors_before_reconnect=5,
    )

    try:
        service.start()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            frame = service.get_latest_frame()
            if frame is not None:
                break
            time.sleep(0.02)

        frame = service.get_latest_frame()
        assert frame is not None
        assert frame.matrix.shape == (config.THERMAL_HEIGHT, config.THERMAL_WIDTH)
        status = service.get_status()
        assert status["state"] == CameraState.CONNECTED.value
        assert status["connected"] is True
        assert status["consecutive_errors"] == 0
    finally:
        service.stop()

    assert service.get_status()["state"] == CameraState.STOPPED.value
    assert mock_cam.close_count >= 1


def test_camera_service_handles_connection_failure_without_crashing() -> None:
    mock_cam = MockThermalCamera(fail_connect=True)
    service = CameraService(
        camera=mock_cam,
        refresh_rate_hz=10.0,
        reconnect_interval_sec=0.05,
    )

    try:
        service.start()
        time.sleep(0.15)
        status = service.get_status()
        assert status["state"] == CameraState.ERROR.value
        assert status["connected"] is False
        assert "Simulated I2C connection failure" in (status["last_error"] or "")
        assert service.get_latest_frame() is None
    finally:
        service.stop()
