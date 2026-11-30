"""End-to-end Flask API tests using MockThermalCamera and isolated temporary SQLite/models."""

from __future__ import annotations

from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
from app import create_app
from tests.mock_camera import MockThermalCamera


def _create_compatible_model(path: Path) -> None:
    rng = np.random.default_rng(123)
    dry = rng.normal(loc=30.5, scale=0.3, size=(10, config.ROI_FEATURE_COUNT)).astype(np.float32)
    wet = rng.normal(loc=24.0, scale=0.3, size=(10, config.ROI_FEATURE_COUNT)).astype(np.float32)
    X = np.vstack([dry, wet])
    y = np.array(["dry"] * 10 + ["wet"] * 10)
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=200))])
    pipe.fit(X, y)
    joblib.dump(pipe, path)


def test_api_when_model_is_missing(tmp_path: Path) -> None:
    mock_cam = MockThermalCamera()
    app = create_app(
        db_path=tmp_path / "test.db",
        model_path=tmp_path / "testmodel.pkl",
        camera=mock_cam,
        start_services=True,
        camera_refresh_rate_hz=20.0,
        inference_interval_seconds=0.2,
    )
    app_ctx = app.extensions["waste_ctx"]
    client = app.test_client()

    try:
        # Wait briefly for mock camera to capture at least one frame
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if app_ctx.camera_service.get_latest_frame() is not None:
                break
            time.sleep(0.02)

        assert client.get("/").status_code == 200

        status_resp = client.get("/api/status")
        assert status_resp.status_code == 200
        status_data = status_resp.get_json()
        assert status_data["camera"]["connected"] is True
        assert status_data["model"]["state"] == "NOT_INSTALLED"
        assert status_data["model"]["message"] == "MODEL NOT INSTALLED"
        assert "roi" in status_data
        assert status_data["roi"]["features"] == config.ROI_FEATURE_COUNT

        thermal_resp = client.get("/api/thermal")
        assert thermal_resp.status_code == 200
        thermal_data = thermal_resp.get_json()
        assert thermal_data["available"] is True
        assert thermal_data["frame"]["shape"] == [24, 32]
        assert len(thermal_data["frame"]["matrix"]) == 24
        assert len(thermal_data["frame"]["matrix"][0]) == 32
        assert "roi" in thermal_data
        assert thermal_data["roi"]["features"] == config.ROI_FEATURE_COUNT

        pred_resp = client.get("/api/prediction")
        assert pred_resp.status_code == 200
        pred_data = pred_resp.get_json()
        assert pred_data["available"] is False
        assert pred_data["classification"] == "WAITING"
        assert pred_data["prediction"] is None

        # Ensure zero fake predictions were inserted into SQLite
        stats_data = client.get("/api/statistics").get_json()
        assert stats_data["total_predictions"] == 0
    finally:
        app_ctx.stop()


def test_api_with_installed_model_and_history_clear(tmp_path: Path) -> None:
    model_path = tmp_path / "testmodel.pkl"
    _create_compatible_model(model_path)
    mock_cam = MockThermalCamera(base_min=29.5, base_max=31.5)

    app = create_app(
        db_path=tmp_path / "test.db",
        model_path=model_path,
        camera=mock_cam,
        start_services=True,
        camera_refresh_rate_hz=20.0,
        inference_interval_seconds=0.2,
    )
    app_ctx = app.extensions["waste_ctx"]
    client = app.test_client()

    try:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            stats = client.get("/api/statistics").get_json()
            if stats["total_predictions"] >= 1:
                break
            time.sleep(0.05)

        pred_data = client.get("/api/prediction").get_json()
        assert pred_data["available"] is True
        assert pred_data["classification"] in ("WET", "DRY")
        assert pred_data["prediction"]["confidence_available"] is True

        history_data = client.get("/api/history?limit=10&offset=0").get_json()
        assert history_data["total"] >= 1
        assert len(history_data["items"]) >= 1

        charts_data = client.get("/api/charts?limit=10").get_json()
        assert len(charts_data["timeline"]) >= 1

        # Clear without confirmation must return HTTP 400
        bad_clear = client.post("/api/history/clear", json={"confirmed": False})
        assert bad_clear.status_code == 400

        # Clear with confirmation must return HTTP 200 and reset counts
        good_clear = client.post("/api/history/clear", json={"confirmed": True})
        assert good_clear.status_code == 200
        assert good_clear.get_json()["cleared"] is True
        assert client.get("/api/statistics").get_json()["total_predictions"] == 0
    finally:
        app_ctx.stop()


def test_api_stream_emits_initial_snapshot(tmp_path: Path) -> None:
    mock_cam = MockThermalCamera()
    app = create_app(
        db_path=tmp_path / "test.db",
        model_path=tmp_path / "testmodel.pkl",
        camera=mock_cam,
        start_services=False,
    )
    client = app.test_client()

    resp = client.get("/api/stream", buffered=False)
    assert resp.status_code == 200
    assert resp.mimetype == "text/event-stream"

    first_chunk = next(resp.response).decode("utf-8")
    assert "event: snapshot" in first_chunk
    assert "NOT_INSTALLED" in first_chunk
    resp.close()

