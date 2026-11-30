"""Tests for Predictor, class mapping integrity, confidence handling, and deduplication."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from camera.thermal_processor import ThermalProcessor
import config
from database.db import DatabaseManager
from database.predictions import PredictionRepository
from inference.model_loader import ModelLoader
from inference.predictor import Predictor
from services.camera_service import CameraService
from services.prediction_service import PredictionService
from services.statistics_service import StatisticsService
from tests.mock_camera import MockThermalCamera


def _save_temp_pipeline(
    path: Path,
    dry_temp: float,
    wet_temp: float,
    labels: tuple[Any, Any],
    with_proba: bool,
) -> None:
    rng = np.random.default_rng(7)
    first = rng.normal(loc=dry_temp, scale=0.2, size=(12, config.ROI_FEATURE_COUNT)).astype(np.float32)
    second = rng.normal(loc=wet_temp, scale=0.2, size=(12, config.ROI_FEATURE_COUNT)).astype(np.float32)
    X = np.vstack([first, second])
    y = np.array([labels[0]] * 12 + [labels[1]] * 12)
    clf = LogisticRegression(max_iter=300) if with_proba else LinearSVC()
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
    pipe.fit(X, y)
    joblib.dump(pipe, path)


def test_predictor_respects_class_labels_and_confidence_alignment(tmp_path: Path) -> None:
    model_path = tmp_path / "waste_classifier.pkl"
    # Test numeric classes: 1 = WET, 0 = DRY
    _save_temp_pipeline(model_path, dry_temp=22.0, wet_temp=31.0, labels=(1, 0), with_proba=True)

    loader = ModelLoader(model_path=model_path)
    loader.load()
    predictor = Predictor(loader)
    processor = ThermalProcessor()

    wet_frame = processor.process(np.full((24, 32), 22.0, dtype=np.float32))
    wet_res = predictor.predict_frame(wet_frame)
    assert wet_res is not None
    assert wet_res.predicted_class == "WET"
    assert wet_res.confidence_available is True
    assert wet_res.confidence is not None and wet_res.confidence > 70.0

    dry_frame = processor.process(np.full((24, 32), 31.0, dtype=np.float32))
    dry_res = predictor.predict_frame(dry_frame)
    assert dry_res is not None
    assert dry_res.predicted_class == "DRY"
    assert dry_res.confidence_available is True
    assert dry_res.confidence is not None and dry_res.confidence > 70.0


def test_predictor_handles_missing_model_and_unavailable_confidence(tmp_path: Path) -> None:
    missing_loader = ModelLoader(model_path=tmp_path / "missing.pkl")
    missing_loader.load()
    processor = ThermalProcessor()
    frame = processor.process(np.full((24, 32), 26.0, dtype=np.float32))
    assert Predictor(missing_loader).predict_frame(frame) is None

    no_proba_path = tmp_path / "waste_classifier.pkl"
    _save_temp_pipeline(no_proba_path, dry_temp=30.0, wet_temp=22.0, labels=("dry", "wet"), with_proba=False)
    loader = ModelLoader(model_path=no_proba_path)
    loader.load()
    res = Predictor(loader).predict_frame(frame)
    assert res is not None
    assert res.predicted_class in ("DRY", "WET")
    assert res.confidence is None
    assert res.confidence_available is False


def test_prediction_service_skips_duplicate_frames(tmp_path: Path) -> None:
    model_path = tmp_path / "waste_classifier.pkl"
    _save_temp_pipeline(model_path, dry_temp=31.0, wet_temp=23.0, labels=("dry", "wet"), with_proba=True)

    db = DatabaseManager(tmp_path / "test.db")
    db.initialize()
    repo = PredictionRepository(db)
    stats = StatisticsService(repo)
    loader = ModelLoader(model_path=model_path)
    loader.load()

    mock_cam = MockThermalCamera()
    mock_cam.connect()
    cam_service = CameraService(camera=mock_cam)
    # Seed one frame directly via processor without starting background thread
    frame = cam_service._processor.process(mock_cam.read_frame())
    cam_service._latest_frame = frame

    pred_service = PredictionService(
        camera_service=cam_service,
        model_loader=loader,
        statistics_service=stats,
    )

    first = pred_service.run_once()
    second = pred_service.run_once()  # Same frame_id -> must be skipped

    assert first is not None
    assert second is None
    assert stats.get_statistics()["total_predictions"] == 1
