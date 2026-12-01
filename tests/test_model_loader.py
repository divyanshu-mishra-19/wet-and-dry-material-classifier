"""Tests for ModelLoader handling of missing, incompatible, and valid ROI models."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import config
from inference.model_loader import ModelLoader, ModelState


class ObjectWithoutPredict:
    """Test helper lacking a predict() method."""


def _train_roi_pipeline(labels: tuple[Any, Any] = ("dry", "wet"), with_proba: bool = True) -> Pipeline:
    rng = np.random.default_rng(42)
    dry_samples = rng.normal(loc=30.0, scale=0.5, size=(10, config.ROI_FEATURE_COUNT)).astype(np.float32)
    wet_samples = rng.normal(loc=24.0, scale=0.5, size=(10, config.ROI_FEATURE_COUNT)).astype(np.float32)
    X = np.vstack([dry_samples, wet_samples])
    y = np.array([labels[0]] * 10 + [labels[1]] * 10)
    clf = LogisticRegression(max_iter=200) if with_proba else LinearSVC()
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
    pipe.fit(X, y)
    return pipe


def test_missing_model_returns_not_installed(tmp_path: Path) -> None:
    loader = ModelLoader(model_path=tmp_path / "waste_classifier.pkl")
    status = loader.load()

    assert status.state == ModelState.NOT_INSTALLED
    assert status.installed is False
    assert status.ready is False
    assert status.message == "MODEL NOT INSTALLED"
    assert loader.get_adapter() is None


def test_corrupted_model_file_returns_error(tmp_path: Path) -> None:
    bad_path = tmp_path / "waste_classifier.pkl"
    bad_path.write_bytes(b"not-a-valid-joblib-pickle")

    loader = ModelLoader(model_path=bad_path)
    status = loader.load()

    assert status.state == ModelState.ERROR
    assert status.installed is True
    assert status.ready is False
    assert loader.get_adapter() is None


def test_object_without_predict_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "waste_classifier.pkl"
    joblib.dump(ObjectWithoutPredict(), path)

    loader = ModelLoader(model_path=path)
    status = loader.load()

    assert status.state == ModelState.ERROR
    assert status.ready is False
    assert "predict()" in status.message


def test_model_with_14_features_is_rejected(tmp_path: Path) -> None:
    # Simulates the old 14-feature model
    X = np.random.default_rng(0).normal(size=(10, 14)).astype(np.float32)
    y = np.array([0] * 5 + [1] * 5)
    clf = LogisticRegression().fit(X, y)
    path = tmp_path / "waste_classifier.pkl"
    joblib.dump(clf, path)

    loader = ModelLoader(model_path=path)
    status = loader.load()

    assert status.state == ModelState.ERROR
    assert status.ready is False
    assert "14" in status.message
    assert "192" in status.message


def test_model_with_numeric_classes_0_and_1_is_accepted(tmp_path: Path) -> None:
    # Verifies support for [0, 1] target classes (Dry=0, Wet=1)
    path = tmp_path / "waste_classifier.pkl"
    joblib.dump(_train_roi_pipeline(labels=(0, 1), with_proba=True), path)

    loader = ModelLoader(model_path=path)
    status = loader.load()

    assert status.state == ModelState.READY
    assert status.ready is True
    assert status.supports_confidence is True
    assert loader.get_adapter() is not None


def test_model_with_unsupported_classes_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "waste_classifier.pkl"
    joblib.dump(_train_roi_pipeline(labels=("plastic", "metal"), with_proba=True), path)

    loader = ModelLoader(model_path=path)
    status = loader.load()

    assert status.state == ModelState.ERROR
    assert status.ready is False
    assert "unsupported class label" in status.message


def test_valid_sklearn_pipeline_loads_and_detects_proba_support(tmp_path: Path) -> None:
    path = tmp_path / "waste_classifier.pkl"
    joblib.dump(_train_roi_pipeline(labels=("DRY", "WET"), with_proba=True), path)

    loader = ModelLoader(model_path=path)
    status = loader.load()
    assert status.state == ModelState.READY
    assert status.ready is True
    assert status.supports_confidence is True
    assert loader.get_adapter() is not None

    # Estimator without predict_proba
    path_no_proba = tmp_path / "no_proba.pkl"
    joblib.dump(_train_roi_pipeline(labels=("dry", "wet"), with_proba=False), path_no_proba)
    loader_no_proba = ModelLoader(model_path=path_no_proba)
    status_no_proba = loader_no_proba.load()
    assert status_no_proba.state == ModelState.READY
    assert status_no_proba.supports_confidence is False


def test_default_loader_falls_back_to_backup_model_and_ignores_mismatched_metadata(
    tmp_path: Path, monkeypatch
) -> None:
    import json

    primary_path = tmp_path / "waste_classifier.pkl"
    backup_path = tmp_path / "testmodel.pkl"
    metadata_path = tmp_path / "model_metadata.json"

    joblib.dump(_train_roi_pipeline(labels=(0, 1), with_proba=True), backup_path)
    metadata_path.write_text(
        json.dumps({"model_filename": "waste_classifier.pkl", "expected_features": 768}),
        encoding="utf-8",
    )

    monkeypatch.setattr(config, "MODEL_PATH", primary_path)
    monkeypatch.setattr(config, "BACKUP_MODEL_PATH", backup_path)
    monkeypatch.setattr(config, "METADATA_PATH", metadata_path)

    loader = ModelLoader()
    status = loader.load()
    assert status.state == ModelState.READY
    assert status.model_path == str(backup_path)
    assert status.expected_features == config.ROI_FEATURE_COUNT
    assert status.metadata is None


def test_normalize_class_label_rejects_booleans() -> None:
    import pytest
    from inference.model_interface import ModelInferenceError, normalize_class_label

    with pytest.raises(ModelInferenceError):
        normalize_class_label(True)
    with pytest.raises(ModelInferenceError):
        normalize_class_label(False)
