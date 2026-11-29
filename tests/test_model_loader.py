"""Tests for ModelLoader handling of missing, invalid, and valid models."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from inference.model_loader import ModelLoader, ModelState


class ObjectWithoutPredict:
    """Test helper lacking a predict() method."""


def _train_pipeline(labels: tuple[str, str] = ("dry", "wet"), with_proba: bool = True) -> Pipeline:
    rng = np.random.default_rng(42)
    dry_samples = rng.normal(loc=30.0, scale=0.5, size=(10, 768)).astype(np.float32)
    wet_samples = rng.normal(loc=24.0, scale=0.5, size=(10, 768)).astype(np.float32)
    X = np.vstack([dry_samples, wet_samples])
    y = np.array([labels[0]] * 10 + [labels[1]] * 10)
    clf = LogisticRegression(max_iter=200) if with_proba else LinearSVC()
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
    pipe.fit(X, y)
    return pipe


def test_missing_model_returns_not_installed(tmp_path: Path) -> None:
    loader = ModelLoader(model_path=tmp_path / "testmodel.pkl")
    status = loader.load()

    assert status.state == ModelState.NOT_INSTALLED
    assert status.installed is False
    assert status.ready is False
    assert status.message == "MODEL NOT INSTALLED"
    assert loader.get_adapter() is None


def test_corrupted_model_file_returns_error(tmp_path: Path) -> None:
    bad_path = tmp_path / "testmodel.pkl"
    bad_path.write_bytes(b"not-a-valid-joblib-pickle")

    loader = ModelLoader(model_path=bad_path)
    status = loader.load()

    assert status.state == ModelState.ERROR
    assert status.installed is True
    assert status.ready is False
    assert loader.get_adapter() is None


def test_object_without_predict_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "testmodel.pkl"
    joblib.dump(ObjectWithoutPredict(), path)

    loader = ModelLoader(model_path=path)
    status = loader.load()

    assert status.state == ModelState.ERROR
    assert status.ready is False
    assert "predict()" in status.message


def test_model_with_wrong_feature_count_is_rejected(tmp_path: Path) -> None:
    X = np.random.default_rng(0).normal(size=(10, 16)).astype(np.float32)
    y = np.array(["dry"] * 5 + ["wet"] * 5)
    clf = LogisticRegression().fit(X, y)
    path = tmp_path / "testmodel.pkl"
    joblib.dump(clf, path)

    loader = ModelLoader(model_path=path)
    status = loader.load()

    assert status.state == ModelState.ERROR
    assert status.ready is False
    assert "768" in status.message


def test_model_with_ambiguous_integer_classes_is_rejected(tmp_path: Path) -> None:
    X = np.random.default_rng(1).normal(size=(10, 768)).astype(np.float32)
    y = np.array([0] * 5 + [1] * 5)
    clf = LogisticRegression().fit(X, y)
    path = tmp_path / "testmodel.pkl"
    joblib.dump(clf, path)

    loader = ModelLoader(model_path=path)
    status = loader.load()

    assert status.state == ModelState.ERROR
    assert status.ready is False
    assert "ambiguous class mapping" in status.message


def test_valid_sklearn_pipeline_loads_and_detects_proba_support(tmp_path: Path) -> None:
    path = tmp_path / "testmodel.pkl"
    joblib.dump(_train_pipeline(labels=("DRY", "WET"), with_proba=True), path)

    loader = ModelLoader(model_path=path)
    status = loader.load()
    assert status.state == ModelState.READY
    assert status.ready is True
    assert status.supports_confidence is True
    assert loader.get_adapter() is not None

    # Also test estimator without predict_proba
    path_no_proba = tmp_path / "no_proba.pkl"
    joblib.dump(_train_pipeline(labels=("dry", "wet"), with_proba=False), path_no_proba)
    loader_no_proba = ModelLoader(model_path=path_no_proba)
    status_no_proba = loader_no_proba.load()
    assert status_no_proba.state == ModelState.READY
    assert status_no_proba.supports_confidence is False
