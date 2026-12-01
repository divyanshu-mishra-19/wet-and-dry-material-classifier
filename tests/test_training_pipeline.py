"""Tests for dataset audit CSV parsing and end-to-end Random Forest ROI training pipeline."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

import config
from audit_dataset import audit_dataset_directory, parse_csv_file
from camera.thermal_processor import ThermalProcessor
from inference.model_loader import ModelLoader, ModelState
from inference.predictor import Predictor
from train_model import load_dataset_features, save_model_artifacts, train_and_evaluate


def _write_csv(path: Path, header: list[str] | None, rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if header is not None:
            writer.writerow(header)
        writer.writerows(rows)


def test_parse_csv_supports_trailing_label_and_metadata_columns(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    header = ["frame_id", "material"] + [f"p{i}" for i in range(config.THERMAL_PIXEL_COUNT)] + ["label"]
    rows = []
    for i in range(6):
        pixels = np.round(rng.normal(24.0 if i < 3 else 30.0, 0.2, size=768), 2).tolist()
        rows.append([i + 1, "tissue", *pixels, 1 if i < 3 else 0])

    # Place inside a folder named 'wet' to verify trailing label column takes precedence
    # and does not inflate feature count to 769.
    csv_path = tmp_path / "wet" / "samples.csv"
    _write_csv(csv_path, header, rows)

    parsed = parse_csv_file(csv_path)
    assert parsed["readable"] is True
    assert parsed["sample_count"] == 6
    assert parsed["corrupted_rows"] == 0
    assert parsed["labels"] == [1, 1, 1, 0, 0, 0]
    assert all(m == "tissue" for m in parsed["materials"])


def test_audit_train_load_and_predict_end_to_end(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    data_dir = tmp_path / "dataset"

    wet_rows = [
        np.round(rng.normal(23.0, 0.25, size=config.THERMAL_PIXEL_COUNT), 2).tolist()
        for _ in range(12)
    ]
    dry_rows = [
        np.round(rng.normal(31.0, 0.25, size=config.THERMAL_PIXEL_COUNT), 2).tolist()
        for _ in range(12)
    ]

    _write_csv(data_dir / "wet_paper.csv", [f"p{i}" for i in range(768)], wet_rows)
    _write_csv(data_dir / "dry_cardboard.csv", [f"p{i}" for i in range(768)], dry_rows)

    audit = audit_dataset_directory(data_dir)
    assert audit["total_samples"] == 24
    assert audit["class_distribution"] == {"wet": 12, "dry": 12, "unknown": 0}
    assert audit["roi_validation"]["roi_success"] == 24
    assert audit["roi_validation"]["roi_errors"] == 0

    X, y, materials = load_dataset_features(data_dir)
    assert X.shape == (24, config.ROI_FEATURE_COUNT)
    assert X.dtype == np.float32
    assert set(y.tolist()) == {0, 1}

    clf, metrics, report_str, cm = train_and_evaluate(X, y, materials, test_size=0.25, n_estimators=20)
    assert metrics["accuracy"] == 1.0

    model_path = tmp_path / "models" / "waste_classifier.pkl"
    meta_path = tmp_path / "models" / "model_metadata.json"
    exp_dir = tmp_path / "experiments" / "training"
    save_model_artifacts(
        clf,
        metrics,
        report_str,
        cm,
        output_model_path=model_path,
        metadata_path=meta_path,
        experiments_dir=exp_dir,
    )
    assert clf.n_jobs == 1

    loader = ModelLoader(model_path=model_path, metadata_path=meta_path)
    status = loader.load()
    assert status.state == ModelState.READY
    assert status.expected_features == config.ROI_FEATURE_COUNT

    predictor = Predictor(loader)
    proc = ThermalProcessor()
    wet_pred = predictor.predict_frame(proc.process(np.full((24, 32), 23.0, dtype=np.float32)))
    dry_pred = predictor.predict_frame(proc.process(np.full((24, 32), 31.0, dtype=np.float32)))

    assert wet_pred is not None and wet_pred.predicted_class == "WET"
    assert dry_pred is not None and dry_pred.predicted_class == "DRY"
