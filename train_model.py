#!/usr/bin/env python3
"""Model training pipeline for Smart Waste Classification System.

Trains a Random Forest classifier on central ROI thermal features (12x16 = 192 features),
evaluates classification metrics, and exports:
    - models/waste_classifier.pkl
    - models/model_metadata.json
    - experiments/training/metrics.json
    - experiments/training/classification_report.txt
    - experiments/training/confusion_matrix.png (or ascii text fallback)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sys
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

import config
from audit_dataset import audit_dataset_directory, parse_csv_file
from inference.preprocessing import extract_roi_features

logger = logging.getLogger("waste_classifier.training")


def load_dataset_features(
    data_dir: Path | str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load all valid CSV samples from data_dir and convert to 192 ROI features.

    Returns:
        X: NumPy array of shape (n_samples, 192), dtype float32
        y: NumPy array of shape (n_samples,), dtype int (0=Dry, 1=Wet)
        materials: list of material strings per sample
    """
    root_path = Path(data_dir).resolve()
    if not root_path.exists():
        raise FileNotFoundError(f"Dataset root directory does not exist: {root_path}")

    csv_paths = sorted(root_path.rglob("*.csv"))
    if not csv_paths:
        raise ValueError(f"No CSV files found in {root_path}")

    X_list: list[np.ndarray] = []
    y_list: list[int] = []
    materials_list: list[str] = []

    for path in csv_paths:
        parsed = parse_csv_file(path)
        if not parsed["readable"] or parsed["sample_count"] == 0:
            continue

        for sample_768, label, material in zip(
            parsed["samples"], parsed["labels"], parsed["materials"]
        ):
            if label not in (0, 1):
                # Skip samples without reliable wet/dry label
                continue

            try:
                roi_features = extract_roi_features(sample_768)
                if roi_features.shape == (config.ROI_FEATURE_COUNT,):
                    X_list.append(roi_features)
                    y_list.append(int(label))
                    materials_list.append(str(material))
            except Exception:
                continue

    if not X_list:
        raise ValueError(
            f"No valid labeled samples found in {root_path}. "
            "Ensure CSV files have 768 thermal readings and 'wet'/'dry' folder names or labels."
        )

    X = np.asarray(X_list, dtype=np.float32)
    y = np.asarray(y_list, dtype=np.int64)
    return X, y, materials_list


def train_and_evaluate(
    X: np.ndarray,
    y: np.ndarray,
    materials: list[str],
    test_size: float = 0.2,
    random_state: int = 42,
    n_estimators: int = 200,
    max_depth: int = 15,
) -> tuple[RandomForestClassifier, dict[str, Any], str, np.ndarray]:
    """Train Random Forest classifier on central ROI features and compute detailed metrics."""
    unique_classes = np.unique(y)
    if len(unique_classes) < 2:
        raise ValueError(
            f"Training requires both Dry (0) and Wet (1) samples; found only classes {unique_classes.tolist()}."
        )

    # Stratified split to preserve class ratios
    X_train, X_test, y_train, y_test, mat_train, mat_test = train_test_split(
        X,
        y,
        materials,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )

    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    report_str = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["DRY", "WET"],
        digits=4,
        zero_division=0,
    )

    # Per-material evaluation
    per_material: dict[str, Any] = {}
    mat_test_arr = np.array(mat_test)
    for mat in sorted(set(mat_test)):
        idx = np.where(mat_test_arr == mat)[0]
        if len(idx) > 0:
            m_acc = float(accuracy_score(y_test[idx], y_pred[idx]))
            per_material[mat] = {
                "sample_count": len(idx),
                "accuracy": round(m_acc, 4),
            }

    metrics: dict[str, Any] = {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": {
            "true_dry_pred_dry": int(cm[0, 0]),
            "true_dry_pred_wet": int(cm[0, 1]),
            "true_wet_pred_dry": int(cm[1, 0]),
            "true_wet_pred_wet": int(cm[1, 1]),
        },
        "sample_counts": {
            "total_samples": int(len(X)),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "dry_samples": int((y == 0).sum()),
            "wet_samples": int((y == 1).sum()),
        },
        "per_material_performance": per_material,
    }

    return clf, metrics, report_str, cm


def save_confusion_matrix_figure(
    cm: np.ndarray,
    output_path: Path,
) -> None:
    """Save confusion matrix as PNG if matplotlib is installed, else text representation."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5, 4))
        cax = ax.matshow(cm, cmap="Blues", alpha=0.85)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=14)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred DRY", "Pred WET"])
        ax.set_yticklabels(["True DRY", "True WET"])
        plt.title("Confusion Matrix – Wet vs Dry Waste", pad=12)
        fig.colorbar(cax)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
    except Exception as exc:
        txt_path = output_path.with_suffix(".txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(f"Confusion Matrix (True DRY=[0], True WET=[1]):\n{cm}\n")
        logger.warning("Could not generate PNG confusion matrix (%s); saved to %s", exc, txt_path)


def save_model_artifacts(
    clf: RandomForestClassifier,
    metrics: dict[str, Any],
    report_str: str,
    cm: np.ndarray,
    output_model_path: Path = config.MODELS_DIR / config.PRIMARY_MODEL_FILENAME,
    metadata_path: Path = config.METADATA_PATH,
    experiments_dir: Path = config.EXPERIMENTS_DIR / "training",
) -> None:
    """Persist trained model, metadata, and validation experiment reports."""
    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    experiments_dir.mkdir(parents=True, exist_ok=True)

    # Switch to single-threaded inference after training/evaluation to eliminate
    # per-frame threadpool overhead on Raspberry Pi single-sample predictions.
    clf.n_jobs = 1

    # 1. Save trained model
    joblib.dump(clf, output_model_path)
    logger.info("Saved trained model to %s", output_model_path)

    # 2. Save metadata JSON
    metadata = {
        "model_filename": output_model_path.name,
        "model_type": type(clf).__name__,
        "creation_timestamp": datetime.now(timezone.utc).isoformat(),
        "original_sensor_resolution": [config.THERMAL_HEIGHT, config.THERMAL_WIDTH],
        "roi_shape": [config.ROI_HEIGHT, config.ROI_WIDTH],
        "expected_features": config.ROI_FEATURE_COUNT,
        "roi_boundaries": config.get_roi_config(),
        "feature_ordering": "row-major (C-order)",
        "class_mapping": {
            "0": "dry",
            "1": "wet",
        },
        "model_parameters": {
            "n_estimators": clf.n_estimators,
            "max_depth": clf.max_depth,
            "class_weight": clf.class_weight,
            "random_state": clf.random_state,
        },
        "evaluation_metrics": metrics,
    }
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    # 3. Save experiment reports
    with open(experiments_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with open(experiments_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write("Smart Waste Classification – Validation Report\n")
        f.write(f"Timestamp: {metadata['creation_timestamp']}\n")
        f.write("=" * 60 + "\n\n")
        f.write(report_str)
        f.write("\nSummary Metrics:\n")
        f.write(json.dumps(metrics, indent=2))

    save_confusion_matrix_figure(cm, experiments_dir / "confusion_matrix.png")


def main() -> None:
    """CLI entrypoint for training the waste classification model."""
    parser = argparse.ArgumentParser(description="Train Random Forest waste classifier on central ROI features.")
    parser.add_argument(
        "--data-dir",
        "-d",
        type=str,
        default=str(config.DATASET_DIR),
        help=f"Path to dataset directory (default: {config.DATASET_DIR})",
    )
    parser.add_argument(
        "--output-model",
        "-o",
        type=str,
        default=str(config.MODELS_DIR / config.PRIMARY_MODEL_FILENAME),
        help=f"Path to save trained model (default: models/{config.PRIMARY_MODEL_FILENAME})",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Proportion of dataset to reserve for validation (default: 0.20)",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=200,
        help="Number of trees in Random Forest (default: 200)",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=15,
        help="Maximum depth of trees (default: 15)",
    )
    args = parser.parse_args()

    print("=" * 64)
    print(" MODEL TRAINING – Smart Waste Classification System")
    print(f" Target Model       : {args.output_model}")
    print(f" ROI Feature Count  : {config.ROI_FEATURE_COUNT} ({config.ROI_HEIGHT}×{config.ROI_WIDTH})")
    print(f" Dataset Path       : {args.data_dir}")
    print("=" * 64)

    try:
        X, y, materials = load_dataset_features(args.data_dir)
    except Exception as exc:
        print(f"\n[ERROR] Could not load dataset: {exc}")
        print("Run 'python audit_dataset.py' to inspect your dataset directory.")
        sys.exit(1)

    print(f"Loaded {len(X)} valid samples.")
    print(f"Classes: Dry (0) = {(y == 0).sum()}, Wet (1) = {(y == 1).sum()}")
    print("Training Random Forest classifier...")

    clf, metrics, report_str, cm = train_and_evaluate(
        X,
        y,
        materials,
        test_size=args.test_size,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
    )

    print("\n--- Validation Performance ---")
    print(f"Accuracy  : {metrics['accuracy'] * 100:.2f}%")
    print(f"Precision : {metrics['precision'] * 100:.2f}%")
    print(f"Recall    : {metrics['recall'] * 100:.2f}%")
    print(f"F1-Score  : {metrics['f1_score'] * 100:.2f}%")
    print("\nClassification Report:\n" + report_str)

    output_model_path = Path(args.output_model)
    save_model_artifacts(
        clf,
        metrics,
        report_str,
        cm,
        output_model_path=output_model_path,
        metadata_path=config.METADATA_PATH,
        experiments_dir=config.EXPERIMENTS_DIR / "training",
    )

    print(f"Model saved successfully to {output_model_path}")
    print(f"Metadata saved to {config.METADATA_PATH}")
    print(f"Experiment reports saved to {config.EXPERIMENTS_DIR / 'training'}")
    print("=" * 64)


if __name__ == "__main__":
    main()
