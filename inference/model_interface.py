"""Model interface definitions and scikit-learn adapter for wet/dry classification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

import config


class InvalidModelError(Exception):
    """Raised when a loaded model does not satisfy the required interface or contract."""


class ModelInferenceError(Exception):
    """Raised when running inference with a loaded model fails."""


def normalize_class_label(label: Any) -> str:
    """Normalize a predicted class label to uppercase 'WET' or 'DRY'.

    Supports:
        - String labels: 'wet', 'dry' (case-insensitive)
        - Numeric labels: 1 -> 'WET', 0 -> 'DRY' (standard dataset convention)
    """
    if isinstance(label, bool):
        raise ModelInferenceError(
            f"Unsupported boolean label {label!r}; expected 'wet'/'dry' or 1/0 (Dry=0, Wet=1)."
        )
    if isinstance(label, (bytes, bytearray)):
        text = label.decode("utf-8", errors="replace").strip().lower()
        if text in ("1", "wet"):
            return "WET"
        if text in ("0", "dry"):
            return "DRY"
    elif isinstance(label, (int, np.integer)):
        if int(label) == 1:
            return "WET"
        if int(label) == 0:
            return "DRY"
    elif isinstance(label, (float, np.floating)):
        if float(label) == 1.0:
            return "WET"
        if float(label) == 0.0:
            return "DRY"
    elif isinstance(label, str):
        text = label.strip().lower()
        if text in ("1", "wet"):
            return "WET"
        if text in ("0", "dry"):
            return "DRY"

    raise ModelInferenceError(
        f"Unsupported predicted label {label!r}; expected 'wet'/'dry' or 1/0 (Dry=0, Wet=1)."
    )


@dataclass(frozen=True)
class PredictionResult:
    """Result of a single genuine ML model inference on a thermal frame."""

    frame_id: int
    timestamp: str
    predicted_class: str  # "WET" or "DRY"
    raw_label: str
    confidence: float | None  # Percentage 0.0..100.0 when predict_proba is available, else None
    confidence_available: bool
    inference_time_ms: float
    min_temp: float
    max_temp: float
    avg_temp: float

    def to_payload(self) -> dict[str, Any]:
        """Serialize prediction result for JSON API and real-time updates."""
        return {
            "frame_id": self.frame_id,
            "timestamp": self.timestamp,
            "predicted_class": self.predicted_class,
            "raw_label": self.raw_label,
            "confidence": round(self.confidence, 2) if self.confidence is not None else None,
            "confidence_available": self.confidence_available,
            "inference_time_ms": round(self.inference_time_ms, 3),
            "min_temp": round(self.min_temp, 2),
            "max_temp": round(self.max_temp, 2),
            "avg_temp": round(self.avg_temp, 2),
        }


class ModelAdapter:
    """Adapter wrapping a scikit-learn estimator or Pipeline behind a uniform interface."""

    def __init__(self, estimator: Any, expected_features: int = config.ROI_FEATURE_COUNT) -> None:
        self._estimator = estimator
        self.expected_features = int(expected_features)
        self._validate_estimator()

    @property
    def estimator(self) -> Any:
        """Return the underlying loaded estimator object."""
        return self._estimator

    @property
    def supports_predict_proba(self) -> bool:
        """Return True when the estimator supports calibrated/class probabilities."""
        predict_proba_fn = getattr(self._estimator, "predict_proba", None)
        return callable(predict_proba_fn) and hasattr(self._estimator, "classes_")

    @property
    def model_type(self) -> str:
        """Return a readable class name of the loaded model or Pipeline."""
        return type(self._estimator).__name__

    def _validate_estimator(self) -> None:
        """Validate predict(), feature count (if exposed), and class labels (if exposed)."""
        predict_fn = getattr(self._estimator, "predict", None)
        if not callable(predict_fn):
            raise InvalidModelError(
                f"Loaded object of type '{self.model_type}' does not implement a callable predict()."
            )

        n_features = getattr(self._estimator, "n_features_in_", None)
        if n_features is not None and int(n_features) != self.expected_features:
            raise InvalidModelError(
                f"Model expects {int(n_features)} input features, "
                f"but the current ROI pipeline provides {self.expected_features} features "
                f"(ROI shape: {config.ROI_HEIGHT}x{config.ROI_WIDTH})."
            )

        classes = getattr(self._estimator, "classes_", None)
        if classes is not None:
            normalized_classes = []
            for cls_label in classes:
                try:
                    normalized_classes.append(normalize_class_label(cls_label))
                except ModelInferenceError as exc:
                    raise InvalidModelError(
                        f"Model classes_ {list(classes)!r} contains unsupported class label {cls_label!r}. "
                        "Expected 'dry' / 'wet' or 0 / 1 (Dry=0, Wet=1)."
                    ) from exc
            if len(set(normalized_classes)) != len(normalized_classes):
                raise InvalidModelError(
                    f"Model classes_ {list(classes)!r} contains duplicate normalized class labels."
                )

    def predict(self, features: np.ndarray) -> tuple[str, str, float | None]:
        """Run inference on shape (1, expected_features) float32 features.

        Returns:
            Tuple of (normalized_class, raw_label_str, confidence_percent_or_none).
        """
        if features.shape != (1, self.expected_features):
            raise ModelInferenceError(
                f"Expected features shape (1, {self.expected_features}), got {features.shape}."
            )

        try:
            predictions = self._estimator.predict(features)
        except Exception as exc:
            raise ModelInferenceError(f"Model predict() failed: {exc}") from exc

        if predictions is None or len(predictions) == 0:
            raise ModelInferenceError("Model predict() returned an empty result.")

        raw_pred = predictions[0]
        normalized_class = normalize_class_label(raw_pred)
        raw_label = str(raw_pred)

        confidence: float | None = None
        if self.supports_predict_proba:
            confidence = self._extract_confidence(features, normalized_class)

        return normalized_class, raw_label, confidence

    def _extract_confidence(self, features: np.ndarray, normalized_class: str) -> float | None:
        """Extract probability for the predicted class using classes_ alignment."""
        try:
            probabilities = self._estimator.predict_proba(features)
        except Exception:
            return None

        if probabilities is None or len(probabilities) == 0:
            return None

        row = np.asarray(probabilities[0], dtype=np.float64)
        classes = list(getattr(self._estimator, "classes_", []))
        if row.ndim != 1 or len(row) != len(classes):
            return None

        for idx, cls_label in enumerate(classes):
            try:
                if normalize_class_label(cls_label) == normalized_class:
                    prob = float(row[idx])
                    if np.isfinite(prob):
                        return float(np.clip(prob * 100.0, 0.0, 100.0))
            except ModelInferenceError:
                continue

        return None
