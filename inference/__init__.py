"""Machine learning inference package for wet/dry thermal waste classification."""

from inference.model_interface import (
    InvalidModelError,
    ModelAdapter,
    ModelInferenceError,
    PredictionResult,
    normalize_class_label,
)
from inference.model_loader import ModelLoader, ModelState, ModelStatusInfo
from inference.predictor import Predictor
from inference.preprocessing import ThermalPreprocessor, extract_roi, extract_roi_features

__all__ = [
    "InvalidModelError",
    "ModelAdapter",
    "ModelInferenceError",
    "ModelLoader",
    "ModelState",
    "ModelStatusInfo",
    "PredictionResult",
    "Predictor",
    "ThermalPreprocessor",
    "extract_roi",
    "extract_roi_features",
    "normalize_class_label",
]
