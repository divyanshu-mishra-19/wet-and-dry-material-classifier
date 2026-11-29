"""End-to-end predictor combining fixed preprocessing with the loaded ModelAdapter."""

from __future__ import annotations

import time

from camera.thermal_processor import ThermalFrame
from inference.model_interface import ModelInferenceError, PredictionResult
from inference.model_loader import ModelLoader
from inference.preprocessing import ThermalPreprocessor


class Predictor:
    """Runs real-time wet/dry inference on validated ThermalFrame objects."""

    def __init__(self, model_loader: ModelLoader) -> None:
        self._model_loader = model_loader

    @property
    def is_ready(self) -> bool:
        """Return True when a valid ML model is currently loaded."""
        return self._model_loader.get_adapter() is not None

    def predict_frame(self, frame: ThermalFrame) -> PredictionResult | None:
        """Run inference on frame. Returns None when no valid model is loaded."""
        adapter = self._model_loader.get_adapter()
        if adapter is None:
            return None

        start_time = time.perf_counter()
        features = ThermalPreprocessor.prepare_input(frame.matrix)
        predicted_class, raw_label, confidence = adapter.predict(features)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return PredictionResult(
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            predicted_class=predicted_class,
            raw_label=raw_label,
            confidence=confidence,
            confidence_available=confidence is not None,
            inference_time_ms=elapsed_ms,
            min_temp=frame.min_temp,
            max_temp=frame.max_temp,
            avg_temp=frame.avg_temp,
        )
