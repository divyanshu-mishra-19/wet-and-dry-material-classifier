"""Background inference service processing fresh thermal frames when a model is loaded."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import config
from inference.model_interface import ModelInferenceError, PredictionResult
from inference.model_loader import ModelLoader, ModelState
from inference.predictor import Predictor
from services.camera_service import CameraService
from services.event_bus import EventBus
from services.statistics_service import StatisticsService

logger = logging.getLogger("waste_classifier.services.prediction")


class PredictionService:
    """Runs periodic ML inference on fresh thermal frames and records genuine results."""

    def __init__(
        self,
        camera_service: CameraService,
        model_loader: ModelLoader,
        statistics_service: StatisticsService,
        event_bus: EventBus | None = None,
        inference_interval_seconds: float = config.INFERENCE_INTERVAL_SECONDS,
    ) -> None:
        self._camera_service = camera_service
        self._model_loader = model_loader
        self._predictor = Predictor(model_loader)
        self._statistics_service = statistics_service
        self._event_bus = event_bus
        self._inference_interval = max(0.2, float(inference_interval_seconds))

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._latest_prediction: PredictionResult | None = None
        self._latest_saved_id: int | None = None
        self._last_processed_frame_id: int | None = None
        self._last_inference_error: str | None = None

    def start(self) -> None:
        """Start the background inference worker thread."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._inference_loop,
                name="waste-prediction-service",
                daemon=True,
            )
            self._thread.start()
            logger.info(
                "PredictionService started (interval=%.2fs, model_state=%s).",
                self._inference_interval,
                self._model_loader.get_status().state.value,
            )

    def stop(self, timeout: float = 3.0) -> None:
        """Stop the background inference thread."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        logger.info("PredictionService stopped.")

    def get_latest_prediction_payload(self) -> dict[str, Any]:
        """Return latest genuine prediction or explicit WAITING / unavailable status."""
        model_status = self._model_loader.get_status()
        with self._lock:
            latest = self._latest_prediction
            saved_id = self._latest_saved_id
            last_error = self._last_inference_error

        if model_status.state != ModelState.READY:
            return {
                "available": False,
                "classification": "WAITING",
                "model_status": model_status.to_dict(),
                "prediction": None,
                "error": last_error,
            }

        if latest is None:
            return {
                "available": False,
                "classification": "WAITING",
                "model_status": model_status.to_dict(),
                "prediction": None,
                "error": last_error,
            }

        payload = latest.to_payload()
        payload["id"] = saved_id
        return {
            "available": True,
            "classification": latest.predicted_class,
            "model_status": model_status.to_dict(),
            "prediction": payload,
            "error": last_error,
        }

    def run_once(self) -> PredictionResult | None:
        """Run one guarded inference pass if model is ready and a fresh frame exists."""
        model_status = self._model_loader.get_status()
        if model_status.state != ModelState.READY or not self._predictor.is_ready:
            return None

        frame = self._camera_service.get_latest_frame()
        if frame is None:
            return None

        with self._lock:
            if self._last_processed_frame_id == frame.frame_id:
                return None

        try:
            result = self._predictor.predict_frame(frame)
            if result is None:
                return None
            saved_row = self._statistics_service.record_prediction(
                result,
                model_status=model_status.state.value,
            )
            with self._lock:
                self._latest_prediction = result
                self._latest_saved_id = saved_row.get("id")
                self._last_processed_frame_id = frame.frame_id
                self._last_inference_error = None

            if self._event_bus is not None:
                stats = self._statistics_service.get_statistics()
                self._event_bus.publish(
                    "prediction",
                    {
                        "prediction": {**result.to_payload(), "id": saved_row.get("id")},
                        "statistics": stats,
                    },
                )
            return result

        except (ModelInferenceError, ValueError) as exc:
            logger.error("Inference error on frame %s: %s", frame.frame_id, exc)
            with self._lock:
                self._last_processed_frame_id = frame.frame_id
                self._last_inference_error = str(exc)
            return None
        except Exception as exc:
            logger.exception("Unexpected error during inference")
            with self._lock:
                self._last_inference_error = f"Inference failure: {exc}"
            return None

    def _inference_loop(self) -> None:
        """Continuously poll for fresh thermal frames at configured cadence."""
        while not self._stop_event.is_set():
            cycle_start = time.monotonic()
            self.run_once()
            elapsed = time.monotonic() - cycle_start
            sleep_time = max(0.05, self._inference_interval - elapsed)
            self._stop_event.wait(sleep_time)
