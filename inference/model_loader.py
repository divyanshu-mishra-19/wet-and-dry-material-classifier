"""Joblib model loader with automatic detection and graceful missing/invalid handling."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import logging
from pathlib import Path
import threading
from typing import Any

import joblib

import config
from inference.model_interface import InvalidModelError, ModelAdapter

logger = logging.getLogger("waste_classifier.inference.model_loader")


class ModelState(str, Enum):
    """Lifecycle states for the ML classification model."""

    NOT_INSTALLED = "NOT_INSTALLED"
    READY = "READY"
    ERROR = "ERROR"


@dataclass(frozen=True)
class ModelStatusInfo:
    """Snapshot of the current model status for API and dashboard display."""

    state: ModelState
    model_path: str
    installed: bool
    ready: bool
    supports_confidence: bool
    model_type: str | None
    message: str
    instructions: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize status info to a JSON-friendly dictionary."""
        return {
            "state": self.state.value,
            "model_path": self.model_path,
            "installed": self.installed,
            "ready": self.ready,
            "supports_confidence": self.supports_confidence,
            "model_type": self.model_type,
            "message": self.message,
            "instructions": self.instructions,
        }


class ModelLoader:
    """Loads and validates models/testmodel.pkl without crashing if absent or invalid."""

    INSTALL_INSTRUCTIONS = (
        f"Place your Joblib-exported scikit-learn model at 'models/{config.MODEL_FILENAME}' "
        "accepting input shape (n_samples, 768) float32 in row-major order and predicting "
        "'dry' / 'wet', then restart the application."
    )

    def __init__(self, model_path: Path | str = config.MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        self._lock = threading.RLock()
        self._adapter: ModelAdapter | None = None
        self._status = ModelStatusInfo(
            state=ModelState.NOT_INSTALLED,
            model_path=str(self.model_path),
            installed=False,
            ready=False,
            supports_confidence=False,
            model_type=None,
            message="MODEL NOT INSTALLED",
            instructions=self.INSTALL_INSTRUCTIONS,
        )

    def load(self) -> ModelStatusInfo:
        """Inspect model_path and load/validate the model if present."""
        with self._lock:
            if not self.model_path.exists():
                self._adapter = None
                self._status = ModelStatusInfo(
                    state=ModelState.NOT_INSTALLED,
                    model_path=str(self.model_path),
                    installed=False,
                    ready=False,
                    supports_confidence=False,
                    model_type=None,
                    message="MODEL NOT INSTALLED",
                    instructions=self.INSTALL_INSTRUCTIONS,
                )
                logger.warning(
                    "Model file not found at %s. Thermal feed active; ML predictions disabled.",
                    self.model_path,
                )
                return self._status

            try:
                loaded_obj = joblib.load(self.model_path)
                adapter = ModelAdapter(loaded_obj)
            except InvalidModelError as exc:
                self._adapter = None
                self._status = ModelStatusInfo(
                    state=ModelState.ERROR,
                    model_path=str(self.model_path),
                    installed=True,
                    ready=False,
                    supports_confidence=False,
                    model_type=None,
                    message=f"Invalid model interface: {exc}",
                    instructions=self.INSTALL_INSTRUCTIONS,
                )
                logger.error("Invalid model at %s: %s", self.model_path, exc)
                return self._status
            except Exception as exc:
                self._adapter = None
                self._status = ModelStatusInfo(
                    state=ModelState.ERROR,
                    model_path=str(self.model_path),
                    installed=True,
                    ready=False,
                    supports_confidence=False,
                    model_type=None,
                    message=f"Failed to load model: {exc}",
                    instructions=self.INSTALL_INSTRUCTIONS,
                )
                logger.exception("Error loading model from %s", self.model_path)
                return self._status

            self._adapter = adapter
            self._status = ModelStatusInfo(
                state=ModelState.READY,
                model_path=str(self.model_path),
                installed=True,
                ready=True,
                supports_confidence=adapter.supports_predict_proba,
                model_type=adapter.model_type,
                message="Model loaded and ready",
                instructions=self.INSTALL_INSTRUCTIONS,
            )
            logger.info(
                "Loaded ML model '%s' from %s (predict_proba=%s).",
                adapter.model_type,
                self.model_path,
                adapter.supports_predict_proba,
            )
            return self._status

    def get_adapter(self) -> ModelAdapter | None:
        """Return the active ModelAdapter if loaded and valid, otherwise None."""
        with self._lock:
            return self._adapter

    def get_status(self) -> ModelStatusInfo:
        """Return the current ModelStatusInfo snapshot."""
        with self._lock:
            return self._status
