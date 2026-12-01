"""Joblib model loader with automatic detection, metadata verification, and graceful missing/invalid handling."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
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
    expected_features: int
    message: str
    instructions: str
    metadata: dict[str, Any] | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize status info to a JSON-friendly dictionary."""
        return {
            "state": self.state.value,
            "model_path": self.model_path,
            "installed": self.installed,
            "ready": self.ready,
            "supports_confidence": self.supports_confidence,
            "model_type": self.model_type,
            "expected_features": self.expected_features,
            "message": self.message,
            "instructions": self.instructions,
            "metadata": self.metadata,
        }


class ModelLoader:
    """Loads and validates waste classification models without crashing if absent or invalid."""

    INSTALL_INSTRUCTIONS = (
        f"Place your trained Random Forest model at 'models/{config.PRIMARY_MODEL_FILENAME}' "
        f"or 'models/{config.BACKUP_MODEL_FILENAME}' accepting {config.ROI_FEATURE_COUNT} ROI features "
        f"({config.ROI_HEIGHT}x{config.ROI_WIDTH}) and predicting 'dry'/'wet' (or 0/1), "
        "or train a new model using 'python train_model.py'."
    )

    def __init__(
        self,
        model_path: Path | str | None = None,
        metadata_path: Path | str | None = None,
        expected_features: int = config.ROI_FEATURE_COUNT,
    ) -> None:
        self._custom_path_provided = model_path is not None
        self.model_path = Path(model_path) if model_path is not None else config.MODEL_PATH
        self.metadata_path = Path(metadata_path) if metadata_path is not None else config.METADATA_PATH
        self.expected_features = expected_features
        self._lock = threading.RLock()
        self._adapter: ModelAdapter | None = None
        self._active_path: Path | None = None
        self._metadata: dict[str, Any] | None = None
        self._status = ModelStatusInfo(
            state=ModelState.NOT_INSTALLED,
            model_path=str(self.model_path),
            installed=False,
            ready=False,
            supports_confidence=False,
            model_type=None,
            expected_features=self.expected_features,
            message="MODEL NOT INSTALLED",
            instructions=self.INSTALL_INSTRUCTIONS,
            metadata=None,
        )

    def _resolve_model_path(self) -> Path | None:
        """Find the preferred model file (waste_classifier.pkl first, then testmodel.pkl)."""
        if self.model_path.exists():
            return self.model_path

        # If primary path doesn't exist and no explicit custom path was specified,
        # check backup / fallback in the models directory
        if not self._custom_path_provided and config.BACKUP_MODEL_PATH.exists():
            return config.BACKUP_MODEL_PATH

        return None

    def _load_metadata(self) -> dict[str, Any] | None:
        """Load optional model metadata if present."""
        if self.metadata_path.exists():
            try:
                with open(self.metadata_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as exc:
                logger.warning("Could not read metadata from %s: %s", self.metadata_path, exc)
        return None

    def load(self) -> ModelStatusInfo:
        """Inspect and load/validate the ML model if present."""
        with self._lock:
            resolved_path = self._resolve_model_path()
            self._metadata = self._load_metadata()

            # Determine expected features (use matching metadata if explicitly stated, else config)
            if self._metadata and not self._custom_path_provided:
                meta_filename = self._metadata.get("model_filename")
                if meta_filename and resolved_path is not None and meta_filename != resolved_path.name:
                    logger.debug(
                        "Ignoring metadata for %s because active model is %s.",
                        meta_filename,
                        resolved_path.name,
                    )
                    self._metadata = None

            expected_feat = self.expected_features
            if self._metadata and "expected_features" in self._metadata:
                expected_feat = int(self._metadata["expected_features"])

            if resolved_path is None:
                self._adapter = None
                self._active_path = None
                self._status = ModelStatusInfo(
                    state=ModelState.NOT_INSTALLED,
                    model_path=str(self.model_path),
                    installed=False,
                    ready=False,
                    supports_confidence=False,
                    model_type=None,
                    expected_features=expected_feat,
                    message="MODEL NOT INSTALLED",
                    instructions=self.INSTALL_INSTRUCTIONS,
                    metadata=self._metadata,
                )
                logger.warning(
                    "No ML model found at %s or %s. Thermal feed active; ML predictions disabled.",
                    self.model_path,
                    config.BACKUP_MODEL_PATH,
                )
                return self._status

            self._active_path = resolved_path
            try:
                loaded_obj = joblib.load(resolved_path)
                adapter = ModelAdapter(loaded_obj, expected_features=expected_feat)
                self._optimize_for_single_sample_inference(loaded_obj)
            except InvalidModelError as exc:
                self._adapter = None
                self._status = ModelStatusInfo(
                    state=ModelState.ERROR,
                    model_path=str(resolved_path),
                    installed=True,
                    ready=False,
                    supports_confidence=False,
                    model_type=None,
                    expected_features=expected_feat,
                    message=f"Incompatible model: {exc}",
                    instructions=self.INSTALL_INSTRUCTIONS,
                    metadata=self._metadata,
                )
                logger.error("Incompatible model at %s: %s", resolved_path, exc)
                return self._status
            except Exception as exc:
                self._adapter = None
                self._status = ModelStatusInfo(
                    state=ModelState.ERROR,
                    model_path=str(resolved_path),
                    installed=True,
                    ready=False,
                    supports_confidence=False,
                    model_type=None,
                    expected_features=expected_feat,
                    message=f"Failed to load model: {exc}",
                    instructions=self.INSTALL_INSTRUCTIONS,
                    metadata=self._metadata,
                )
                logger.exception("Error loading model from %s", resolved_path)
                return self._status

            self._adapter = adapter
            self._status = ModelStatusInfo(
                state=ModelState.READY,
                model_path=str(resolved_path),
                installed=True,
                ready=True,
                supports_confidence=adapter.supports_predict_proba,
                model_type=adapter.model_type,
                expected_features=expected_feat,
                message="Model loaded and ready",
                instructions=self.INSTALL_INSTRUCTIONS,
                metadata=self._metadata,
            )
            logger.info(
                "Loaded ML model '%s' from %s (features=%d, predict_proba=%s).",
                adapter.model_type,
                resolved_path,
                expected_feat,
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

    @staticmethod
    def _optimize_for_single_sample_inference(estimator: Any) -> None:
        """Set n_jobs=1 on loaded forest estimators to avoid per-frame threadpool overhead."""
        targets = [estimator]
        named_steps = getattr(estimator, "named_steps", None)
        if isinstance(named_steps, dict):
            targets.extend(named_steps.values())
        for target in targets:
            if getattr(target, "n_jobs", None) == -1:
                try:
                    target.n_jobs = 1
                except Exception:
                    pass
