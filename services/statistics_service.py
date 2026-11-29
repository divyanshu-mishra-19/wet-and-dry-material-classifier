"""Statistics and prediction history service coordinating persistence and live updates."""

from __future__ import annotations

from typing import Any

import config
from database.predictions import PredictionRepository
from inference.model_interface import PredictionResult
from services.event_bus import EventBus


class StatisticsService:
    """High-level coordinator for prediction records, KPI metrics, and Chart.js data."""

    def __init__(
        self,
        repository: PredictionRepository,
        event_bus: EventBus | None = None,
    ) -> None:
        self._repo = repository
        self._event_bus = event_bus

    def record_prediction(
        self,
        prediction: PredictionResult,
        model_status: str,
    ) -> dict[str, Any]:
        """Persist a genuine ML prediction and broadcast updated stats if configured."""
        saved = self._repo.insert_prediction(
            timestamp=prediction.timestamp,
            predicted_class=prediction.predicted_class,
            confidence=prediction.confidence,
            min_temperature=prediction.min_temp,
            max_temperature=prediction.max_temp,
            average_temperature=prediction.avg_temp,
            inference_time_ms=prediction.inference_time_ms,
            model_status=model_status,
        )
        return saved

    def get_statistics(self) -> dict[str, Any]:
        """Return classification totals and wet/dry percentages."""
        return self._repo.get_statistics()

    def get_history(
        self,
        limit: int = config.HISTORY_DEFAULT_LIMIT,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Return paginated prediction history."""
        return self._repo.get_recent_predictions(limit=limit, offset=offset)

    def get_charts(self, limit: int = config.CHART_HISTORY_LIMIT) -> dict[str, Any]:
        """Return Chart.js-ready distribution and time-series datasets."""
        return self._repo.get_chart_data(limit=limit)

    def clear_history(self) -> dict[str, Any]:
        """Clear prediction history and broadcast refreshed empty statistics."""
        deleted_count = self._repo.clear_history()
        stats = self.get_statistics()
        if self._event_bus is not None:
            self._event_bus.publish("history_cleared", {"deleted": deleted_count, "statistics": stats})
        return {"deleted": deleted_count, "statistics": stats}
