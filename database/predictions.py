"""Prediction history queries, statistics aggregation, and chart series."""

from __future__ import annotations

from typing import Any

import config
from database.db import DatabaseManager


class PredictionRepository:
    """Data access layer for genuine ML predictions stored in SQLite."""

    VALID_CLASSES = {"WET", "DRY"}

    def __init__(self, db_manager: DatabaseManager) -> None:
        self._db = db_manager

    def insert_prediction(
        self,
        *,
        timestamp: str,
        predicted_class: str,
        confidence: float | None,
        min_temperature: float,
        max_temperature: float,
        average_temperature: float,
        inference_time_ms: float,
        model_status: str,
    ) -> dict[str, Any]:
        """Insert a genuine prediction record and return the stored row."""
        normalized_class = str(predicted_class).strip().upper()
        if normalized_class not in self.VALID_CLASSES:
            raise ValueError(
                f"Refusing to store non-genuine predicted_class {predicted_class!r}."
            )

        with self._db.connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO predictions (
                    timestamp,
                    predicted_class,
                    confidence,
                    min_temperature,
                    max_temperature,
                    average_temperature,
                    inference_time_ms,
                    model_status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    timestamp,
                    normalized_class,
                    round(float(confidence), 2) if confidence is not None else None,
                    round(float(min_temperature), 2),
                    round(float(max_temperature), 2),
                    round(float(average_temperature), 2),
                    round(float(inference_time_ms), 3),
                    model_status,
                ),
            )
            row_id = cursor.lastrowid
            row = conn.execute(
                "SELECT * FROM predictions WHERE id = ?;", (row_id,)
            ).fetchone()
            return dict(row) if row is not None else {"id": row_id}

    def get_recent_predictions(
        self,
        limit: int = config.HISTORY_DEFAULT_LIMIT,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Fetch paginated prediction history ordered newest-first."""
        safe_limit = max(1, min(int(limit), config.HISTORY_MAX_LIMIT))
        safe_offset = max(0, int(offset))

        with self._db.connection() as conn:
            total_row = conn.execute(
                "SELECT COUNT(*) AS total FROM predictions;"
            ).fetchone()
            total = int(total_row["total"]) if total_row is not None else 0

            rows = conn.execute(
                """
                SELECT
                    id,
                    timestamp,
                    predicted_class,
                    confidence,
                    min_temperature,
                    max_temperature,
                    average_temperature,
                    inference_time_ms,
                    model_status
                FROM predictions
                ORDER BY id DESC
                LIMIT ? OFFSET ?;
                """,
                (safe_limit, safe_offset),
            ).fetchall()

        return {
            "items": [dict(r) for r in rows],
            "total": total,
            "limit": safe_limit,
            "offset": safe_offset,
        }

    def get_statistics(self) -> dict[str, Any]:
        """Compute total predictions, wet/dry counts, and percentages."""
        with self._db.connection() as conn:
            agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_predictions,
                    COALESCE(SUM(CASE WHEN predicted_class = 'WET' THEN 1 ELSE 0 END), 0) AS wet_count,
                    COALESCE(SUM(CASE WHEN predicted_class = 'DRY' THEN 1 ELSE 0 END), 0) AS dry_count
                FROM predictions;
                """
            ).fetchone()

        total = int(agg["total_predictions"]) if agg is not None else 0
        wet_count = int(agg["wet_count"]) if agg is not None else 0
        dry_count = int(agg["dry_count"]) if agg is not None else 0

        wet_pct = round((wet_count / total) * 100.0, 2) if total > 0 else 0.0
        dry_pct = round((dry_count / total) * 100.0, 2) if total > 0 else 0.0

        return {
            "total_predictions": total,
            "wet_count": wet_count,
            "dry_count": dry_count,
            "wet_percentage": wet_pct,
            "dry_percentage": dry_pct,
        }

    def get_chart_data(self, limit: int = config.CHART_HISTORY_LIMIT) -> dict[str, Any]:
        """Fetch chronological historical data formatted for Chart.js visualizations."""
        safe_limit = max(1, min(int(limit), config.HISTORY_MAX_LIMIT))

        with self._db.connection() as conn:
            rows = conn.execute(
                """
                SELECT
                    id,
                    timestamp,
                    predicted_class,
                    confidence,
                    min_temperature,
                    max_temperature,
                    average_temperature,
                    inference_time_ms
                FROM (
                    SELECT *
                    FROM predictions
                    ORDER BY id DESC
                    LIMIT ?
                )
                ORDER BY id ASC;
                """,
                (safe_limit,),
            ).fetchall()

        stats = self.get_statistics()
        timeline = [dict(r) for r in rows]

        return {
            "distribution": {
                "wet": stats["wet_count"],
                "dry": stats["dry_count"],
            },
            "timeline": timeline,
        }

    def clear_history(self) -> int:
        """Delete all stored prediction history rows and return deleted count."""
        with self._db.connection() as conn:
            cursor = conn.execute("DELETE FROM predictions;")
            return int(cursor.rowcount)
