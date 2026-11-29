"""Tests for SQLite database initialization, insertion, statistics, charts, and clearing."""

from __future__ import annotations

from pathlib import Path

import pytest

from database.db import DatabaseManager
from database.predictions import PredictionRepository


def test_database_insert_statistics_charts_and_clear(tmp_path: Path) -> None:
    db_path = tmp_path / "predictions.db"
    db = DatabaseManager(db_path)
    db.initialize()
    repo = PredictionRepository(db)

    assert repo.get_statistics() == {
        "total_predictions": 0,
        "wet_count": 0,
        "dry_count": 0,
        "wet_percentage": 0.0,
        "dry_percentage": 0.0,
    }

    r1 = repo.insert_prediction(
        timestamp="2026-11-29T10:00:00+00:00",
        predicted_class="WET",
        confidence=91.5,
        min_temperature=24.1,
        max_temperature=29.5,
        average_temperature=26.3,
        inference_time_ms=1.42,
        model_status="READY",
    )
    r2 = repo.insert_prediction(
        timestamp="2026-11-29T10:00:02+00:00",
        predicted_class="DRY",
        confidence=None,
        min_temperature=26.0,
        max_temperature=32.1,
        average_temperature=28.8,
        inference_time_ms=1.15,
        model_status="READY",
    )
    assert r1["id"] == 1
    assert r2["id"] == 2
    assert r2["confidence"] is None

    stats = repo.get_statistics()
    assert stats["total_predictions"] == 2
    assert stats["wet_count"] == 1
    assert stats["dry_count"] == 1
    assert stats["wet_percentage"] == 50.0
    assert stats["dry_percentage"] == 50.0

    history = repo.get_recent_predictions(limit=10, offset=0)
    assert history["total"] == 2
    assert [item["id"] for item in history["items"]] == [2, 1]  # newest first

    charts = repo.get_chart_data(limit=10)
    assert charts["distribution"] == {"wet": 1, "dry": 1}
    assert [item["id"] for item in charts["timeline"]] == [1, 2]  # chronological

    deleted = repo.clear_history()
    assert deleted == 2
    assert repo.get_statistics()["total_predictions"] == 0


def test_database_rejects_non_genuine_class(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "predictions.db")
    db.initialize()
    repo = PredictionRepository(db)

    with pytest.raises(ValueError, match="non-genuine"):
        repo.insert_prediction(
            timestamp="2026-11-29T10:00:00+00:00",
            predicted_class="WAITING",
            confidence=None,
            min_temperature=25.0,
            max_temperature=30.0,
            average_temperature=27.0,
            inference_time_ms=0.0,
            model_status="NOT_INSTALLED",
        )
