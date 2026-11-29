"""SQLite database connection management and schema initialization."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
import threading
from typing import Iterator

import config


class DatabaseManager:
    """Thread-safe SQLite manager with automatic schema creation."""

    def __init__(self, db_path: Path | str = config.DB_PATH) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.RLock()

    def initialize(self) -> None:
        """Create parent directory, enable WAL mode, and initialize schema."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    predicted_class TEXT NOT NULL,
                    confidence REAL,
                    min_temperature REAL NOT NULL,
                    max_temperature REAL NOT NULL,
                    average_temperature REAL NOT NULL,
                    inference_time_ms REAL NOT NULL,
                    model_status TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_predictions_timestamp
                ON predictions (timestamp);
                """
            )

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a thread-locked SQLite connection with row dictionary access."""
        with self._lock:
            conn = sqlite3.connect(
                str(self.db_path),
                timeout=10.0,
                check_same_thread=False,
            )
            conn.row_factory = sqlite3.Row
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
