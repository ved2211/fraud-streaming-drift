"""SQLite alert storage with severity, deduplication, and cooldown."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path


class AlertStore:
    """Persist and deduplicate drift alerts in SQLite."""

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.database_path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    type TEXT NOT NULL,
                    feature TEXT NOT NULL,
                    value REAL NOT NULL,
                    threshold REAL NOT NULL,
                    severity TEXT NOT NULL,
                    suggested_action TEXT NOT NULL,
                    UNIQUE(timestamp, type, feature, severity)
                )
                """
            )

    def add(
        self,
        alert_type: str,
        feature: str,
        value: float,
        threshold: float,
        severity: str,
        suggested_action: str,
        cooldown_seconds: int = 3600,
    ) -> bool:
        """Insert unless the same alert was recorded inside its cooldown."""

        with sqlite3.connect(self.database_path) as connection:
            row = connection.execute(
                """
                SELECT timestamp FROM alerts
                WHERE type=? AND feature=? AND severity=?
                ORDER BY id DESC LIMIT 1
                """,
                (alert_type, feature, severity),
            ).fetchone()
            if row:
                previous = datetime.fromisoformat(row[0])
                elapsed = (datetime.now(timezone.utc) - previous).total_seconds()
                if elapsed < cooldown_seconds:
                    return False

            timestamp = datetime.now(timezone.utc).isoformat()
            connection.execute(
                """
                INSERT OR IGNORE INTO alerts
                (timestamp, type, feature, value, threshold, severity, suggested_action)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp,
                    alert_type,
                    feature,
                    float(value),
                    float(threshold),
                    severity,
                    suggested_action,
                ),
            )
            return True
