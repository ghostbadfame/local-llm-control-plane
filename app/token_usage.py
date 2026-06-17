from contextlib import closing
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class TokenUsageStore:
    def __init__(self, db_path: str) -> None:
        self._db_path = Path(db_path)
        self._schema_path = Path(__file__).resolve().parent.parent / "db" / "schema.sql"

    def initialize(self) -> None:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        schema = self._schema_path.read_text(encoding="utf-8")
        with closing(self._connect()) as connection:
            connection.executescript(schema)

    def log_request(
        self,
        user_id: str,
        model_used: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: int,
    ) -> None:
        with closing(self._connect()) as connection:
            connection.execute(
                """
                INSERT INTO token_usage_logs (
                    timestamp,
                    user_id,
                    model_used,
                    input_tokens,
                    output_tokens,
                    latency_ms
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now(UTC).isoformat(),
                    user_id,
                    model_used,
                    input_tokens,
                    output_tokens,
                    latency_ms,
                ),
            )
            connection.commit()

    def get_usage_report(self, user_id: str) -> dict[str, Any]:
        day = datetime.now(UTC).date().isoformat()
        with closing(self._connect()) as connection:
            daily = self._fetch_usage_summary(
                connection,
                """
                SELECT
                    COUNT(*) AS requests_count,
                    COALESCE(SUM(input_tokens), 0) AS input_tokens,
                    COALESCE(SUM(output_tokens), 0) AS output_tokens,
                    COALESCE(SUM(input_tokens + output_tokens), 0) AS total_tokens,
                    COALESCE(AVG(latency_ms), 0) AS average_latency_ms
                FROM token_usage_logs
                WHERE user_id = ? AND DATE(timestamp) = ?
                """,
                (user_id, day),
            )
            total = self._fetch_usage_summary(
                connection,
                """
                SELECT
                    COUNT(*) AS requests_count,
                    COALESCE(SUM(input_tokens), 0) AS input_tokens,
                    COALESCE(SUM(output_tokens), 0) AS output_tokens,
                    COALESCE(SUM(input_tokens + output_tokens), 0) AS total_tokens,
                    COALESCE(AVG(latency_ms), 0) AS average_latency_ms
                FROM token_usage_logs
                WHERE user_id = ?
                """,
                (user_id,),
            )

        return {
            "user_id": user_id,
            "day": day,
            "daily": daily,
            "total": total,
        }

    def _fetch_usage_summary(
        self,
        connection: sqlite3.Connection,
        query: str,
        parameters: tuple[Any, ...],
    ) -> dict[str, int | float]:
        row = connection.execute(query, parameters).fetchone()
        if row is None:
            return {
                "requests_count": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "average_latency_ms": 0.0,
            }

        return {
            "requests_count": int(row["requests_count"]),
            "input_tokens": int(row["input_tokens"]),
            "output_tokens": int(row["output_tokens"]),
            "total_tokens": int(row["total_tokens"]),
            "average_latency_ms": round(float(row["average_latency_ms"]), 2),
        }

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self._db_path)
        connection.row_factory = sqlite3.Row
        return connection
