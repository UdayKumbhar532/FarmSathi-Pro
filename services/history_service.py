"""
FarmSathi Pro – Shared SQLite Prediction History Service
=========================================================
Persistent, Streamlit-independent SQLite storage for successful Crop Yield and
Crop Price ML predictions.

Features:
  - Automatic database & schema initialization (`CREATE TABLE IF NOT EXISTS`).
  - Strict input validation (never stores failed or malformed predictions).
  - Parameterized SQL queries across all reads and writes.
  - Idempotent `event_key` + time-window deduplication to prevent duplicate rows
    from accidental repeated callbacks or Streamlit reruns.
"""
from __future__ import annotations

import os
import math
import uuid
import sqlite3
import datetime
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional, Tuple

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "data", "prediction_history.db")

VALID_PREDICTION_TYPES = ("Yield", "Price")
MAX_TEXT_FIELD_LEN = 100
MAX_MODEL_NAME_LEN = 120

HISTORY_COLUMNS = [
    "prediction_id",
    "prediction_type",
    "crop",
    "state",
    "district",
    "market",
    "prediction_date",
    "predicted_value",
    "unit",
    "model_name",
    "created_at",
]


class HistoryServiceError(RuntimeError):
    """Raised when persistent prediction history database operations fail."""


def _resolve_db_path(db_path: Optional[str] = None) -> str:
    return os.path.abspath(db_path) if db_path else DEFAULT_DB_PATH


@contextmanager
def _get_connection(db_path: Optional[str] = None) -> Iterator[sqlite3.Connection]:
    resolved = _resolve_db_path(db_path)
    parent = os.path.dirname(resolved)
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(resolved, timeout=10.0)
        conn.row_factory = sqlite3.Row
        yield conn
    except sqlite3.Error as exc:
        raise HistoryServiceError(f"SQLite error accessing history database '{resolved}': {exc}") from exc
    finally:
        if conn is not None:
            conn.close()


def init_history_db(db_path: Optional[str] = None) -> str:
    """Create SQLite database file, table, and indexes if they do not exist."""
    resolved = _resolve_db_path(db_path)
    with _get_connection(resolved) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_id TEXT UNIQUE NOT NULL,
                event_key TEXT UNIQUE,
                prediction_type TEXT NOT NULL CHECK (prediction_type IN ('Yield', 'Price')),
                crop TEXT NOT NULL,
                state TEXT NOT NULL,
                district TEXT NOT NULL,
                market TEXT,
                prediction_date TEXT NOT NULL,
                predicted_value REAL NOT NULL CHECK (predicted_value >= 0),
                unit TEXT NOT NULL,
                model_name TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_predictions_type_created ON predictions (prediction_type, id DESC)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_predictions_created ON predictions (id DESC)"
        )
        conn.commit()
    return resolved


def _validate_prediction_inputs(
    prediction_type: str,
    crop: str,
    state: str,
    district: str,
    market: Optional[str],
    prediction_date: str,
    predicted_value: float,
    unit: str,
    model_name: str,
) -> Tuple[str, str, str, str, Optional[str], str, float, str, str]:
    """Validate and normalize prediction payload before DB write."""
    if not isinstance(prediction_type, str) or prediction_type.strip() not in VALID_PREDICTION_TYPES:
        raise ValueError(
            f"Invalid prediction_type '{prediction_type}'. Must be one of {VALID_PREDICTION_TYPES}."
        )
    clean_type = prediction_type.strip()

    for field_name, raw_val in [("crop", crop), ("state", state), ("district", district), ("unit", unit), ("model_name", model_name)]:
        if not isinstance(raw_val, str) or not raw_val.strip():
            raise ValueError(f"Field '{field_name}' is required and must be a non-empty string.")
        if any(ch in raw_val for ch in ("\x00", "\r", "\n")):
            raise ValueError(f"Field '{field_name}' contains invalid control characters.")
        limit = MAX_MODEL_NAME_LEN if field_name == "model_name" else MAX_TEXT_FIELD_LEN
        if len(raw_val.strip()) > limit:
            raise ValueError(f"Field '{field_name}' exceeds maximum length of {limit} characters.")

    clean_crop = crop.strip()
    clean_state = state.strip()
    clean_district = district.strip()
    clean_unit = unit.strip()
    clean_model = model_name.strip()

    if clean_type == "Price":
        if not isinstance(market, str) or not market.strip():
            raise ValueError("Field 'market' is required for Price predictions.")
        if any(ch in market for ch in ("\x00", "\r", "\n")):
            raise ValueError("Field 'market' contains invalid control characters.")
        if len(market.strip()) > MAX_TEXT_FIELD_LEN:
            raise ValueError(f"Field 'market' exceeds maximum length of {MAX_TEXT_FIELD_LEN} characters.")
        clean_market: Optional[str] = market.strip()
    else:
        if isinstance(market, str) and market.strip():
            if len(market.strip()) > MAX_TEXT_FIELD_LEN:
                raise ValueError(f"Field 'market' exceeds maximum length of {MAX_TEXT_FIELD_LEN} characters.")
            clean_market = market.strip()
        else:
            clean_market = None

    if not isinstance(prediction_date, str) or not prediction_date.strip():
        raise ValueError("Field 'prediction_date' is required in ISO YYYY-MM-DD format.")
    try:
        parsed_date = datetime.date.fromisoformat(prediction_date.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid prediction_date '{prediction_date}'. Expected ISO YYYY-MM-DD.") from exc
    clean_date = parsed_date.isoformat()

    try:
        numeric_val = float(predicted_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid predicted_value '{predicted_value}': must be numeric.") from exc

    if not math.isfinite(numeric_val) or numeric_val < 0:
        raise ValueError(f"Invalid predicted_value '{predicted_value}': must be finite and non-negative.")

    return (
        clean_type,
        clean_crop,
        clean_state,
        clean_district,
        clean_market,
        clean_date,
        round(numeric_val, 4),
        clean_unit,
        clean_model,
    )


def insert_prediction(
    prediction_type: str,
    crop: str,
    state: str,
    district: str,
    prediction_date: str,
    predicted_value: float,
    unit: str,
    model_name: str,
    market: Optional[str] = None,
    event_key: Optional[str] = None,
    dedupe_window_seconds: int = 3,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Validate and persist a successful Yield or Price prediction in SQLite.

    Prevents duplicate rows via:
      1. Optional unique `event_key` (idempotent repeat callback protection).
      2. Short `dedupe_window_seconds` exact-payload guard (default 3 seconds).
    """
    (
        clean_type,
        clean_crop,
        clean_state,
        clean_district,
        clean_market,
        clean_date,
        clean_val,
        clean_unit,
        clean_model,
    ) = _validate_prediction_inputs(
        prediction_type=prediction_type,
        crop=crop,
        state=state,
        district=district,
        market=market,
        prediction_date=prediction_date,
        predicted_value=predicted_value,
        unit=unit,
        model_name=model_name,
    )

    clean_event_key = event_key.strip() if isinstance(event_key, str) and event_key.strip() else None

    init_history_db(db_path)

    with _get_connection(db_path) as conn:
        # 1. Explicit idempotency key check
        if clean_event_key is not None:
            existing = conn.execute(
                "SELECT prediction_id FROM predictions WHERE event_key = ?",
                (clean_event_key,),
            ).fetchone()
            if existing is not None:
                return {
                    "inserted": False,
                    "prediction_id": existing["prediction_id"],
                    "reason": "duplicate_event_key",
                }

        # 2. Rapid identical callback deduplication guard
        now_dt = datetime.datetime.now(datetime.timezone.utc)
        if dedupe_window_seconds > 0:
            cutoff_iso = (now_dt - datetime.timedelta(seconds=dedupe_window_seconds)).isoformat(timespec="seconds")
            recent_dup = conn.execute(
                """
                SELECT prediction_id FROM predictions
                WHERE prediction_type = ?
                  AND crop = ?
                  AND state = ?
                  AND district = ?
                  AND COALESCE(market, '') = COALESCE(?, '')
                  AND prediction_date = ?
                  AND ABS(predicted_value - ?) < 1e-6
                  AND unit = ?
                  AND model_name = ?
                  AND created_at >= ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (
                    clean_type,
                    clean_crop,
                    clean_state,
                    clean_district,
                    clean_market,
                    clean_date,
                    clean_val,
                    clean_unit,
                    clean_model,
                    cutoff_iso,
                ),
            ).fetchone()
            if recent_dup is not None:
                return {
                    "inserted": False,
                    "prediction_id": recent_dup["prediction_id"],
                    "reason": "duplicate_recent_callback",
                }

        prefix = "YLD" if clean_type == "Yield" else "PRC"
        pred_id = f"{prefix}-{now_dt.strftime('%Y%m%d')}-{uuid.uuid4().hex[:8].upper()}"
        created_at = now_dt.isoformat(timespec="seconds")

        conn.execute(
            """
            INSERT INTO predictions (
                prediction_id, event_key, prediction_type, crop, state, district,
                market, prediction_date, predicted_value, unit, model_name, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                pred_id,
                clean_event_key,
                clean_type,
                clean_crop,
                clean_state,
                clean_district,
                clean_market,
                clean_date,
                clean_val,
                clean_unit,
                clean_model,
                created_at,
            ),
        )
        conn.commit()

    return {
        "inserted": True,
        "prediction_id": pred_id,
        "created_at": created_at,
        "reason": "inserted",
    }


def _rows_to_dataframe(rows: list[sqlite3.Row]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    return pd.DataFrame([dict(r) for r in rows], columns=HISTORY_COLUMNS)


def get_all_predictions(db_path: Optional[str] = None) -> pd.DataFrame:
    """Retrieve all persisted prediction records ordered newest first."""
    init_history_db(db_path)
    with _get_connection(db_path) as conn:
        rows = conn.execute(
            f"SELECT {', '.join(HISTORY_COLUMNS)} FROM predictions ORDER BY id DESC"
        ).fetchall()
    return _rows_to_dataframe(rows)


def get_predictions_by_type(prediction_type: str, db_path: Optional[str] = None) -> pd.DataFrame:
    """Retrieve all persisted prediction records filtered by prediction type ('Yield' or 'Price')."""
    if not isinstance(prediction_type, str) or prediction_type.strip() not in VALID_PREDICTION_TYPES:
        raise ValueError(
            f"Invalid prediction_type '{prediction_type}'. Must be one of {VALID_PREDICTION_TYPES}."
        )
    clean_type = prediction_type.strip()
    init_history_db(db_path)
    with _get_connection(db_path) as conn:
        rows = conn.execute(
            f"SELECT {', '.join(HISTORY_COLUMNS)} FROM predictions WHERE prediction_type = ? ORDER BY id DESC",
            (clean_type,),
        ).fetchall()
    return _rows_to_dataframe(rows)


def get_recent_predictions(
    limit: int = 5,
    prediction_type: Optional[str] = None,
    db_path: Optional[str] = None,
) -> pd.DataFrame:
    """Retrieve the N most recent prediction records, optionally filtered by type."""
    if not isinstance(limit, int) or limit <= 0:
        raise ValueError(f"Invalid limit '{limit}': must be a positive integer.")

    init_history_db(db_path)
    with _get_connection(db_path) as conn:
        if prediction_type is not None:
            if not isinstance(prediction_type, str) or prediction_type.strip() not in VALID_PREDICTION_TYPES:
                raise ValueError(
                    f"Invalid prediction_type '{prediction_type}'. Must be one of {VALID_PREDICTION_TYPES}."
                )
            rows = conn.execute(
                f"SELECT {', '.join(HISTORY_COLUMNS)} FROM predictions WHERE prediction_type = ? ORDER BY id DESC LIMIT ?",
                (prediction_type.strip(), limit),
            ).fetchall()
        else:
            rows = conn.execute(
                f"SELECT {', '.join(HISTORY_COLUMNS)} FROM predictions ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
    return _rows_to_dataframe(rows)


def get_prediction_counts(db_path: Optional[str] = None) -> Dict[str, int]:
    """Return exact counts of total, Yield, and Price user predictions stored in SQLite."""
    init_history_db(db_path)
    with _get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_count,
                COALESCE(SUM(CASE WHEN prediction_type = 'Yield' THEN 1 ELSE 0 END), 0) AS yield_count,
                COALESCE(SUM(CASE WHEN prediction_type = 'Price' THEN 1 ELSE 0 END), 0) AS price_count
            FROM predictions
            """
        ).fetchone()
    return {
        "total": int(row["total_count"]),
        "yield": int(row["yield_count"]),
        "price": int(row["price_count"]),
    }


def get_history_db_revision(db_path: Optional[str] = None) -> Tuple[int, int]:
    """Return lightweight (row_count, max_id) token so caches auto-invalidate on writes."""
    init_history_db(db_path)
    with _get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS cnt, COALESCE(MAX(id), 0) AS max_id FROM predictions"
        ).fetchone()
    return (int(row["cnt"]), int(row["max_id"]))


def clear_predictions(db_path: Optional[str] = None) -> int:
    """Delete all stored prediction rows from SQLite and return deleted row count."""
    init_history_db(db_path)
    with _get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM predictions")
        conn.commit()
        return int(cur.rowcount if cur.rowcount is not None else 0)
