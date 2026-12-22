"""Local SQLite persistence store for IDHP sessions, prompt specifications, generations, and evaluation feedback."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional


class HistoryStore:
    """Thread-safe SQLite storage for optimization records and empirical ratings."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or (Path(__file__).resolve().parents[1] / "idhp_history.db")
        self._init_db()

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connection() as conn:
            with conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id TEXT,
                        created_at TEXT NOT NULL,
                        original_prompt TEXT NOT NULL,
                        optimized_prompt TEXT NOT NULL,
                        spec_json TEXT,
                        intent TEXT NOT NULL,
                        confidence REAL,
                        routing_source TEXT,
                        has_conflict INTEGER DEFAULT 0,
                        mode TEXT,
                        options_json TEXT,
                        generated_answer TEXT,
                        original_answer TEXT,
                        feedback TEXT,
                        feedback_notes TEXT,
                        corrected_intent TEXT,
                        model_name TEXT
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_history_created ON history (created_at DESC)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_history_intent ON history (intent)")

    def save(
        self,
        original_prompt: str,
        optimized_prompt: str,
        intent: str,
        spec: Optional[Dict[str, Any]] = None,
        confidence: float = 1.0,
        routing_source: str = "deterministic",
        has_conflict: bool = False,
        mode: str = "deterministic IDHP",
        options: Optional[Dict[str, Any]] = None,
        generated_answer: Optional[str] = None,
        original_answer: Optional[str] = None,
        feedback: Optional[str] = None,
        feedback_notes: Optional[str] = None,
        session_id: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> int:
        """Inserts a new optimization/generation record and returns its ID."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connection() as conn:
            with conn:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    INSERT INTO history (
                        session_id, created_at, original_prompt, optimized_prompt,
                        spec_json, intent, confidence, routing_source, has_conflict,
                        mode, options_json, generated_answer, original_answer,
                        feedback, feedback_notes, model_name
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id or "",
                        now,
                        original_prompt,
                        optimized_prompt,
                        json.dumps(spec or {}, ensure_ascii=False),
                        intent,
                        float(confidence),
                        routing_source,
                        1 if has_conflict else 0,
                        mode,
                        json.dumps(options or {}, ensure_ascii=False),
                        generated_answer or "",
                        original_answer or "",
                        feedback or "",
                        feedback_notes or "",
                        model_name or "",
                    ),
                )
                return cursor.lastrowid

    def update_answer(
        self,
        record_id: int,
        generated_answer: str,
        original_answer: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> bool:
        """Updates generation answers for an existing record."""
        with self._connection() as conn:
            with conn:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    UPDATE history
                    SET generated_answer = ?,
                        original_answer = COALESCE(?, original_answer),
                        model_name = COALESCE(?, model_name)
                    WHERE id = ?
                    """,
                    (generated_answer, original_answer, model_name, record_id),
                )
                return cursor.rowcount > 0

    def update_feedback(self, record_id: int, feedback: str, notes: Optional[str] = None) -> bool:
        """Records human evaluation feedback ('idhp_better', 'original_better', 'tie')."""
        with self._connection() as conn:
            with conn:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    UPDATE history
                    SET feedback = ?, feedback_notes = COALESCE(?, feedback_notes)
                    WHERE id = ?
                    """,
                    (feedback, notes, record_id),
                )
                return cursor.rowcount > 0

    def correct_intent(self, record_id: int, corrected_intent: str) -> bool:
        """Saves a user intent correction for continuous training feedback."""
        with self._connection() as conn:
            with conn:
                cursor = conn.cursor()
                cursor.execute(
                    "UPDATE history SET corrected_intent = ? WHERE id = ?",
                    (corrected_intent, record_id),
                )
                return cursor.rowcount > 0

    def get_by_id(self, record_id: int) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM history WHERE id = ?", (record_id,))
            row = cursor.fetchone()
            if not row:
                return None
            return self._row_to_dict(row)

    def list_recent(
        self,
        limit: int = 50,
        offset: int = 0,
        intent: Optional[str] = None,
        search: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Queries recent history with optional filters."""
        query = "SELECT * FROM history"
        params: List[Any] = []
        conditions: List[str] = []

        if intent and intent != "all":
            conditions.append("intent = ?")
            params.append(intent)
        if search:
            conditions.append("(original_prompt LIKE ? OR optimized_prompt LIKE ?)")
            search_param = f"%{search}%"
            params.extend([search_param, search_param])

        if conditions:
            query += " WHERE " + " AND ".join(conditions)

        query += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
        params.extend([max(1, min(limit, 200)), max(0, offset)])

        with self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            return [self._row_to_dict(r) for r in cursor.fetchall()]

    def delete_by_id(self, record_id: int) -> bool:
        with self._connection() as conn:
            with conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM history WHERE id = ?", (record_id,))
                return cursor.rowcount > 0

    def clear_all(self) -> int:
        with self._connection() as conn:
            with conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM history")
                return cursor.rowcount

    def export_all(self) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM history ORDER BY id ASC")
            return [self._row_to_dict(r) for r in cursor.fetchall()]

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        data = dict(row)
        if data.get("spec_json"):
            try:
                data["spec"] = json.loads(data["spec_json"])
            except Exception:
                data["spec"] = {}
        else:
            data["spec"] = {}

        if data.get("options_json"):
            try:
                data["options"] = json.loads(data["options_json"])
            except Exception:
                data["options"] = {}
        else:
            data["options"] = {}

        data["has_conflict"] = bool(data.get("has_conflict", 0))
        return data
