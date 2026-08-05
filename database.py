"""
database.py

SQLite Persistence Layer upgraded to store real-time search results and source metadata.
Includes schema migration logic for smooth upgrades.
"""

import json
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional

DB_NAME = "reports_history.db"


def init_db():
    """Initializes table schema and handles database migrations."""
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                topic TEXT NOT NULL,
                research_data TEXT,
                summary TEXT,
                final_report TEXT,
                critic_score REAL,
                critic_review TEXT,
                search_results TEXT,   -- JSON String
                research_sources TEXT, -- JSON String
                timestamp TEXT NOT NULL
            )
        """
        )

        # Migration check: Add missing columns if upgrading from earlier version
        cursor.execute("PRAGMA table_info(reports)")
        columns = [column[1] for column in cursor.fetchall()]
        if "search_results" not in columns:
            cursor.execute("ALTER TABLE reports ADD COLUMN search_results TEXT")
        if "research_sources" not in columns:
            cursor.execute("ALTER TABLE reports ADD COLUMN research_sources TEXT")
        conn.commit()


def save_report(
    topic: str,
    research_data: str,
    summary: str,
    final_report: str,
    critic_score: float,
    critic_review: Dict[str, Any],
    search_results: Optional[List[Dict[str, str]]] = None,
    research_sources: Optional[List[Dict[str, str]]] = None,
    timestamp: Optional[str] = None,
) -> int:
    """Saves complete research run state to SQLite database."""
    init_db()
    if not timestamp:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    review_json = json.dumps(critic_review) if isinstance(critic_review, dict) else str(critic_review)
    search_json = json.dumps(search_results or [])
    sources_json = json.dumps(research_sources or [])

    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO reports (
                topic, research_data, summary, final_report, critic_score, 
                critic_review, search_results, research_sources, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
            (
                topic,
                research_data,
                summary,
                final_report,
                critic_score,
                review_json,
                search_json,
                sources_json,
                timestamp,
            ),
        )
        conn.commit()
        return cursor.lastrowid


def get_reports() -> List[Dict[str, Any]]:
    """Retrieves all historical reports sorted by newest first."""
    init_db()
    with sqlite3.connect(DB_NAME) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM reports ORDER BY id DESC")
        rows = cursor.fetchall()

        reports = []
        for r in rows:
            try:
                review_data = json.loads(r["critic_review"]) if r["critic_review"] else {}
            except Exception:
                review_data = {"raw": r["critic_review"]}

            try:
                search_res = json.loads(r["search_results"]) if r["search_results"] else []
            except Exception:
                search_res = []

            try:
                sources_res = json.loads(r["research_sources"]) if r["research_sources"] else []
            except Exception:
                sources_res = []

            reports.append(
                {
                    "id": r["id"],
                    "topic": r["topic"],
                    "research_data": r["research_data"],
                    "summary": r["summary"],
                    "final_report": r["final_report"],
                    "critic_score": r["critic_score"],
                    "critic_review": review_data,
                    "search_results": search_res,
                    "research_sources": sources_res,
                    "timestamp": r["timestamp"],
                }
            )
        return reports


def delete_report(report_id: int) -> bool:
    """Deletes a report record by ID."""
    init_db()
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM reports WHERE id = ?", (report_id,))
        conn.commit()
        return cursor.rowcount > 0


def get_analytics() -> Dict[str, Any]:
    """Calculates KPI summary statistics for the dashboard."""
    init_db()
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*), AVG(critic_score) FROM reports")
        count, avg_score = cursor.fetchone()

        cursor.execute("SELECT topic FROM reports ORDER BY id DESC LIMIT 1")
        last_topic_row = cursor.fetchone()
        last_topic = last_topic_row[0] if last_topic_row else "None"

        return {
            "total_reports": count or 0,
            "avg_score": round(avg_score, 1) if avg_score is not None else 0.0,
            "last_topic": last_topic,
        }