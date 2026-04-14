"""
core/decision.py
Decision Engine — applies thresholds, cooldowns, and logs to SQLite.
"""

import sqlite3
import logging
import time
import json
import os
from typing import Optional, Callable
from dataclasses import dataclass, asdict

logger = logging.getLogger(__name__)


@dataclass
class DecisionEvent:
    timestamp: float
    text: str
    top_label: str
    top_score: float
    all_scores: dict
    triggered: bool
    reason: str


class DecisionEngine:
    """
    Applies configured thresholds and cooldown logic to intent results.
    Logs every decision to SQLite for analysis and presentation.

    Logic:
        if intent == trigger_label AND score >= threshold AND cooldown_passed:
            fire trigger
        else:
            ignore
    """

    def __init__(
        self,
        trigger_label: str = "assistant command",
        threshold: float = 0.72,
        cooldown_seconds: float = 2.0,
        log_to_db: bool = True,
        db_path: str = "logs/decisions.db",
        on_trigger: Optional[Callable] = None,
    ):
        self.trigger_label = trigger_label
        self.threshold = threshold
        self.cooldown_seconds = cooldown_seconds
        self.log_to_db = log_to_db
        self.db_path = db_path
        self.on_trigger = on_trigger

        self._last_trigger_time: Optional[float] = None
        self._db_conn: Optional[sqlite3.Connection] = None

        if log_to_db:
            self._init_db()

    def _init_db(self):
        """Create the decisions table if it doesn't exist."""
        os.makedirs(os.path.dirname(self.db_path) if os.path.dirname(self.db_path) else ".", exist_ok=True)
        self._db_conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._db_conn.execute("""
            CREATE TABLE IF NOT EXISTS decisions (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp   REAL,
                text        TEXT,
                top_label   TEXT,
                top_score   REAL,
                all_scores  TEXT,
                triggered   INTEGER,
                reason      TEXT
            )
        """)
        self._db_conn.commit()
        logger.info(f"Decision log DB ready at: {self.db_path}")

    def evaluate(self, intent_result: dict) -> DecisionEvent:
        """
        Evaluate an intent result and decide whether to trigger.

        Args:
            intent_result: Output dict from ZeroShotIntentClassifier.classify()

        Returns:
            DecisionEvent with triggered=True/False and reason
        """
        text = intent_result.get("text", "")
        top_label = intent_result.get("top_label", "")
        top_score = intent_result.get("top_score", 0.0)
        all_scores = intent_result.get("scores", {})
        trigger_score = all_scores.get(self.trigger_label, 0.0)

        now = time.time()
        triggered = False
        reason = ""

        if top_label != self.trigger_label:
            reason = f"Label mismatch: '{top_label}' != '{self.trigger_label}'"
        elif trigger_score < self.threshold:
            reason = f"Score too low: {trigger_score:.3f} < {self.threshold}"
        elif self._last_trigger_time and (now - self._last_trigger_time) < self.cooldown_seconds:
            remaining = self.cooldown_seconds - (now - self._last_trigger_time)
            reason = f"Cooldown active: {remaining:.1f}s remaining"
        else:
            triggered = True
            reason = f"Triggered! Score={trigger_score:.3f} >= {self.threshold}"
            self._last_trigger_time = now

        event = DecisionEvent(
            timestamp=now,
            text=text,
            top_label=top_label,
            top_score=top_score,
            all_scores=all_scores,
            triggered=triggered,
            reason=reason,
        )

        if triggered:
            logger.info(f"🔥 TRIGGER FIRED | '{text}' | {reason}")
            if self.on_trigger:
                self.on_trigger(event)
        else:
            logger.debug(f"No trigger | {reason}")

        self._log_decision(event)
        return event

    def _log_decision(self, event: DecisionEvent):
        """Write decision to SQLite."""
        if not self.log_to_db or not self._db_conn:
            return
        try:
            self._db_conn.execute(
                """INSERT INTO decisions
                   (timestamp, text, top_label, top_score, all_scores, triggered, reason)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    event.timestamp,
                    event.text,
                    event.top_label,
                    event.top_score,
                    json.dumps(event.all_scores),
                    int(event.triggered),
                    event.reason,
                ),
            )
            self._db_conn.commit()
        except Exception as e:
            logger.warning(f"DB log failed: {e}")

    def get_recent_decisions(self, limit: int = 50) -> list:
        """Fetch recent decisions from DB for the dashboard."""
        if not self._db_conn:
            return []
        cursor = self._db_conn.execute(
            "SELECT * FROM decisions ORDER BY timestamp DESC LIMIT ?", (limit,)
        )
        cols = [d[0] for d in cursor.description]
        rows = []
        for row in cursor.fetchall():
            d = dict(zip(cols, row))
            d["all_scores"] = json.loads(d["all_scores"])
            rows.append(d)
        return rows

    def close(self):
        if self._db_conn:
            self._db_conn.close()
