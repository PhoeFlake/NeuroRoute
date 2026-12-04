"""SQLite telemetry persistence & Online Self-Optimizing Routing Policy Engine."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .config import settings
from .schemas import InferenceResponse, PolicyState


class SelfOptimizer:
    """Tracks execution telemetry in SQLite and adapts routing thresholds online."""

    def __init__(self) -> None:
        self.db_path = settings.db_path
        self.frozen: bool = False
        self._init_db()
        self._load_policy()

    def use_isolated_db(self, db_path) -> None:
        """Redirect optimizer storage to an isolated SQLite DB (used by eval harness)."""
        self.db_path = db_path
        self._init_db()
        self._load_policy()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS policy_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    small_to_medium REAL NOT NULL,
                    medium_to_large REAL NOT NULL,
                    rag_similarity REAL NOT NULL,
                    confidence_threshold REAL NOT NULL,
                    adaptation_count INTEGER NOT NULL,
                    last_updated TEXT NOT NULL,
                    adaptation_log TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS inference_runs (
                    run_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    query TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    complexity_score REAL NOT NULL,
                    initial_tier TEXT NOT NULL,
                    escalations INTEGER NOT NULL,
                    confidence REAL NOT NULL,
                    total_latency_ms REAL NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    total_cost_usd REAL NOT NULL,
                    baseline_cost_usd REAL NOT NULL,
                    baseline_latency_ms REAL NOT NULL,
                    stopping_reason TEXT NOT NULL,
                    execution_mode TEXT NOT NULL,
                    helpful INTEGER,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS benchmark_calibration (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    avg_large_cost_usd REAL NOT NULL,
                    avg_large_latency_ms REAL NOT NULL,
                    avg_large_tokens INTEGER NOT NULL,
                    execution_mode TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS planner_runs (
                    run_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    planner_model TEXT NOT NULL,
                    planner_tier TEXT NOT NULL,
                    json_mode_used INTEGER NOT NULL,
                    attempts INTEGER NOT NULL,
                    first_try_valid INTEGER NOT NULL,
                    repaired INTEGER NOT NULL,
                    fell_back INTEGER NOT NULL,
                    subtask_count INTEGER NOT NULL,
                    cost_usd REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    error_reason TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS worker_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    subtask_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    worker_name TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    model_id TEXT,
                    status TEXT NOT NULL,
                    success INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    cost_usd REAL NOT NULL,
                    attempt INTEGER NOT NULL,
                    error_message TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS critic_runs (
                    run_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    triggered INTEGER NOT NULL,
                    trigger_reasons TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    target_subtask_id TEXT,
                    revised_subtask_ran INTEGER NOT NULL,
                    revision_helped INTEGER,
                    critic_model TEXT,
                    critic_tier TEXT NOT NULL,
                    cost_usd REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    retry_cost_usd REAL NOT NULL,
                    retry_latency_ms REAL NOT NULL,
                    critique TEXT
                )
                """
            )
            row = conn.execute("SELECT id FROM policy_state WHERE id = 1").fetchone()
            if not row:
                now = datetime.now(timezone.utc).isoformat()
                conn.execute(
                    """
                    INSERT INTO policy_state (
                        id, small_to_medium, medium_to_large, rag_similarity,
                        confidence_threshold, adaptation_count, last_updated, adaptation_log
                    ) VALUES (1, 0.36, 0.68, 0.16, 0.78, 0, ?, ?)
                    """,
                    (
                        now,
                        json.dumps(
                            [
                                {
                                    "timestamp": now,
                                    "event": "Initialized adaptive policy with balanced SLA/cost priors",
                                    "small_to_medium": 0.36,
                                    "medium_to_large": 0.68,
                                }
                            ]
                        ),
                    ),
                )

    def _load_policy(self) -> None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM policy_state WHERE id = 1").fetchone()
            self.small_to_medium: float = float(row["small_to_medium"])
            self.medium_to_large: float = float(row["medium_to_large"])
            self.rag_similarity: float = float(row["rag_similarity"])
            self.confidence_threshold: float = float(row["confidence_threshold"])
            self.adaptation_count: int = int(row["adaptation_count"])
            self.last_updated: str = str(row["last_updated"])
            self.adaptation_log: List[Dict[str, Any]] = json.loads(row["adaptation_log"])

    def _save_policy(self) -> None:
        if self.frozen:
            return
        self.last_updated = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE policy_state
                SET small_to_medium = ?,
                    medium_to_large = ?,
                    rag_similarity = ?,
                    confidence_threshold = ?,
                    adaptation_count = ?,
                    last_updated = ?,
                    adaptation_log = ?
                WHERE id = 1
                """,
                (
                    round(self.small_to_medium, 3),
                    round(self.medium_to_large, 3),
                    round(self.rag_similarity, 3),
                    round(self.confidence_threshold, 3),
                    self.adaptation_count,
                    self.last_updated,
                    json.dumps(self.adaptation_log[-20:]),
                ),
            )

    def record_run(self, response: InferenceResponse) -> None:
        if self.frozen:
            return
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO inference_runs (
                    run_id, timestamp, query, mode, domain, complexity_score,
                    initial_tier, escalations, confidence, total_latency_ms,
                    total_tokens, total_cost_usd, baseline_cost_usd,
                    baseline_latency_ms, stopping_reason, execution_mode,
                    helpful, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                """,
                (
                    response.run_id,
                    response.timestamp,
                    response.query,
                    response.mode,
                    response.complexity.domain,
                    response.complexity.complexity_score,
                    response.complexity.estimated_tier,
                    response.metrics.escalations_triggered,
                    response.confidence.score,
                    response.metrics.total_latency_ms,
                    response.metrics.total_tokens,
                    response.metrics.total_cost_usd,
                    response.metrics.baseline_large_cost_usd,
                    response.metrics.baseline_large_latency_ms,
                    response.metrics.stopping_reason,
                    response.metrics.execution_mode,
                    response.model_dump_json(),
                ),
            )

        # Online micro-adaptation on adaptive runs
        if response.mode == "adaptive":
            self._online_adapt_from_run(response)

    def _online_adapt_from_run(self, response: InferenceResponse) -> None:
        changed = False
        reason = ""
        # If small tier escalated frequently on moderate complexity, tighten small_to_medium slightly
        if (
            response.complexity.estimated_tier == "small"
            and response.metrics.escalations_triggered > 0
            and response.complexity.complexity_score >= self.small_to_medium - 0.14
        ):
            new_val = max(0.24, round(self.small_to_medium - 0.015, 3))
            if new_val != self.small_to_medium:
                self.small_to_medium = new_val
                changed = True
                reason = (
                    f"Tightened small->medium threshold to {new_val:.3f} after escalation "
                    f"on {response.complexity.domain} query"
                )
        # If medium tier succeeded with very high confidence and low complexity, relax slightly to save cost
        elif (
            response.complexity.estimated_tier == "medium"
            and response.metrics.escalations_triggered == 0
            and response.confidence.score >= 0.91
            and response.complexity.complexity_score <= self.small_to_medium + 0.08
        ):
            new_val = min(0.46, round(self.small_to_medium + 0.01, 3))
            if new_val != self.small_to_medium:
                self.small_to_medium = new_val
                changed = True
                reason = (
                    f"Relaxed small->medium threshold to {new_val:.3f} after high-confidence "
                    f"({response.confidence.score:.2f}) medium execution"
                )

        if changed:
            self.adaptation_count += 1
            self.adaptation_log.append(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "event": reason,
                    "small_to_medium": self.small_to_medium,
                    "medium_to_large": self.medium_to_large,
                }
            )
            self._save_policy()

    def record_feedback(self, run_id: str, helpful: bool, comment: Optional[str] = None) -> PolicyState:
        if self.frozen:
            return self.get_policy_state()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT complexity_score, initial_tier, escalations FROM inference_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            conn.execute(
                "UPDATE inference_runs SET helpful = ? WHERE run_id = ?",
                (1 if helpful else 0, run_id),
            )

        if row:
            initial_tier = row["initial_tier"]
            if not helpful and initial_tier == "small":
                self.small_to_medium = max(0.22, round(self.small_to_medium - 0.025, 3))
                self.confidence_threshold = min(0.88, round(self.confidence_threshold + 0.02, 3))
                event = (
                    f"Negative user feedback on small-tier run {run_id[:8]} -> tightened routing "
                    f"({self.small_to_medium:.3f}) & confidence guard ({self.confidence_threshold:.2f})"
                )
            elif not helpful and initial_tier == "medium":
                self.medium_to_large = max(0.55, round(self.medium_to_large - 0.025, 3))
                event = (
                    f"Negative user feedback on medium-tier run {run_id[:8]} -> lowered large-tier "
                    f"promotion threshold to {self.medium_to_large:.3f}"
                )
            else:
                self.small_to_medium = min(0.45, round(self.small_to_medium + 0.008, 3))
                event = (
                    f"Positive feedback on {initial_tier}-tier run {run_id[:8]} -> reinforced "
                    f"cost-efficient policy ({self.small_to_medium:.3f})"
                )
            if comment:
                event = f"{event} | Note: {comment[:80]}"
            self.adaptation_count += 1
            self.adaptation_log.append(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "event": event,
                    "small_to_medium": self.small_to_medium,
                    "medium_to_large": self.medium_to_large,
                }
            )
            self._save_policy()
        return self.get_policy_state()

    def run_batch_optimization(self) -> PolicyState:
        """Analyze recent telemetry window and rebalance thresholds."""
        if self.frozen:
            return self.get_policy_state()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT escalations, confidence, initial_tier, helpful FROM inference_runs "
                "WHERE mode = 'adaptive' ORDER BY timestamp DESC LIMIT 25"
            ).fetchall()

        if rows_len := len(rows):
            esc_rate = sum(1 for r in rows if r["escalations"] > 0) / rows_len
            avg_conf = sum(float(r["confidence"]) for r in rows) / rows_len
            if esc_rate > 0.30:
                self.small_to_medium = max(0.24, round(self.small_to_medium - 0.03, 3))
                event = (
                    "Too many recent questions had to retry, so NeuroRoute now sends slightly more "
                    "questions straight to the Balanced model."
                )
            elif esc_rate < 0.08 and avg_conf > 0.86:
                self.small_to_medium = min(0.46, round(self.small_to_medium + 0.02, 3))
                event = (
                    "Recent answers looked steady with very few retries, so NeuroRoute now lets "
                    "more questions use the Fast model first."
                )
            else:
                event = (
                    "Checked recent questions and kept the current routing rules because speed "
                    "and retries are well balanced."
                )
        else:
            event = "No recent questions yet, so routing rules stayed at their current settings."

        self.adaptation_count += 1
        self.adaptation_log.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "event": event,
                "small_to_medium": self.small_to_medium,
                "medium_to_large": self.medium_to_large,
            }
        )
        self._save_policy()
        return self.get_policy_state()

    def reset_policy(self) -> PolicyState:
        self.small_to_medium = 0.36
        self.medium_to_large = 0.68
        self.rag_similarity = 0.16
        self.confidence_threshold = 0.78
        self.adaptation_count += 1
        self.adaptation_log.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "event": "Policy reset to default balanced priors",
                "small_to_medium": 0.36,
                "medium_to_large": 0.68,
            }
        )
        self._save_policy()
        return self.get_policy_state()

    def record_benchmark_calibration(
        self,
        avg_large_cost_usd: float,
        avg_large_latency_ms: float,
        avg_large_tokens: int,
        execution_mode: str,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO benchmark_calibration (
                    id, avg_large_cost_usd, avg_large_latency_ms,
                    avg_large_tokens, execution_mode, updated_at
                ) VALUES (1, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    avg_large_cost_usd = excluded.avg_large_cost_usd,
                    avg_large_latency_ms = excluded.avg_large_latency_ms,
                    avg_large_tokens = excluded.avg_large_tokens,
                    execution_mode = excluded.execution_mode,
                    updated_at = excluded.updated_at
                """,
                (
                    round(avg_large_cost_usd, 6),
                    round(avg_large_latency_ms, 1),
                    int(avg_large_tokens),
                    execution_mode,
                    now,
                ),
            )

    def get_calibrated_large_baseline(self) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT avg_large_cost_usd, avg_large_latency_ms, avg_large_tokens, "
                "execution_mode, updated_at FROM benchmark_calibration WHERE id = 1"
            ).fetchone()
        return dict(row) if row else None

    def clear_history(self) -> Dict[str, Any]:
        with self._connect() as conn:
            conn.execute("DELETE FROM inference_runs")
            conn.execute("DELETE FROM planner_runs")
            conn.execute("DELETE FROM worker_runs")
            conn.execute("DELETE FROM critic_runs")
        self.adaptation_log.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "event": "Cleared saved question history.",
                "small_to_medium": self.small_to_medium,
                "medium_to_large": self.medium_to_large,
            }
        )
        self._save_policy()
        return self.get_telemetry_summary(limit=25)

    def get_policy_state(self, limit: int = 25) -> PolicyState:
        with self._connect() as conn:
            recent = conn.execute(
                """
                SELECT escalations, helpful
                FROM inference_runs
                WHERE mode = 'adaptive'
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        total = len(recent)
        esc = sum(1 for r in recent if int(r["escalations"]) > 0)
        fb_rows = [r for r in recent if r["helpful"] is not None]
        fb_pos = sum(1 for r in fb_rows if int(r["helpful"]) == 1)

        return PolicyState(
            small_to_medium_threshold=self.small_to_medium,
            medium_to_large_threshold=self.medium_to_large,
            rag_similarity_threshold=self.rag_similarity,
            default_confidence_threshold=self.confidence_threshold,
            total_runs_observed=int(total),
            escalation_rate=round(esc / total, 3) if total else 0.0,
            positive_feedback_rate=round(fb_pos / len(fb_rows), 3) if fb_rows else 1.0,
            adaptation_count=self.adaptation_count,
            last_updated=self.last_updated,
            adaptation_log=self.adaptation_log[-12:],
        )

    def get_telemetry_summary(self, limit: int = 25) -> Dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT run_id, timestamp, query, mode, domain, complexity_score,
                       initial_tier, escalations, confidence, total_latency_ms,
                       total_tokens, total_cost_usd, baseline_cost_usd,
                       baseline_latency_ms, stopping_reason, execution_mode, helpful
                FROM inference_runs
                WHERE mode = 'adaptive'
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        total_runs = len(rows)
        total_cost = sum(float(r["total_cost_usd"]) for r in rows)
        baseline_cost = sum(float(r["baseline_cost_usd"]) for r in rows)
        avg_lat = (sum(float(r["total_latency_ms"]) for r in rows) / total_runs) if total_runs else 0.0
        base_lat = (sum(float(r["baseline_latency_ms"]) for r in rows) / total_runs) if total_runs else 0.0
        total_tokens = sum(int(r["total_tokens"]) for r in rows)
        avg_conf = (sum(float(r["confidence"]) for r in rows) / total_runs) if total_runs else 0.0
        escalated_runs = sum(1 for r in rows if int(r["escalations"]) > 0)

        tier_dist: Dict[str, int] = {}
        for r in rows:
            t = str(r["initial_tier"])
            tier_dist[t] = tier_dist.get(t, 0) + 1

        esc_pct = round((escalated_runs / total_runs) * 100.0, 1) if total_runs else 0.0

        return {
            "window_limit": limit,
            "total_adaptive_runs": total_runs,
            "avg_latency_ms": round(avg_lat, 1),
            "avg_baseline_latency_ms": round(base_lat, 1),
            "latency_savings_pct": round(
                max(0.0, (1.0 - avg_lat / base_lat) * 100.0), 1
            )
            if base_lat > 0
            else 0.0,
            "total_cost_usd": round(total_cost, 6),
            "total_baseline_cost_usd": round(baseline_cost, 6),
            "cost_savings_pct": round(
                max(0.0, (1.0 - total_cost / baseline_cost) * 100.0), 1
            )
            if baseline_cost > 0
            else 0.0,
            "total_tokens": total_tokens,
            "avg_confidence": round(avg_conf, 3),
            "escalated_runs": escalated_runs,
            "escalation_rate_pct": esc_pct,
            "tier_distribution": tier_dist,
            "recent_runs": [dict(r) for r in rows],
            "policy": self.get_policy_state(limit=limit).model_dump(),
        }


    def record_planner_run(self, run_id: str, outcome: Any) -> None:
        """Persist planner valid/repair/fallback metrics (skipped when frozen)."""
        if self.frozen:
            return
        now = datetime.now(timezone.utc).isoformat()
        subtask_count = len(outcome.plan.subtasks) if outcome.plan else 0
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO planner_runs (
                    run_id, timestamp, planner_model, planner_tier, json_mode_used,
                    attempts, first_try_valid, repaired, fell_back, subtask_count,
                    cost_usd, latency_ms, prompt_tokens, completion_tokens, error_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    now,
                    outcome.planner_model,
                    outcome.planner_tier,
                    1 if outcome.json_mode_used else 0,
                    int(outcome.attempts),
                    1 if outcome.first_try_valid else 0,
                    1 if outcome.repaired else 0,
                    1 if outcome.fell_back else 0,
                    subtask_count,
                    round(float(outcome.cost_usd), 6),
                    round(float(outcome.latency_ms), 2),
                    int(outcome.prompt_tokens),
                    int(outcome.completion_tokens),
                    outcome.error_reason,
                ),
            )

    def record_worker_run(self, run_id: str, result: Any) -> None:
        """Persist per-worker, per-tier success and cost metrics (skipped when frozen)."""
        if self.frozen:
            return
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO worker_runs (
                    run_id, subtask_id, timestamp, worker_name, tier, model_id,
                    status, success, latency_ms, prompt_tokens, completion_tokens,
                    cost_usd, attempt, error_message
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    result.subtask_id,
                    now,
                    result.worker_name,
                    result.tier,
                    result.model_id,
                    result.status,
                    1 if result.success else 0,
                    round(float(result.latency_ms), 2),
                    int(result.prompt_tokens),
                    int(result.completion_tokens),
                    round(float(result.cost_usd), 6),
                    int(result.attempt),
                    result.error,
                ),
            )

    def record_critic_run(self, run_id: str, outcome: Any) -> None:
        """Persist critic verdict and whether a revision helped (skipped when frozen)."""
        if self.frozen:
            return
        now = datetime.now(timezone.utc).isoformat()
        helped_int = (
            None
            if outcome.revision_helped is None
            else (1 if outcome.revision_helped else 0)
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO critic_runs (
                    run_id, timestamp, triggered, trigger_reasons, verdict,
                    target_subtask_id, revised_subtask_ran, revision_helped,
                    critic_model, critic_tier, cost_usd, latency_ms,
                    retry_cost_usd, retry_latency_ms, critique
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    now,
                    1 if outcome.triggered else 0,
                    json.dumps(list(outcome.trigger_reasons)),
                    outcome.verdict,
                    outcome.target_subtask_id,
                    1 if outcome.revised_subtask_ran else 0,
                    helped_int,
                    outcome.critic_model,
                    outcome.critic_tier,
                    round(float(outcome.cost_usd), 6),
                    round(float(outcome.latency_ms), 2),
                    round(float(outcome.retry_cost_usd), 6),
                    round(float(outcome.retry_latency_ms), 2),
                    outcome.critique,
                ),
            )

    def get_orchestration_telemetry(self, limit: int = 200) -> Dict[str, Any]:
        """Return planner valid/repair/fallback rates, critic verdict stats, and per-worker per-tier cost."""
        with self._connect() as conn:
            p_rows = conn.execute(
                """
                SELECT planner_model, planner_tier, json_mode_used, attempts,
                       first_try_valid, repaired, fell_back, cost_usd, latency_ms
                FROM planner_runs
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            w_rows = conn.execute(
                """
                SELECT worker_name, tier,
                       COUNT(*) AS runs,
                       SUM(success) AS successes,
                       SUM(CASE WHEN success = 0 THEN 1 ELSE 0 END) AS failures,
                       SUM(cost_usd) AS total_cost_usd,
                       AVG(cost_usd) AS avg_cost_usd,
                       AVG(latency_ms) AS avg_latency_ms
                FROM worker_runs
                GROUP BY worker_name, tier
                ORDER BY worker_name ASC, tier ASC
                """
            ).fetchall()
            c_rows = conn.execute(
                """
                SELECT triggered, verdict, revised_subtask_ran, revision_helped,
                       cost_usd, latency_ms, retry_cost_usd
                FROM critic_runs
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        p_total = len(p_rows)
        first_valid = sum(int(r["first_try_valid"]) for r in p_rows)
        repaired = sum(int(r["repaired"]) for r in p_rows)
        fell_back = sum(int(r["fell_back"]) for r in p_rows)
        valid_total = p_total - fell_back
        p_avg_cost = (
            sum(float(r["cost_usd"]) for r in p_rows) / p_total if p_total else 0.0
        )
        p_avg_lat = (
            sum(float(r["latency_ms"]) for r in p_rows) / p_total if p_total else 0.0
        )

        c_total = len(c_rows)
        c_pass = sum(1 for r in c_rows if r["verdict"] == "pass")
        c_revise = sum(1 for r in c_rows if r["verdict"] == "revise_subtask")
        c_flag = sum(1 for r in c_rows if r["verdict"] == "flag_unresolvable")
        c_retried = [r for r in c_rows if int(r["revised_subtask_ran"]) == 1]
        c_helped = sum(1 for r in c_retried if r["revision_helped"] == 1)
        c_total_cost = sum(
            float(r["cost_usd"]) + float(r["retry_cost_usd"]) for r in c_rows
        )
        c_avg_lat = (
            sum(float(r["latency_ms"]) for r in c_rows) / c_total if c_total else 0.0
        )

        per_worker_tier: List[Dict[str, Any]] = []
        for r in w_rows:
            runs = int(r["runs"])
            succ = int(r["successes"] or 0)
            fail = int(r["failures"] or 0)
            per_worker_tier.append(
                {
                    "worker_name": str(r["worker_name"]),
                    "tier": str(r["tier"]),
                    "runs": runs,
                    "successes": succ,
                    "failures": fail,
                    "success_rate": round(succ / runs, 3) if runs else 0.0,
                    "total_cost_usd": round(float(r["total_cost_usd"] or 0.0), 6),
                    "avg_cost_usd": round(float(r["avg_cost_usd"] or 0.0), 6),
                    "avg_latency_ms": round(float(r["avg_latency_ms"] or 0.0), 2),
                }
            )

        return {
            "planner": {
                "total_runs": p_total,
                "first_try_valid_rate": round(first_valid / p_total, 3) if p_total else 0.0,
                "valid_plan_rate": round(valid_total / p_total, 3) if p_total else 0.0,
                "repair_rate": round(repaired / p_total, 3) if p_total else 0.0,
                "fallback_rate": round(fell_back / p_total, 3) if p_total else 0.0,
                "avg_cost_usd": round(p_avg_cost, 6),
                "avg_latency_ms": round(p_avg_lat, 2),
            },
            "critic": {
                "total_triggered": c_total,
                "pass_count": c_pass,
                "revise_count": c_revise,
                "flag_count": c_flag,
                "revisions_ran": len(c_retried),
                "revisions_helped": c_helped,
                "revision_helped_rate": round(c_helped / len(c_retried), 3) if c_retried else 0.0,
                "total_cost_usd": round(c_total_cost, 6),
                "avg_latency_ms": round(c_avg_lat, 2),
            },
            "per_worker_tier": per_worker_tier,
        }


self_optimizer = SelfOptimizer()
