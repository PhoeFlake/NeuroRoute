"""Learned LogisticRegression query complexity router (replaces hand-written scoring weights)."""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import settings

FEATURE_NAMES: Tuple[str, ...] = (
    "word_count_norm",
    "char_len_norm",
    "multi_clause",
    "has_code_syntax",
    "reasoning_keyword_density",
    "risk_score",
    "rag_top_sim",
    "needs_rag",
    "needs_tool",
    "needs_web",
    "has_multimodal",
    "numeric_density",
)

_CODE_SYNTAX_RE = re.compile(r"```|\b(def |class |SELECT |CREATE TABLE|async def)\b")
_REASONING_RE = re.compile(
    r"\b(compare|contrast|trade-?offs?|architect|design a system|evaluate|prove|derive|optimize|"
    r"step[- ]by[- ]step|multi[- ]step|safeguards|failure modes|edge cases|strategy|migration plan|"
    r"algorithm|distributed|consensus|concurrency|asymptotic|kubernetes|microservices)\b",
    re.IGNORECASE,
)
_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")

# Transparent cold-start bootstrap prior covering easy (0) vs harder/multi-step/risky (1) feature vectors.
# Clearly marked `router_source="bootstrap_prior"` until trained on >= 10 real telemetry runs.
_BOOTSTRAP_X: List[List[float]] = [
    # Easy short factual lookups (label = 0: small tier sufficient)
    [0.05, 0.04, 0.0, 0.0, 0.00, 0.0, 0.00, 0.0, 0.0, 0.0, 0.0, 0.00],
    [0.07, 0.06, 0.0, 0.0, 0.00, 0.0, 0.02, 0.0, 0.0, 0.0, 0.0, 0.00],
    [0.08, 0.07, 0.0, 0.0, 0.00, 0.0, 0.03, 0.0, 0.0, 0.0, 0.0, 0.17],
    [0.10, 0.08, 0.0, 0.0, 0.00, 0.0, 0.04, 0.0, 0.0, 0.0, 0.0, 0.00],
    [0.12, 0.10, 0.0, 0.0, 0.00, 0.0, 0.05, 0.0, 0.0, 0.0, 0.0, 0.17],
    [0.06, 0.05, 0.0, 0.0, 0.00, 0.0, 0.01, 0.0, 0.0, 0.0, 0.0, 0.00],
    [0.14, 0.11, 0.0, 0.0, 0.00, 0.0, 0.04, 0.0, 0.0, 1.0, 0.0, 0.00],
    [0.09, 0.07, 0.0, 0.0, 0.00, 0.0, 0.00, 0.0, 1.0, 0.0, 0.0, 0.33],
    [0.11, 0.09, 0.0, 0.0, 0.00, 0.0, 0.06, 0.0, 0.0, 0.0, 0.0, 0.00],
    [0.15, 0.12, 0.0, 0.0, 0.25, 0.0, 0.02, 0.0, 0.0, 0.0, 0.0, 0.00],
    [0.08, 0.06, 0.0, 0.0, 0.00, 0.0, 0.00, 0.0, 0.0, 1.0, 0.0, 0.00],
    [0.13, 0.10, 0.0, 0.0, 0.00, 0.0, 0.05, 0.0, 1.0, 0.0, 0.0, 0.33],
    # Moderate/complex RAG, multi-step reasoning, code, or high-risk queries (label = 1)
    [0.20, 0.18, 0.0, 0.0, 0.25, 0.0, 0.35, 1.0, 0.0, 0.0, 0.0, 0.33],
    [0.22, 0.20, 0.0, 0.0, 0.25, 0.5, 0.40, 1.0, 1.0, 0.0, 0.0, 0.50],
    [0.18, 0.16, 1.0, 0.0, 0.50, 0.0, 0.05, 0.0, 1.0, 0.0, 0.0, 0.67],
    [0.25, 0.24, 1.0, 0.0, 0.50, 0.5, 0.10, 0.0, 0.0, 0.0, 0.0, 0.17],
    [0.30, 0.28, 1.0, 1.0, 0.50, 0.0, 0.05, 0.0, 0.0, 0.0, 0.0, 0.17],
    [0.28, 0.26, 1.0, 0.0, 0.75, 1.0, 0.45, 1.0, 0.0, 0.0, 0.0, 0.33],
    [0.35, 0.35, 1.0, 0.0, 0.75, 1.0, 0.25, 1.0, 0.0, 0.0, 0.0, 0.17],
    [0.24, 0.22, 1.0, 1.0, 0.75, 0.5, 0.00, 0.0, 0.0, 0.0, 0.0, 0.00],
    [0.22, 0.19, 0.0, 0.0, 0.50, 0.5, 0.30, 1.0, 0.0, 0.0, 1.0, 0.17],
    [0.40, 0.42, 1.0, 1.0, 1.00, 1.0, 0.35, 1.0, 1.0, 0.0, 0.0, 0.50],
    [0.26, 0.24, 1.0, 0.0, 0.50, 1.0, 0.10, 0.0, 0.0, 1.0, 0.0, 0.17],
    [0.19, 0.18, 0.0, 0.0, 0.25, 0.5, 0.22, 1.0, 0.0, 0.0, 1.0, 0.00],
]
_BOOTSTRAP_Y: List[int] = [0] * 12 + [1] * 12


def extract_query_features(
    query: str,
    rag_top_sim: float,
    needs_rag: bool,
    needs_tool: bool,
    needs_web: bool,
    risk_level: str,
    has_image: bool = False,
    has_audio: bool = False,
) -> Dict[str, float]:
    """Extract deterministic 12-feature dictionary for the logistic regression router."""
    q = query.strip()
    q_lower = q.lower()
    word_count = len(q.split())
    multi_clause = (
        1.0
        if (q.count("?") >= 2 or q.count(";") >= 1 or len(re.findall(r"\band\b", q_lower)) >= 2)
        else 0.0
    )
    has_code = 1.0 if _CODE_SYNTAX_RE.search(q) else 0.0
    reasoning_hits = len(_REASONING_RE.findall(q))
    risk_num = {"low": 0.0, "medium": 0.5, "high": 1.0}.get(risk_level, 0.0)
    num_tokens = len(_NUM_RE.findall(q))

    return {
        "word_count_norm": round(min(word_count, 120) / 120.0, 4),
        "char_len_norm": round(min(len(q), 800) / 800.0, 4),
        "multi_clause": multi_clause,
        "has_code_syntax": has_code,
        "reasoning_keyword_density": round(min(reasoning_hits, 4) / 4.0, 4),
        "risk_score": risk_num,
        "rag_top_sim": round(max(0.0, min(1.0, float(rag_top_sim))), 4),
        "needs_rag": 1.0 if needs_rag else 0.0,
        "needs_tool": 1.0 if needs_tool else 0.0,
        "needs_web": 1.0 if needs_web else 0.0,
        "has_multimodal": 1.0 if (has_image or has_audio) else 0.0,
        "numeric_density": round(min(num_tokens, 6) / 6.0, 4),
    }


def _vectorize_features(features: Dict[str, float]) -> np.ndarray:
    return np.array([[float(features.get(name, 0.0)) for name in FEATURE_NAMES]], dtype=float)


class LearnedComplexityRouter:
    """Small scikit-learn LogisticRegression router predicting P(small model insufficient | query)."""

    def __init__(self) -> None:
        self._pipeline: Pipeline = self._make_pipeline()
        self.router_source: str = "bootstrap_prior"
        self.n_training_samples: int = len(_BOOTSTRAP_Y)
        self.trained_at: str = datetime.now(timezone.utc).isoformat()
        self._fit_bootstrap()

    @staticmethod
    def _make_pipeline() -> Pipeline:
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.9, max_iter=500, random_state=42)),
            ]
        )

    def _fit_bootstrap(self) -> None:
        X = np.array(_BOOTSTRAP_X, dtype=float)
        y = np.array(_BOOTSTRAP_Y, dtype=int)
        self._pipeline = self._make_pipeline()
        self._pipeline.fit(X, y)
        self.router_source = "bootstrap_prior"
        self.n_training_samples = len(y)
        self.trained_at = datetime.now(timezone.utc).isoformat()

    def predict_complexity(self, features: Dict[str, float]) -> float:
        """Predict probability in [0.05, 0.99] that small tier alone is insufficient."""
        vec = _vectorize_features(features)
        prob = float(self._pipeline.predict_proba(vec)[0][1])
        return round(max(0.05, min(0.99, prob)), 3)

    def fit_from_examples(
        self,
        examples: List[Tuple[Dict[str, float], int]],
        source_label: str = "learned_from_telemetry",
    ) -> Dict[str, Any]:
        """Train LogisticRegression on labeled (features, label) examples (label=1 => small failed/insufficient)."""
        if len(examples) < 10:
            return {
                "trained": False,
                "reason": f"Need at least 10 labeled examples to fit router (got {len(examples)}).",
                **self.status(),
            }
        labels = [int(y) for _, y in examples]
        if len(set(labels)) < 2:
            return {
                "trained": False,
                "reason": "Need both easy (0) and hard (1) labeled examples to fit router.",
                **self.status(),
            }

        X = np.array(
            [[float(feat.get(name, 0.0)) for name in FEATURE_NAMES] for feat, _ in examples],
            dtype=float,
        )
        y = np.array(labels, dtype=int)
        pipe = self._make_pipeline()
        pipe.fit(X, y)
        self._pipeline = pipe
        self.router_source = source_label
        self.n_training_samples = len(y)
        self.trained_at = datetime.now(timezone.utc).isoformat()
        return {"trained": True, **self.status()}

    def train_from_sqlite(self, db_path: Optional[Path] = None) -> Dict[str, Any]:
        """Extract labeled runs from SQLite `inference_runs` and refit the LogisticRegression router."""
        path = db_path or settings.db_path
        if not Path(path).exists():
            return {"trained": False, "reason": "No telemetry database found.", **self.status()}

        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                """
                SELECT query, initial_tier, escalations, confidence, helpful, payload_json
                FROM inference_runs
                WHERE mode IN ('adaptive', 'fixed_small', 'orchestrated_auto')
                ORDER BY timestamp DESC
                LIMIT 500
                """
            ).fetchall()
        finally:
            conn.close()

        examples: List[Tuple[Dict[str, float], int]] = []
        for r in rows:
            try:
                payload = json.loads(r["payload_json"])
            except Exception:
                continue
            comp = payload.get("complexity") or {}
            # Label: 1 if small was insufficient (escalated, marked unhelpful, or routed directly to large/high-risk)
            escalated = int(r["escalations"] or 0) > 0
            helpful = r["helpful"]
            initial_tier = str(r["initial_tier"] or "small")
            confidence = float(r["confidence"] or 0.8)

            if helpful is not None:
                if int(helpful) == 0:
                    label = 1
                else:
                    label = 0 if (initial_tier == "small" and not escalated) else 1
            elif escalated:
                label = 1
            elif initial_tier == "small" and confidence >= 0.80:
                label = 0
            elif initial_tier == "large" or comp.get("risk_level") == "high":
                label = 1
            else:
                continue

            feats = extract_query_features(
                query=str(r["query"]),
                rag_top_sim=float(comp.get("rag_top_similarity", 0.0)),
                needs_rag=bool(comp.get("needs_rag", False)),
                needs_tool=bool(comp.get("needs_tool", False)),
                needs_web=bool(comp.get("needs_web_search", False)),
                risk_level=str(comp.get("risk_level", "low")),
                has_image=bool(comp.get("needs_vision", False)),
                has_audio=bool(comp.get("needs_audio", False)),
            )
            examples.append((feats, label))

        return self.fit_from_examples(examples, source_label="learned_from_telemetry")

    def status(self) -> Dict[str, Any]:
        clf: LogisticRegression = self._pipeline.named_steps["clf"]
        coefs = clf.coef_[0]
        weights = {
            name: round(float(coefs[idx]), 4) for idx, name in enumerate(FEATURE_NAMES)
        }
        return {
            "model_type": "LogisticRegression (StandardScaler + L2)",
            "router_source": self.router_source,
            "n_training_samples": self.n_training_samples,
            "trained_at": self.trained_at,
            "intercept": round(float(clf.intercept_[0]), 4),
            "feature_weights": weights,
        }


learned_router = LearnedComplexityRouter()
