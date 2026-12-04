"""Phase 3 tests: demo rules removed, learned LogisticRegression router, and SQLite RAG persistence."""

from __future__ import annotations

from pathlib import Path

from app import estimator as estimator_mod
from app.executor import evaluate_confidence
from app.learned_router import LearnedComplexityRouter, extract_query_features
from app.rag_store import HybridVectorStore
from app.schemas import BudgetConfig
from app.tools import detect_tool_type, execute_tools_for_query


def test_demo_specific_rules_are_removed() -> None:
    # 1. TRICKY_ESCALATION_TRAPS no longer exists in estimator
    assert not hasattr(estimator_mod, "TRICKY_ESCALATION_TRAPS")

    # 2. Hardcoded SLA 10%/25%/50% calculator is removed from tools.py
    sla_q = "What service credit applies when SLA uptime drops to 98.2% on a $48,000 invoice?"
    assert detect_tool_type(sla_q) is None
    assert execute_tools_for_query(sla_q) == []

    # General-purpose percentage calculator still works when an explicit percentage is given
    pct_res = execute_tools_for_query("What is 25% of $48,000?")
    assert len(pct_res) == 1
    assert pct_res[0].tool_name == "percentage_calculator"
    assert pct_res[0].result == "12,000.00"

    # 3. No hardcoded riddle answer check in evaluate_confidence
    profile = estimator_mod.complexity_estimator.estimate(
        "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball.",
        BudgetConfig(allow_web_search=False),
    )
    conf = evaluate_confidence(
        query="A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball.",
        answer="The ball costs $0.10 and the bat costs $1.00.",
        tier="small",
        profile=profile,
        rag_chunks=[],
        tool_results=[],
        verification=None,
        threshold=0.78,
        can_escalate=True,
        force_low_once=True,
    )
    assert "cognitive_trap_alert" not in conf.signals


def test_learned_logistic_regression_router_scores_and_retrains() -> None:
    router = LearnedComplexityRouter()
    st = router.status()
    assert "LogisticRegression" in st["model_type"]
    assert st["router_source"] == "bootstrap_prior"
    assert len(st["feature_weights"]) == 12

    easy_feats = extract_query_features(
        query="What is the capital of Japan?",
        rag_top_sim=0.0,
        needs_rag=False,
        needs_tool=False,
        needs_web=False,
        risk_level="low",
    )
    hard_feats = extract_query_features(
        query=(
            "Evaluate the clinical drug interaction risk between Warfarin and Ibuprofen "
            "for a 72-year-old patient with CKD Stage 3 and propose mandatory safeguards."
        ),
        rag_top_sim=0.45,
        needs_rag=True,
        needs_tool=False,
        needs_web=False,
        risk_level="high",
    )
    p_easy = router.predict_complexity(easy_feats)
    p_hard = router.predict_complexity(hard_feats)
    assert p_easy < 0.36
    assert p_hard > 0.68

    # Retrain on 12 labeled examples and confirm source switches to learned_from_telemetry
    examples = [(easy_feats, 0)] * 6 + [(hard_feats, 1)] * 6
    res = router.fit_from_examples(examples, source_label="learned_from_telemetry")
    assert res["trained"] is True
    assert res["router_source"] == "learned_from_telemetry"
    assert res["n_training_samples"] == 12
    assert router.predict_complexity(easy_feats) < router.predict_complexity(hard_feats)


def test_uploaded_rag_documents_persist_in_sqlite_across_restarts(tmp_path: Path) -> None:
    db_file = tmp_path / "rag_persist.db"

    # Instance 1: upload a custom document
    store1 = HybridVectorStore(db_path=db_file)
    doc = store1.add_document(
        title="Custom Incident Runbook",
        category="Operations",
        content="For Sev-1 Redis cluster failovers, promote standby node alpha-7 within 90 seconds.",
    )
    assert doc.doc_id in store1.docs

    # Instance 2 (fresh restart against same SQLite DB): custom doc must still exist and be searchable
    store2 = HybridVectorStore(db_path=db_file)
    assert doc.doc_id in store2.docs
    chunks, top_sim, _ = store2.search("standby node alpha-7 failover", top_k=2, min_similarity=0.05)
    assert len(chunks) >= 1
    assert any(c.doc_id == doc.doc_id for c in chunks)
    assert top_sim > 0.05

    # Deleting removes it from SQLite too
    assert store2.delete_document(doc.doc_id) is True
    store3 = HybridVectorStore(db_path=db_file)
    assert doc.doc_id not in store3.docs
