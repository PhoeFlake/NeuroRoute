"""Automated tests for NeuroRoute adaptive routing, escalation, tools, RAG, and benchmarks."""

from __future__ import annotations

import base64
import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app


@pytest.fixture(autouse=True)
def _force_sim_for_deterministic_tests():
    prev = settings.force_simulation
    settings.force_simulation = True
    yield
    settings.force_simulation = prev


client = TestClient(app)


def test_health_and_presets():
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert len(body["models"]) >= 5
    assert body["rag_stats"]["document_count"] >= 6

    presets = client.get("/api/presets").json()["presets"]
    assert len(presets) >= 5


def test_easy_query_routes_to_small_without_escalation():
    res = client.post(
        "/api/infer",
        json={"query": "What is the capital of Japan?", "mode": "adaptive"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["complexity"]["estimated_tier"] == "small"
    assert data["complexity"]["needs_rag"] is False
    assert data["complexity"]["needs_tool"] is False
    assert data["metrics"]["escalations_triggered"] == 0
    assert data["confidence"]["passed"] is True
    assert "tokyo" in data["answer"].lower()
    assert data["metrics"]["cost_savings_pct"] > 50.0


def test_rag_and_tool_parallel_execution():
    res = client.post(
        "/api/infer",
        json={
            "query": "According to our Enterprise Cloud SLA policy, what service credit applies when Tier-1 uptime drops to 98.2% on a $48,000 invoice?",
            "mode": "adaptive",
        },
    )
    assert res.status_code == 200
    data = res.json()
    node_ids = [n["id"] for n in data["nodes"]]
    assert "rag_retriever" in node_ids
    assert "tool_executor" in node_ids
    assert len(data["rag_chunks"]) >= 1
    assert len(data["tool_results"]) >= 1
    assert "$12,000.00" in data["tool_results"][0]["result"]


def test_compound_interest_tool_accuracy():
    res = client.post(
        "/api/infer",
        json={
            "query": "Calculate compound interest on $48,500 at 7.35% compounded monthly for 9 years and compare to simple interest.",
            "mode": "adaptive",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["complexity"]["needs_tool"] is True
    assert len(data["tool_results"]) == 1
    assert "93,788" in data["tool_results"][0]["result"]


def test_auto_escalation_on_cognitive_trap():
    res = client.post(
        "/api/infer",
        json={
            "query": "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?",
            "mode": "adaptive",
            "force_escalation_demo": True,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["complexity"]["estimated_tier"] == "small"
    assert data["metrics"]["escalations_triggered"] >= 1
    assert any(n["is_escalation"] for n in data["nodes"])
    assert any(e["is_escalation"] for e in data["edges"])
    assert data["verification"] is not None
    assert "0.05" in data["answer"]


def test_high_risk_clinical_triggers_rag_large_and_verifier():
    res = client.post(
        "/api/infer",
        json={
            "query": "Evaluate the clinical drug interaction risk between Warfarin and Ibuprofen for a 72-year-old patient with CKD Stage 3 and propose mandatory clinical escalation safeguards.",
            "mode": "adaptive",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["complexity"]["risk_level"] == "high"
    assert data["complexity"]["needs_verification"] is True
    assert data["verification"] is not None
    assert data["verification"]["verdict"] == "verified"
    assert len(data["rag_chunks"]) >= 1


def test_multimodal_vision_and_audio_routing():
    dummy_b64 = base64.b64encode(b"fake-media-payload-bytes" * 40).decode()
    res = client.post(
        "/api/infer",
        json={
            "query": "Analyze this architecture diagram",
            "mode": "adaptive",
            "image_base64": dummy_b64,
            "audio_base64": dummy_b64,
        },
    )
    assert res.status_code == 200
    data = res.json()
    node_ids = [n["id"] for n in data["nodes"]]
    assert "audio_stt" in node_ids
    assert "vision_encoder" in node_ids


def test_rag_crud_and_policy_feedback():
    create = client.post(
        "/api/rag/documents",
        json={
            "title": "Project Orion Custom Spec",
            "category": "Custom",
            "content": "Project Orion uses a quantum-resistant Kyber-1024 handshake with a 25ms p99 budget.",
        },
    )
    assert create.status_code == 200
    doc_id = create.json()["doc_id"]

    search = client.get("/api/rag/search", params={"q": "Kyber-1024 handshake budget"})
    assert search.status_code == 200
    assert len(search.json()["results"]) >= 1
    assert "Orion" in search.json()["results"][0]["title"]

    delete = client.delete(f"/api/rag/documents/{doc_id}")
    assert delete.status_code == 200

    # Test feedback & policy optimization
    run = client.post("/api/infer", json={"query": "What is the capital of France?"}).json()
    fb = client.post("/api/feedback", json={"run_id": run["run_id"], "helpful": True})
    assert fb.status_code == 200
    opt = client.post("/api/policy/optimize")
    assert opt.status_code == 200


def test_benchmark_suite_shows_measurable_improvement():
    res = client.post("/api/benchmark/run")
    assert res.status_code == 200
    bench = res.json()
    assert bench["total_cases"] == 12
    assert bench["latency_reduction_vs_large_pct"] > 35.0
    assert bench["cost_reduction_vs_large_pct"] > 35.0
    assert bench["adaptive_accuracy_pct"] > bench["fixed_small_accuracy_pct"]
    assert bench["escalation_rate_pct"] > 0.0
