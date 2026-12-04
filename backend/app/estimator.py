"""Sub-10ms Complexity, Modality, Risk, and Tool Estimator for NeuroRoute."""

from __future__ import annotations

import re
import time
from typing import List, Optional, Tuple

from .rag_store import rag_store
from .schemas import BudgetConfig, ComplexityProfile, RiskLevel
from .tools import detect_tool_type
from .web_search import should_trigger_web_search


HIGH_RISK_PATTERNS = [
    r"\b(warfarin|ibuprofen|dosage|drug interaction|contraindicated|ckd|clinical|patient|diagnosis|triage|prescrib)\b",
    r"\b(compliance|regulatory|legal|hipaa|gdpr|sec filing|audit|liability|fiduciary|malpractice)\b",
    r"\b(zero-trust|vulnerability|exploit|security architecture|incident response|breach)\b",
    r"\b(portfolio allocation|derivatives|tax liability|merger|acquisition|stress test)\b",
]

COMPLEX_REASONING_PATTERNS = [
    r"\b(compare|contrast|trade-?offs?|architect|design a system|evaluate|prove|derive|optimize)\b",
    r"\b(step[- ]by[- ]step|multi[- ]step|safeguards|failure modes|edge cases|strategy|migration plan)\b",
    r"\b(algorithm|distributed|consensus|concurrency|asymptotic|kubernetes|microservices)\b",
]

INTERNAL_KB_HINTS = [
    r"\b(our|company|enterprise|internal|policy|sla|q3|fy2026|handbook|neuroroute|spectocloud|credit schedule)\b",
]

TRICKY_ESCALATION_TRAPS = [
    ("bat", "ball"),
    ("lily", "pond"),
    ("lilies", "pond"),
    ("monty hall", "door"),
]


class ComplexityEstimator:
    """Fast deterministic + semantic-probe estimator that classifies query requirements in <10ms."""

    def estimate(
        self,
        query: str,
        budget: BudgetConfig,
        has_image: bool = False,
        has_audio: bool = False,
        small_to_medium_threshold: float = 0.36,
        medium_to_large_threshold: float = 0.68,
        rag_similarity_threshold: float = 0.16,
        force_escalation_demo: bool = False,
    ) -> ComplexityProfile:
        t0 = time.perf_counter()
        q = query.strip()
        q_lower = q.lower()
        words = q.split()
        word_count = len(words)
        signals: List[str] = []

        # 1. Base structural & lexical complexity
        score = 0.08
        if word_count > 12:
            score += min(0.22, (word_count - 12) * 0.008)
            signals.append(f"Extended prompt ({word_count} words)")
        if q.count("?") >= 2 or q.count(";") >= 1 or len(re.findall(r"\band\b", q_lower)) >= 2:
            score += 0.12
            signals.append("Multi-part compound inquiry")
        if "```" in q or re.search(r"\b(def |class |SELECT |CREATE TABLE|async def)\b", q):
            score += 0.22
            signals.append("Code / technical syntax detected")

        # 2. Reasoning markers
        reasoning_hits = sum(
            1 for pat in COMPLEX_REASONING_PATTERNS if re.search(pat, q_lower)
        )
        if reasoning_hits:
            score += min(0.32, reasoning_hits * 0.14)
            signals.append(f"Deep reasoning keywords ({reasoning_hits} matches)")

        # 3. Risk & Domain Classification
        risk_hits = sum(1 for pat in HIGH_RISK_PATTERNS if re.search(pat, q_lower))
        domain = self._classify_domain(q_lower)
        risk_level: RiskLevel = "low"
        if risk_hits >= 1:
            risk_level = "high" if (risk_hits >= 2 or domain in ("clinical", "security")) else "medium"
            score += 0.30 if risk_level == "high" else 0.16
            signals.append(f"Risk domain detected: {domain} ({risk_level} risk)")

        # 4. Semantic Vector DB probe to decide whether RAG is necessary
        rag_chunks, top_sim, _ = rag_store.search(q, top_k=2, min_similarity=0.05)
        kb_hint = any(re.search(pat, q_lower) for pat in INTERNAL_KB_HINTS)
        needs_rag = False
        if budget.allow_rag and (
            top_sim >= rag_similarity_threshold or (kb_hint and top_sim >= 0.09)
        ):
            needs_rag = True
            score += 0.24
            signals.append(f"Knowledge-base match (cosine={top_sim:.2f})")

        # 5. Tool detection
        detected_tool: Optional[str] = detect_tool_type(q) if budget.allow_tools else None
        needs_tool = detected_tool is not None
        if needs_tool:
            score += 0.14
            signals.append(f"Deterministic tool required: {detected_tool}")

        # 5b. Live Online Web RAG when local documents didn't match
        needs_web_search = bool(
            budget.allow_web_search and should_trigger_web_search(q, needs_rag, needs_tool)
        )
        if needs_web_search:
            score += 0.14
            signals.append("External fact lookup -> Online Web RAG")

        # 6. Multimodal detection
        if has_image:
            score += 0.18
            signals.append("Image payload attached -> Vision encoder")
        if has_audio:
            score += 0.12
            signals.append("Audio payload attached -> Whisper STT")

        # Note: Cognitive traps intentionally look deceptively short/simple so the initial
        # router picks the small tier and demonstrates real-time confidence-based escalation!
        is_trap = force_escalation_demo or any(
            a in q_lower and b in q_lower for a, b in TRICKY_ESCALATION_TRAPS
        )
        if is_trap:
            score = min(score, max(0.18, small_to_medium_threshold - 0.08))
            risk_level = "low"
            signals.append("Deceptively concise prompt -> starts fast-path with confidence guard")

        complexity_score = round(max(0.05, min(0.99, score)), 3)

        # Determine initial model tier using learned optimizer thresholds
        if complexity_score < small_to_medium_threshold and risk_level == "low":
            estimated_tier = "small"
        elif complexity_score < medium_to_large_threshold and risk_level != "high":
            estimated_tier = "medium"
        else:
            estimated_tier = "large"

        needs_verification = bool(
            budget.allow_verification
            and (risk_level == "high" or complexity_score >= 0.78)
            and not is_trap
        )
        if needs_verification:
            signals.append("High-stakes output -> Cross-model verification scheduled")

        # Dynamic token budget allocation proportional to complexity
        if estimated_tier == "small":
            allocated_max_tokens = 256
        elif estimated_tier == "medium":
            allocated_max_tokens = 640
        else:
            allocated_max_tokens = 1024

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if not signals:
            signals.append("Simple direct lookup -> fast small-model path")

        return ComplexityProfile(
            complexity_score=complexity_score,
            risk_level=risk_level,
            domain=domain,
            estimated_tier=estimated_tier,
            needs_rag=needs_rag,
            rag_top_similarity=top_sim,
            needs_web_search=needs_web_search,
            needs_tool=needs_tool,
            detected_tool=detected_tool,
            needs_vision=has_image,
            needs_audio=has_audio,
            needs_verification=needs_verification,
            allocated_max_tokens=allocated_max_tokens,
            reasoning_signals=signals,
            estimator_latency_ms=latency_ms,
        )

    @staticmethod
    def _classify_domain(q_lower: str) -> str:
        if re.search(r"\b(warfarin|ibuprofen|patient|ckd|drug|clinical|medical|symptom|dose)\b", q_lower):
            return "clinical"
        if re.search(r"\b(arr|revenue|margin|interest|invoice|financial|tax|portfolio|cost|cogs)\b", q_lower):
            return "financial"
        if re.search(r"\b(sla|uptime|outage|credit|policy|compliance|gdpr|pii|security)\b", q_lower):
            return "enterprise_ops"
        if re.search(r"\b(python|code|sql|api|architecture|distributed|dag|llm|quantization|model)\b", q_lower):
            return "engineering"
        if re.search(r"\b(calculate|compute|mean|median|percent|equation|solve)\b", q_lower):
            return "quantitative"
        return "general"


complexity_estimator = ComplexityEstimator()
