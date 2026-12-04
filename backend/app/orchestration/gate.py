"""Router-bypass gate so simple single-step queries skip orchestration with 0 extra calls."""

from __future__ import annotations

import re
from typing import Tuple

from ..schemas import ComplexityProfile

_MULTI_PART_RE = re.compile(
    r"\b(compare|contrast|trade-?offs?|step[- ]by[- ]step|multi[- ]step|safeguards|"
    r"and also|and then|and calculate|and compare|and propose|and explain|migration plan)\b",
    re.IGNORECASE,
)


def should_orchestrate(
    query: str,
    profile: ComplexityProfile,
    mode: str,
    small_to_medium_threshold: float = 0.36,
) -> Tuple[bool, str]:
    """Decide whether to invoke the orchestration planner or bypass straight to adaptive."""
    if mode == "orchestrated_forced":
        return True, "Forced orchestration mode enabled."
    if mode != "orchestrated_auto":
        return False, f"Pipeline mode '{mode}' does not invoke orchestration."

    q = query.strip()
    capability_count = (
        int(profile.needs_rag)
        + int(profile.needs_tool)
        + int(profile.needs_web_search)
    )
    is_multi_part = (
        q.count("?") >= 2
        or q.count(";") >= 1
        or bool(_MULTI_PART_RE.search(q))
        or len(re.findall(r"\band\b", q.lower())) >= 2
    )

    if capability_count >= 2:
        return True, "Multiple tools or evidence sources required -> delegating to workers."

    if profile.risk_level == "high" and (capability_count >= 1 or profile.complexity_score >= 0.65):
        return True, "High-risk multi-factor query -> delegating to structured workers."

    if profile.complexity_score >= max(0.55, small_to_medium_threshold + 0.15) and is_multi_part:
        return True, "Complex multi-part query -> decomposing into subtasks."

    return False, "Simple single-step question bypassed orchestration (0 planner calls)."
