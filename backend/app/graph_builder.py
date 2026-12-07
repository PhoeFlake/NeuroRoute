"""Pipeline template builder and step-up escalation graph mutator."""

from __future__ import annotations

from typing import List, Tuple

from .config import settings
from .schemas import ComplexityProfile, DAGEdge, DAGNode, PipelineMode


def build_initial_dag(
    profile: ComplexityProfile,
    mode: PipelineMode = "adaptive",
) -> Tuple[List[DAGNode], List[DAGEdge]]:
    """Build a pipeline graph with fair shared tool access across adaptive, fixed_small, and fixed_large."""
    nodes: List[DAGNode] = []
    edges: List[DAGEdge] = []
    edge_counter = 0

    def add_edge(src: str, dst: str, label: str | None = None, is_esc: bool = False) -> None:
        nonlocal edge_counter
        edge_counter += 1
        edges.append(
            DAGEdge(
                id=f"e-{edge_counter}",
                source=src,
                target=dst,
                label=label,
                is_escalation=is_esc,
            )
        )

    prev_entry = "input_estimator"
    if profile.needs_audio:
        nodes.append(
            DAGNode(
                id="audio_stt",
                label="Whisper V3 Turbo STT",
                node_type="audio",
                model_id=settings.models["audio"].model_id,
                tier="audio",
                stage=0,
                lane=0,
            )
        )
        est_stage = 1
    else:
        est_stage = 0

    nodes.append(
        DAGNode(
            id="input_estimator",
            label="Complexity Estimator" if mode == "adaptive" else f"Fixed Router ({mode})",
            node_type="estimator",
            stage=est_stage,
            lane=0,
        )
    )
    if profile.needs_audio:
        add_edge("audio_stt", "input_estimator", "transcript")

    # Fair tool & web access: fixed_small and fixed_medium get the exact same Calculator and Web RAG when enabled
    if mode in ("fixed_small", "fixed_medium"):
        tier_key = "small" if mode == "fixed_small" else "medium"
        aux_nodes: List[DAGNode] = []
        if mode == "fixed_medium" and profile.needs_rag:
            aux_nodes.append(
                DAGNode(
                    id="rag_retriever",
                    label="Hybrid Vector RAG",
                    node_type="rag",
                    stage=est_stage + 1,
                    lane=len(aux_nodes),
                )
            )
        if profile.needs_web_search:
            aux_nodes.append(
                DAGNode(
                    id="web_search",
                    label="Online Web RAG",
                    node_type="web",
                    stage=est_stage + 1,
                    lane=len(aux_nodes),
                )
            )
        if profile.needs_tool:
            aux_nodes.append(
                DAGNode(
                    id="tool_executor",
                    label=f"Tool: {profile.detected_tool or 'python_sandbox'}",
                    node_type="tool",
                    stage=est_stage + 1,
                    lane=len(aux_nodes),
                )
            )
        for aux in aux_nodes:
            nodes.append(aux)
            add_edge(prev_entry, aux.id, aux.node_type)

        llm_stage = est_stage + (2 if aux_nodes else 1)
        llm_id = "llm_primary"
        nodes.append(
            DAGNode(
                id=llm_id,
                label=settings.models[tier_key].display_name,
                node_type="llm",
                model_id=settings.models[tier_key].model_id,
                tier=tier_key,
                stage=llm_stage,
                lane=0,
            )
        )
        if aux_nodes:
            for aux in aux_nodes:
                add_edge(aux.id, llm_id, "evidence")
        else:
            add_edge(prev_entry, llm_id, mode)

        nodes.append(
            DAGNode(
                id="confidence_check",
                label="Confidence Check",
                node_type="confidence",
                stage=llm_stage + 1,
                lane=0,
            )
        )
        add_edge(llm_id, "confidence_check")
        return nodes, edges

    # Fair tool & web access: fixed_large gets always-on RAG + same Web RAG + same Calculator tool + Large + Verifier
    if mode == "fixed_large":
        aux_stage = est_stage + 1
        aux_nodes = [
            DAGNode(
                id="rag_retriever",
                label="Hybrid Vector RAG",
                node_type="rag",
                stage=aux_stage,
                lane=0,
            )
        ]
        if profile.needs_web_search:
            aux_nodes.append(
                DAGNode(
                    id="web_search",
                    label="Online Web RAG",
                    node_type="web",
                    stage=aux_stage,
                    lane=len(aux_nodes),
                )
            )
        if profile.needs_tool:
            aux_nodes.append(
                DAGNode(
                    id="tool_executor",
                    label=f"Tool: {profile.detected_tool or 'python_sandbox'}",
                    node_type="tool",
                    stage=aux_stage,
                    lane=len(aux_nodes),
                )
            )
        for aux in aux_nodes:
            nodes.append(aux)
            add_edge(prev_entry, aux.id, aux.node_type)

        llm_stage = aux_stage + 1
        nodes.append(
            DAGNode(
                id="llm_primary",
                label=settings.models["large"].display_name,
                node_type="llm",
                model_id=settings.models["large"].model_id,
                tier="large",
                stage=llm_stage,
                lane=0,
            )
        )
        for aux in aux_nodes:
            add_edge(aux.id, "llm_primary", "context")

        if profile.needs_verification:
            nodes.append(
                DAGNode(
                    id="cross_verifier",
                    label=settings.models["verifier"].display_name,
                    node_type="verifier",
                    model_id=settings.models["verifier"].model_id,
                    tier="verifier",
                    stage=llm_stage + 1,
                    lane=0,
                )
            )
            add_edge("llm_primary", "cross_verifier", "verify")

            nodes.append(
                DAGNode(
                    id="confidence_check",
                    label="Confidence Check",
                    node_type="confidence",
                    stage=llm_stage + 2,
                    lane=0,
                )
            )
            add_edge("cross_verifier", "confidence_check")
        else:
            nodes.append(
                DAGNode(
                    id="confidence_check",
                    label="Confidence Check",
                    node_type="confidence",
                    stage=llm_stage + 1,
                    lane=0,
                )
            )
            add_edge("llm_primary", "confidence_check")
        return nodes, edges

    # Adaptive Mode: build context/tool/vision branches only when triggered
    aux_nodes = []
    if profile.needs_vision:
        aux_nodes.append(
            DAGNode(
                id="vision_encoder",
                label=settings.models["vision"].display_name,
                node_type="vision",
                model_id=settings.models["vision"].model_id,
                tier="vision",
                stage=est_stage + 1,
                lane=0,
            )
        )
    if profile.needs_rag:
        aux_nodes.append(
            DAGNode(
                id="rag_retriever",
                label="Hybrid Vector RAG",
                node_type="rag",
                stage=est_stage + 1,
                lane=len(aux_nodes),
            )
        )
    if profile.needs_web_search:
        aux_nodes.append(
            DAGNode(
                id="web_search",
                label="Online Web RAG",
                node_type="web",
                stage=est_stage + 1,
                lane=len(aux_nodes),
            )
        )
    if profile.needs_tool:
        aux_nodes.append(
            DAGNode(
                id="tool_executor",
                label=f"Tool: {profile.detected_tool or 'python_sandbox'}",
                node_type="tool",
                stage=est_stage + 1,
                lane=len(aux_nodes),
            )
        )

    for aux in aux_nodes:
        nodes.append(aux)
        add_edge(prev_entry, aux.id, aux.node_type)

    llm_stage = est_stage + (2 if aux_nodes else 1)
    tier = profile.estimated_tier
    spec = settings.models[tier]
    llm_node = DAGNode(
        id="llm_primary",
        label=spec.display_name,
        node_type="llm",
        model_id=spec.model_id,
        tier=tier,
        stage=llm_stage,
        lane=0,
    )
    nodes.append(llm_node)

    if aux_nodes:
        for aux in aux_nodes:
            add_edge(aux.id, llm_node.id, "evidence")
    else:
        add_edge(prev_entry, llm_node.id, f"route:{tier}")

    next_stage = llm_stage + 1
    prev_before_conf = llm_node.id

    if profile.needs_verification:
        verifier_spec = settings.models["verifier"]
        nodes.append(
            DAGNode(
                id="cross_verifier",
                label=verifier_spec.display_name,
                node_type="verifier",
                model_id=verifier_spec.model_id,
                tier="verifier",
                stage=next_stage,
                lane=0,
            )
        )
        add_edge(llm_node.id, "cross_verifier", "high-risk verify")
        prev_before_conf = "cross_verifier"
        next_stage += 1

    nodes.append(
        DAGNode(
            id="confidence_check",
            label="Confidence Check",
            node_type="confidence",
            stage=next_stage,
            lane=0,
        )
    )
    add_edge(prev_before_conf, "confidence_check", "evaluate")
    return nodes, edges


def append_escalation_nodes(
    nodes: List[DAGNode],
    edges: List[DAGEdge],
    target_tier: str,
    add_verifier: bool,
    step_index: int,
    source_node_id: str = "confidence_check",
) -> Tuple[str, str | None]:
    """Append next-tier escalation node(s) when Confidence Check triggers a retry."""
    max_stage = max(n.stage for n in nodes)
    esc_llm_id = f"llm_escalated_{step_index}"
    spec = settings.models[target_tier]
    nodes.append(
        DAGNode(
            id=esc_llm_id,
            label=f"Escalated: {spec.display_name}",
            node_type="llm",
            model_id=spec.model_id,
            tier=target_tier,
            stage=max_stage + 1,
            lane=0,
            is_escalation=True,
        )
    )
    edges.append(
        DAGEdge(
            id=f"e-esc-{step_index}-llm",
            source=source_node_id,
            target=esc_llm_id,
            label=f"escalate:{target_tier}",
            is_escalation=True,
        )
    )

    verifier_id: str | None = None
    if add_verifier:
        verifier_id = f"verifier_escalated_{step_index}"
        v_spec = settings.models["verifier"]
        nodes.append(
            DAGNode(
                id=verifier_id,
                label=f"Escalated: {v_spec.display_name}",
                node_type="verifier",
                model_id=v_spec.model_id,
                tier="verifier",
                stage=max_stage + 2,
                lane=0,
                is_escalation=True,
            )
        )
        edges.append(
            DAGEdge(
                id=f"e-esc-{step_index}-ver",
                source=esc_llm_id,
                target=verifier_id,
                label="verify escalation",
                is_escalation=True,
            )
        )

    return esc_llm_id, verifier_id
