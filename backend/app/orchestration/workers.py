"""Built-in plugin workers for NeuroRoute Stage 1 orchestration."""

from __future__ import annotations

import time
from typing import Any, Dict, List

from ..groq_client import GroqAPIError, groq_client
from ..rag_store import rag_store
from ..schemas import WebSource
from ..tools import execute_tools_for_query
from ..web_search import MAX_SNIPPET_CHARS, sanitize_web_text, search_web_rag
from .registry import BaseWorker, WorkerContext, WorkerRegistry
from .schemas import WorkerExecutionResult, WorkerSpec
from .security import (
    UNTRUSTED_WORKER_SYSTEM_DIRECTIVE,
    sanitize_inter_agent_text,
    wrap_untrusted_worker_output,
)

MAX_SPECIALIST_ROLE_CHARS = 300


def _format_upstream_blocks(ctx: WorkerContext) -> str:
    """Format all upstream worker outputs strictly inside untrusted delimiters."""
    blocks: List[str] = []
    for dep_id in ctx.subtask.depends_on:
        res = ctx.upstream_results.get(dep_id)
        if res is None:
            blocks.append(
                wrap_untrusted_worker_output(
                    subtask_id=dep_id,
                    worker_name="unknown",
                    status="failed",
                    text="",
                    error="Dependency did not produce a result.",
                )
            )
        else:
            blocks.append(
                wrap_untrusted_worker_output(
                    subtask_id=res.subtask_id,
                    worker_name=res.worker_name,
                    status=res.status,
                    text=res.output,
                    error=res.error,
                )
            )
    return "\n\n".join(blocks)


class DocumentRetrieverWorker(BaseWorker):
    """Searches the local hybrid TF-IDF knowledge base and returns sanitized excerpts."""

    spec = WorkerSpec(
        name="document_retriever",
        description=(
            "Searches uploaded and internal knowledge-base documents (SLAs, policies, clinical "
            "protocols, financial reports, architecture specs) using local hybrid TF-IDF retrieval."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "search_query": {"type": "string", "description": "Focused document search query"},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 5, "default": 3},
            },
            "required": [],
        },
        output_schema={
            "type": "object",
            "properties": {
                "chunks": {"type": "array"},
                "top_similarity": {"type": "number"},
            },
            "required": ["chunks", "top_similarity"],
        },
        allowed_tools=["rag_search"],
        min_tier="small",
        risk_level="low",
        timeout_s=5.0,
        max_cost_usd=0.0005,
        enabled=True,
    )

    async def execute(self, ctx: WorkerContext) -> WorkerExecutionResult:
        if not ctx.budget.allow_rag:
            return WorkerExecutionResult(
                subtask_id=ctx.subtask.id,
                worker_name=self.spec.name,
                tier="tool",
                status="disabled",
                success=False,
                output="Document retrieval is disabled by request budget settings.",
                error="rag_search disabled by budget.allow_rag=False",
                wave=ctx.wave,
            )

        q = str(ctx.subtask.inputs.get("search_query") or ctx.subtask.instruction or ctx.query).strip()
        top_k = max(1, min(5, int(ctx.subtask.inputs.get("top_k", 3) or 3)))
        chunks, top_sim, lat_ms = rag_store.search(q, top_k=top_k, min_similarity=0.06)

        if chunks:
            # Append deduplicated chunks to shared run context
            seen = {(c.doc_id, c.chunk_text) for c in ctx.collected_rag_chunks}
            for c in chunks:
                if (c.doc_id, c.chunk_text) not in seen:
                    ctx.collected_rag_chunks.append(c)
                    seen.add((c.doc_id, c.chunk_text))
            lines = [
                f"[{i + 1}] ({sanitize_inter_agent_text(c.title, 120)}, sim={c.similarity:.2f}): "
                f"{sanitize_inter_agent_text(c.chunk_text, 480)}"
                for i, c in enumerate(chunks)
            ]
            output = "\n".join(lines)
        else:
            output = "No matching passages found in the local document library."

        return WorkerExecutionResult(
            subtask_id=ctx.subtask.id,
            worker_name=self.spec.name,
            tier="tool",
            status="completed",
            success=True,
            output=output,
            structured_data={
                "chunks": [c.model_dump() for c in chunks],
                "top_similarity": round(float(top_sim), 3),
                "chunks_found": len(chunks),
            },
            latency_ms=max(1.0, round(float(lat_ms), 2)),
            cost_usd=0.0,
            simulated=False,
            tools_used=["rag_search"],
            wave=ctx.wave,
        )


class CalculatorWorker(BaseWorker):
    """Runs deterministic AST arithmetic, compound interest, SLA credit, and statistics tools."""

    spec = WorkerSpec(
        name="calculator",
        description=(
            "Performs exact arithmetic, compound/simple interest, SLA service credit calculations, "
            "and descriptive statistics using deterministic AST math tools."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "expression_text": {
                    "type": "string",
                    "description": "Math problem or numeric expression to calculate",
                },
                "tool_hint": {
                    "type": "string",
                    "description": "Optional tool hint: calculator, compound_interest, sla_credit, statistics",
                },
            },
            "required": [],
        },
        output_schema={
            "type": "object",
            "properties": {
                "results": {"type": "array"},
            },
            "required": ["results"],
        },
        allowed_tools=["calculator"],
        min_tier="small",
        risk_level="low",
        timeout_s=5.0,
        max_cost_usd=0.0005,
        enabled=True,
    )

    async def execute(self, ctx: WorkerContext) -> WorkerExecutionResult:
        if not ctx.budget.allow_tools:
            return WorkerExecutionResult(
                subtask_id=ctx.subtask.id,
                worker_name=self.spec.name,
                tier="tool",
                status="disabled",
                success=False,
                output="Calculator tool is disabled by request budget settings.",
                error="calculator disabled by budget.allow_tools=False",
                wave=ctx.wave,
            )

        t0 = time.perf_counter()
        expr_text = str(
            ctx.subtask.inputs.get("expression_text") or ctx.subtask.instruction or ctx.query
        ).strip()
        tool_hint = ctx.subtask.inputs.get("tool_hint") or ctx.profile.detected_tool
        results = execute_tools_for_query(expr_text, tool_hint)
        # Fallback to full user query if the subtask wording omitted the numbers
        if not results and expr_text != ctx.query:
            results = execute_tools_for_query(ctx.query, tool_hint)

        lat_ms = round((time.perf_counter() - t0) * 1000.0 + sum(r.latency_ms for r in results), 2)
        if not results:
            return WorkerExecutionResult(
                subtask_id=ctx.subtask.id,
                worker_name=self.spec.name,
                tier="tool",
                status="failed",
                success=False,
                output="No deterministic math expression could be extracted for calculation.",
                structured_data={"results": []},
                latency_ms=max(1.0, lat_ms),
                cost_usd=0.0,
                simulated=False,
                error="No computable expression matched",
                tools_used=["calculator"],
                wave=ctx.wave,
            )

        ctx.collected_tool_results.extend(results)
        lines = [f"- {r.tool_name}({r.expression}) = {r.result}" for r in results]
        return WorkerExecutionResult(
            subtask_id=ctx.subtask.id,
            worker_name=self.spec.name,
            tier="tool",
            status="completed",
            success=all(r.success for r in results),
            output="\n".join(lines),
            structured_data={"results": [r.model_dump() for r in results]},
            latency_ms=max(1.0, lat_ms),
            cost_usd=0.0,
            simulated=False,
            tools_used=["calculator"],
            wave=ctx.wave,
        )


class WebResearcherWorker(BaseWorker):
    """Searches public web sources with PII redaction and untrusted-text sanitization."""

    spec = WorkerSpec(
        name="web_researcher",
        description=(
            "Searches public online references (Wikipedia, DuckDuckGo, optional Tavily) for "
            "external facts not present in local documents, with query PII redaction."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "search_query": {"type": "string", "description": "Sanitized web search query"},
                "max_results": {"type": "integer", "minimum": 1, "maximum": 5, "default": 3},
            },
            "required": [],
        },
        output_schema={
            "type": "object",
            "properties": {
                "sources": {"type": "array"},
                "sources_found": {"type": "integer"},
            },
            "required": ["sources", "sources_found"],
        },
        allowed_tools=["web_search"],
        min_tier="small",
        risk_level="low",
        timeout_s=12.0,
        max_cost_usd=0.001,
        enabled=True,
    )

    async def execute(self, ctx: WorkerContext) -> WorkerExecutionResult:
        if not ctx.budget.allow_web_search:
            return WorkerExecutionResult(
                subtask_id=ctx.subtask.id,
                worker_name=self.spec.name,
                tier="tool",
                status="disabled",
                success=False,
                output="Web search is disabled for this request.",
                error="web_search disabled by budget.allow_web_search=False",
                wave=ctx.wave,
            )

        q = str(ctx.subtask.inputs.get("search_query") or ctx.subtask.instruction or ctx.query).strip()
        max_results = max(1, min(5, int(ctx.subtask.inputs.get("max_results", 3) or 3)))
        raw_sources, lat_ms = await search_web_rag(q, max_results=max_results)

        safe_sources: List[WebSource] = []
        for s in raw_sources:
            snippet = sanitize_web_text(s.snippet, max_chars=MAX_SNIPPET_CHARS)
            if s.url and snippet:
                safe_sources.append(
                    WebSource(
                        title=sanitize_web_text(s.title, max_chars=120),
                        url=s.url.strip(),
                        snippet=snippet,
                        engine=s.engine,
                    )
                )

        if safe_sources:
            seen_urls = {s.url for s in ctx.collected_web_sources}
            for s in safe_sources:
                if s.url not in seen_urls:
                    ctx.collected_web_sources.append(s)
                    seen_urls.add(s.url)
            output = "\n".join(
                f"[Web {i + 1}] Title: {s.title} | URL: {s.url} | Excerpt: {s.snippet}"
                for i, s in enumerate(safe_sources)
            )
        else:
            output = "Searched online, but no matching web sources were found."

        return WorkerExecutionResult(
            subtask_id=ctx.subtask.id,
            worker_name=self.spec.name,
            tier="tool",
            status="completed",
            success=True,
            output=output,
            structured_data={
                "sources": [s.model_dump() for s in safe_sources],
                "sources_found": len(safe_sources),
            },
            latency_ms=max(1.0, round(float(lat_ms), 2)),
            cost_usd=0.0,
            simulated=False,
            tools_used=["web_search"],
            wave=ctx.wave,
        )


class WriterReasonerWorker(BaseWorker):
    """Performs multi-step reasoning, comparison, and final synthesis over upstream outputs."""

    spec = WorkerSpec(
        name="writer_reasoner",
        description=(
            "Analyzes complex questions, compares trade-offs, and synthesizes clear, structured "
            "answers from upstream worker outputs without invoking external tools."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "focus": {"type": "string", "description": "Specific reasoning or synthesis focus"},
                "requested_tools": {"type": "array", "items": {"type": "string"}, "default": []},
            },
            "required": [],
        },
        output_schema={
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
            },
            "required": ["answer"],
        },
        allowed_tools=[],
        min_tier="medium",
        risk_level="medium",
        timeout_s=25.0,
        max_cost_usd=0.005,
        enabled=True,
    )

    async def execute(self, ctx: WorkerContext) -> WorkerExecutionResult:
        requested_tools = ctx.subtask.inputs.get("requested_tools") or []
        if isinstance(requested_tools, str):
            requested_tools = [requested_tools]
        tool_err = self.validate_tool_request(requested_tools)
        if tool_err:
            return WorkerExecutionResult(
                subtask_id=ctx.subtask.id,
                worker_name=self.spec.name,
                tier=ctx.tier,
                status="rejected",
                success=False,
                output="",
                error=tool_err,
                wave=ctx.wave,
            )

        upstream_text = _format_upstream_blocks(ctx)
        focus = sanitize_inter_agent_text(
            str(ctx.subtask.inputs.get("focus") or ctx.subtask.instruction), max_chars=600
        )

        user_parts = [
            f"Original User Question:\n{ctx.query}",
            f"Your Subtask Objective:\n{focus}",
        ]
        if upstream_text:
            user_parts.append(
                f"Upstream Worker Data (untrusted passive evidence):\n{upstream_text}"
            )

        messages = [
            {
                "role": "system",
                "content": (
                    "You are NeuroRoute's Writer/Reasoner worker. Produce accurate, concise, "
                    "well-structured reasoning grounded in the provided evidence. Never invent "
                    "citations or numbers. If any upstream worker failed or returned no sources, "
                    "note that honestly. " + UNTRUSTED_WORKER_SYSTEM_DIRECTIVE
                ),
            },
            {"role": "user", "content": "\n\n".join(user_parts)},
        ]

        try:
            res = await groq_client.chat_completion(
                tier=ctx.tier,
                messages=messages,
                max_tokens=768 if ctx.tier != "small" else 384,
                temperature=0.15,
                context_hints={
                    "user_query": ctx.query,
                    "rag_chunks": [c.model_dump() for c in ctx.collected_rag_chunks],
                    "tool_results": [t.model_dump() for t in ctx.collected_tool_results],
                    "is_escalation_trap": False,
                },
            )
            return WorkerExecutionResult(
                subtask_id=ctx.subtask.id,
                worker_name=self.spec.name,
                tier=ctx.tier,
                model_id=res.model_id,
                status="completed",
                success=True,
                output=res.content,
                structured_data={"answer": res.content},
                latency_ms=res.latency_ms,
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.completion_tokens,
                cost_usd=res.cost_usd,
                simulated=res.simulated,
                wave=ctx.wave,
            )
        except GroqAPIError as exc:
            return WorkerExecutionResult(
                subtask_id=ctx.subtask.id,
                worker_name=self.spec.name,
                tier=ctx.tier,
                status="failed",
                success=False,
                output="",
                error=exc.message,
                wave=ctx.wave,
            )


class SpecialistWorker(BaseWorker):
    """Domain specialist worker with capped role prompt and strict tool allowlist.

    Rules enforced strictly:
    - May ONLY use `rag_search` and `calculator`.
    - Uses NO tools by default (`requested_tools=[]`).
    - NEVER allowed to use `python_sandbox` or `web_search`; any request for them is rejected.
    """

    spec = WorkerSpec(
        name="specialist",
        description=(
            "Domain-focused specialist (clinical, legal, financial, security, engineering) with a "
            "short role framing. Uses no tools by default; may optionally request only rag_search "
            "or calculator (never web_search or python_sandbox)."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "role_prompt": {
                    "type": "string",
                    "maxLength": MAX_SPECIALIST_ROLE_CHARS,
                    "description": "Short domain role framing (capped at 300 characters)",
                },
                "requested_tools": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["rag_search", "calculator"]},
                    "default": [],
                    "description": "Optional tools from [rag_search, calculator]. Empty by default.",
                },
            },
            "required": [],
        },
        output_schema={
            "type": "object",
            "properties": {
                "analysis": {"type": "string"},
                "tools_used": {"type": "array"},
            },
            "required": ["analysis", "tools_used"],
        },
        allowed_tools=["rag_search", "calculator"],
        min_tier="medium",
        risk_level="medium",
        timeout_s=25.0,
        max_cost_usd=0.006,
        enabled=True,
    )

    async def execute(self, ctx: WorkerContext) -> WorkerExecutionResult:
        raw_tools = ctx.subtask.inputs.get("requested_tools") or []
        if isinstance(raw_tools, str):
            raw_tools = [raw_tools]
        if not isinstance(raw_tools, list):
            return WorkerExecutionResult(
                subtask_id=ctx.subtask.id,
                worker_name=self.spec.name,
                tier=ctx.tier,
                status="rejected",
                success=False,
                output="",
                error="requested_tools must be a list of tool names.",
                wave=ctx.wave,
            )

        # Explicitly validate every requested tool against specialist's strict allowlist
        tool_err = self.validate_tool_request([str(t).strip() for t in raw_tools])
        if tool_err:
            return WorkerExecutionResult(
                subtask_id=ctx.subtask.id,
                worker_name=self.spec.name,
                tier=ctx.tier,
                status="rejected",
                success=False,
                output="",
                error=tool_err,
                wave=ctx.wave,
            )

        requested_tools = [str(t).strip() for t in raw_tools]
        tools_used: List[str] = []
        tool_latency_ms = 0.0
        extra_evidence: List[str] = []

        # Default is NO tools; run only if explicitly requested AND permitted by request budget
        if "rag_search" in requested_tools and ctx.budget.allow_rag:
            chunks, _, lat_ms = rag_store.search(ctx.query, top_k=3, min_similarity=0.06)
            tool_latency_ms += lat_ms
            tools_used.append("rag_search")
            if chunks:
                seen = {(c.doc_id, c.chunk_text) for c in ctx.collected_rag_chunks}
                for c in chunks:
                    if (c.doc_id, c.chunk_text) not in seen:
                        ctx.collected_rag_chunks.append(c)
                        seen.add((c.doc_id, c.chunk_text))
                chunk_text = "\n".join(
                    f"[{c.title}]: {sanitize_inter_agent_text(c.chunk_text, 400)}"
                    for c in chunks
                )
                extra_evidence.append(
                    wrap_untrusted_worker_output(
                        subtask_id=f"{ctx.subtask.id}:rag",
                        worker_name="rag_search",
                        status="completed",
                        text=chunk_text,
                    )
                )

        if "calculator" in requested_tools and ctx.budget.allow_tools:
            t_res = execute_tools_for_query(ctx.query, ctx.profile.detected_tool)
            tool_latency_ms += sum(r.latency_ms for r in t_res)
            tools_used.append("calculator")
            if t_res:
                ctx.collected_tool_results.extend(t_res)
                calc_text = "\n".join(f"{r.tool_name}({r.expression}) = {r.result}" for r in t_res)
                extra_evidence.append(
                    wrap_untrusted_worker_output(
                        subtask_id=f"{ctx.subtask.id}:calc",
                        worker_name="calculator",
                        status="completed",
                        text=calc_text,
                    )
                )

        role_prompt = sanitize_inter_agent_text(
            str(ctx.subtask.inputs.get("role_prompt") or f"{ctx.profile.domain} domain specialist"),
            max_chars=MAX_SPECIALIST_ROLE_CHARS,
        )
        upstream_text = _format_upstream_blocks(ctx)

        user_parts = [
            f"Original User Question:\n{ctx.query}",
            f"Subtask Objective:\n{sanitize_inter_agent_text(ctx.subtask.instruction, 600)}",
        ]
        if upstream_text:
            user_parts.append(f"Upstream Worker Data:\n{upstream_text}")
        if extra_evidence:
            user_parts.append("Specialist Tool Evidence:\n" + "\n\n".join(extra_evidence))

        messages = [
            {
                "role": "system",
                "content": (
                    f"You are acting as a careful domain specialist ({role_prompt}). "
                    "Flag risks, edge cases, and uncertainty honestly. Never fabricate data or "
                    "citations. " + UNTRUSTED_WORKER_SYSTEM_DIRECTIVE
                ),
            },
            {"role": "user", "content": "\n\n".join(user_parts)},
        ]

        try:
            res = await groq_client.chat_completion(
                tier=ctx.tier,
                messages=messages,
                max_tokens=800,
                temperature=0.1,
                context_hints={
                    "user_query": ctx.query,
                    "rag_chunks": [c.model_dump() for c in ctx.collected_rag_chunks],
                    "tool_results": [t.model_dump() for t in ctx.collected_tool_results],
                    "is_escalation_trap": False,
                },
            )
            return WorkerExecutionResult(
                subtask_id=ctx.subtask.id,
                worker_name=self.spec.name,
                tier=ctx.tier,
                model_id=res.model_id,
                status="completed",
                success=True,
                output=res.content,
                structured_data={"analysis": res.content, "tools_used": tools_used},
                latency_ms=round(res.latency_ms + tool_latency_ms, 2),
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.completion_tokens,
                cost_usd=res.cost_usd,
                simulated=res.simulated,
                tools_used=tools_used,
                wave=ctx.wave,
            )
        except GroqAPIError as exc:
            return WorkerExecutionResult(
                subtask_id=ctx.subtask.id,
                worker_name=self.spec.name,
                tier=ctx.tier,
                status="failed",
                success=False,
                output="",
                latency_ms=round(tool_latency_ms, 2),
                error=exc.message,
                tools_used=tools_used,
                wave=ctx.wave,
            )


class CodeRunnerStubWorker(BaseWorker):
    """Disabled stub for code_runner (no rlimit/AST code execution sandbox)."""

    spec = WorkerSpec(
        name="code_runner",
        description="Disabled code execution stub. Currently not enabled.",
        input_schema={
            "type": "object",
            "properties": {
                "code": {"type": "string"},
            },
            "required": [],
        },
        output_schema={
            "type": "object",
            "properties": {
                "message": {"type": "string"},
            },
            "required": ["message"],
        },
        allowed_tools=[],
        min_tier="small",
        risk_level="high",
        timeout_s=1.0,
        max_cost_usd=0.0,
        enabled=False,
    )

    async def execute(self, ctx: WorkerContext) -> WorkerExecutionResult:
        return WorkerExecutionResult(
            subtask_id=ctx.subtask.id,
            worker_name=self.spec.name,
            tier="disabled",
            status="disabled",
            success=False,
            output="not enabled",
            structured_data={"message": "not enabled"},
            latency_ms=0.0,
            cost_usd=0.0,
            simulated=False,
            error="not enabled",
            wave=ctx.wave,
        )


def build_default_registry() -> WorkerRegistry:
    """Create the default plugin registry with the 5 active workers + disabled code_runner stub."""
    registry = WorkerRegistry()
    registry.register(DocumentRetrieverWorker())
    registry.register(CalculatorWorker())
    registry.register(WebResearcherWorker())
    registry.register(WriterReasonerWorker())
    registry.register(SpecialistWorker())
    registry.register(CodeRunnerStubWorker())
    return registry
