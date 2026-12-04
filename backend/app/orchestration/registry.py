"""Plugin WorkerRegistry with strict tool whitelist and TF-IDF top-K selection."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ..schemas import BudgetConfig, ComplexityProfile, RetrievedChunk, ToolExecutionResult, WebSource
from .schemas import SubtaskSpec, WorkerExecutionResult, WorkerSpec

# Fixed immutable global tool whitelist — tools can NEVER be invented at runtime.
ALLOWED_TOOLS_WHITELIST: frozenset[str] = frozenset(
    {
        "rag_search",
        "calculator",
        "web_search",
        "python_sandbox",
    }
)


@dataclass
class WorkerContext:
    """Execution context passed to a worker for a single subtask."""

    run_id: str
    query: str
    subtask: SubtaskSpec
    profile: ComplexityProfile
    budget: BudgetConfig
    tier: str
    upstream_results: Dict[str, WorkerExecutionResult] = field(default_factory=dict)
    collected_rag_chunks: List[RetrievedChunk] = field(default_factory=list)
    collected_web_sources: List[WebSource] = field(default_factory=list)
    collected_tool_results: List[ToolExecutionResult] = field(default_factory=list)
    wave: int = 0


class BaseWorker(ABC):
    """Plugin interface for every worker registered in WorkerRegistry."""

    spec: WorkerSpec

    def validate_tool_request(self, requested_tools: Sequence[str]) -> Optional[str]:
        """Return an error string if any requested tool is outside this worker's allowed_tools."""
        allowed = set(self.spec.allowed_tools)
        for tool in requested_tools:
            if tool not in ALLOWED_TOOLS_WHITELIST:
                return (
                    f"Tool '{tool}' is not in the global tool whitelist "
                    f"{sorted(ALLOWED_TOOLS_WHITELIST)}."
                )
            if tool not in allowed:
                return (
                    f"Tool '{tool}' is not allowed for worker '{self.spec.name}'. "
                    f"Allowed tools: {sorted(allowed)}."
                )
        return None

    @abstractmethod
    async def execute(self, ctx: WorkerContext) -> WorkerExecutionResult:
        """Execute one subtask and return a truthful WorkerExecutionResult."""


class WorkerRegistry:
    """Plugin registry: adding a worker requires no changes to the planner or executor."""

    def __init__(self) -> None:
        self._workers: Dict[str, BaseWorker] = {}

    def register(self, worker: BaseWorker) -> None:
        spec = worker.spec
        if spec.name in self._workers:
            raise ValueError(f"Worker '{spec.name}' is already registered.")

        # Validate tool whitelist strictly
        invalid_tools = [t for t in spec.allowed_tools if t not in ALLOWED_TOOLS_WHITELIST]
        if invalid_tools:
            raise ValueError(
                f"Worker '{spec.name}' declares disallowed tools {invalid_tools}. "
                f"Global whitelist: {sorted(ALLOWED_TOOLS_WHITELIST)}."
            )

        # Validate JSON schemas declare object roots
        if not isinstance(spec.input_schema, dict) or spec.input_schema.get("type") != "object":
            raise ValueError(f"Worker '{spec.name}' input_schema must be a JSON Schema object.")
        if not isinstance(spec.output_schema, dict) or spec.output_schema.get("type") != "object":
            raise ValueError(f"Worker '{spec.name}' output_schema must be a JSON Schema object.")

        self._workers[spec.name] = worker

    def unregister(self, name: str) -> bool:
        return self._workers.pop(name, None) is not None

    def get(self, name: str) -> Optional[BaseWorker]:
        return self._workers.get(name)

    def has(self, name: str) -> bool:
        return name in self._workers

    def list_workers(self, include_disabled: bool = True) -> List[BaseWorker]:
        workers = list(self._workers.values())
        if not include_disabled:
            workers = [w for w in workers if w.spec.enabled]
        return workers

    def list_specs(self, include_disabled: bool = True) -> List[WorkerSpec]:
        return [w.spec for w in self.list_workers(include_disabled=include_disabled)]

    def select_top_k(
        self,
        query: str,
        k: int = 5,
        include_disabled: bool = False,
    ) -> List[WorkerSpec]:
        """Select the top-k most relevant workers for the planner using local TF-IDF similarity."""
        candidates = self.list_specs(include_disabled=include_disabled)
        if len(candidates) <= k:
            return candidates

        corpus = [
            f"{spec.name.replace('_', ' ')} {spec.description} {' '.join(spec.allowed_tools)} {spec.risk_level}"
            for spec in candidates
        ]
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        try:
            matrix = vectorizer.fit_transform(corpus + [query])
            sims = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
            ranked_indices = sorted(
                range(len(candidates)),
                key=lambda idx: (-float(sims[idx]), candidates[idx].name),
            )
            return [candidates[i] for i in ranked_indices[:k]]
        except ValueError:
            return candidates[:k]
