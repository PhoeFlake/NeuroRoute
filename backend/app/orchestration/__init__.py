"""Stage 1 minimal orchestration layer for NeuroRoute."""

from .controls import BudgetController, LoopGuard
from .critic import OrchestrationCritic, detect_worker_disagreement, evaluate_critic_triggers
from .gate import should_orchestrate
from .planner import OrchestrationPlanner, validate_plan_dag
from .registry import ALLOWED_TOOLS_WHITELIST, BaseWorker, WorkerContext, WorkerRegistry
from .runner import OrchestrationRunner, orchestration_runner
from .schemas import (
    BudgetEvent,
    CriticOutcome,
    ExecutionPlan,
    LoopGuardEvent,
    OrchestrationTrace,
    PlannerOutcome,
    SubtaskSpec,
    WorkerExecutionResult,
    WorkerSpec,
)
from .security import (
    UNTRUSTED_WORKER_SYSTEM_DIRECTIVE,
    sanitize_inter_agent_text,
    wrap_untrusted_worker_output,
)
from .workers import (
    CalculatorWorker,
    CodeRunnerStubWorker,
    DocumentRetrieverWorker,
    SpecialistWorker,
    WebResearcherWorker,
    WriterReasonerWorker,
    build_default_registry,
)

__all__ = [
    "ALLOWED_TOOLS_WHITELIST",
    "BaseWorker",
    "BudgetController",
    "BudgetEvent",
    "CalculatorWorker",
    "CodeRunnerStubWorker",
    "CriticOutcome",
    "DocumentRetrieverWorker",
    "ExecutionPlan",
    "LoopGuard",
    "LoopGuardEvent",
    "OrchestrationCritic",
    "OrchestrationPlanner",
    "OrchestrationRunner",
    "OrchestrationTrace",
    "PlannerOutcome",
    "SpecialistWorker",
    "SubtaskSpec",
    "UNTRUSTED_WORKER_SYSTEM_DIRECTIVE",
    "WebResearcherWorker",
    "WorkerContext",
    "WorkerExecutionResult",
    "WorkerRegistry",
    "WorkerSpec",
    "WriterReasonerWorker",
    "build_default_registry",
    "detect_worker_disagreement",
    "evaluate_critic_triggers",
    "orchestration_runner",
    "sanitize_inter_agent_text",
    "should_orchestrate",
    "validate_plan_dag",
    "wrap_untrusted_worker_output",
]
