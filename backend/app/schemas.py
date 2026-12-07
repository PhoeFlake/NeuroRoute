"""Pydantic schemas for NeuroRoute inference, DAGs, telemetry, and benchmarks."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


RiskLevel = Literal["low", "medium", "high"]
NodeStatus = Literal["pending", "running", "completed", "skipped", "escalated", "failed"]
PipelineMode = Literal[
    "adaptive",
    "fixed_small",
    "fixed_medium",
    "fixed_large",
    "orchestrated_auto",
    "orchestrated_forced",
]
ExecutionMode = Literal["live_groq", "simulation", "mixed"]


class BudgetConfig(BaseModel):
    max_cost_usd: float = Field(default=0.01, ge=0.0001, le=1.0)
    max_latency_ms: int = Field(default=4500, ge=250, le=30000)
    confidence_threshold: float = Field(default=0.78, ge=0.4, le=0.98)
    max_escalations: int = Field(default=2, ge=0, le=3)
    allow_verification: bool = True
    allow_rag: bool = True
    allow_web_search: bool = True
    allow_tools: bool = True
    max_output_tokens: Optional[int] = Field(default=None, ge=128, le=4096)


class InferenceRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=12000)
    mode: PipelineMode = "adaptive"
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    image_base64: Optional[str] = None
    image_mime_type: Optional[str] = "image/png"
    audio_base64: Optional[str] = None
    audio_filename: Optional[str] = "input.webm"
    force_escalation_demo: bool = False


class ComplexityProfile(BaseModel):
    complexity_score: float = Field(..., ge=0.0, le=1.0)
    risk_level: RiskLevel
    domain: str
    estimated_tier: Literal["small", "medium", "large"]
    needs_rag: bool
    rag_top_similarity: float = 0.0
    needs_web_search: bool = False
    needs_tool: bool
    detected_tool: Optional[str] = None
    needs_vision: bool = False
    needs_audio: bool = False
    needs_verification: bool = False
    allocated_max_tokens: int
    reasoning_signals: List[str] = Field(default_factory=list)
    estimator_latency_ms: float = 0.0


class DAGNode(BaseModel):
    id: str
    label: str
    node_type: str
    model_id: Optional[str] = None
    tier: Optional[str] = None
    stage: int = 0
    lane: int = 0
    status: NodeStatus = "pending"
    is_escalation: bool = False
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    output_preview: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DAGEdge(BaseModel):
    id: str
    source: str
    target: str
    label: Optional[str] = None
    is_escalation: bool = False
    active: bool = True


class RetrievedChunk(BaseModel):
    doc_id: str
    title: str
    category: str
    chunk_text: str
    similarity: float


class WebSource(BaseModel):
    title: str
    url: str
    snippet: str
    engine: str = "wikipedia"


class ToolExecutionResult(BaseModel):
    tool_name: str
    expression: str
    result: str
    success: bool
    latency_ms: float


class ConfidenceAssessment(BaseModel):
    score: float = Field(..., ge=0.0, le=1.0)
    threshold: float
    passed: bool
    signals: Dict[str, float] = Field(default_factory=dict)
    rationale: str
    action: Literal["terminate", "escalate", "budget_cap_terminate"]


class VerificationResult(BaseModel):
    verifier_model: str
    verdict: Literal["verified", "revised", "flagged"]
    confidence_after: float
    critique: str
    latency_ms: float


class ExecutionMetrics(BaseModel):
    total_latency_ms: float
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
    total_cost_usd: float
    baseline_large_cost_usd: float
    baseline_large_latency_ms: float
    baseline_is_estimated: bool = True
    baseline_source: Literal["calibrated_compare", "heuristic_estimate", "measured_run"] = "heuristic_estimate"
    cost_savings_pct: float
    latency_savings_pct: float
    escalations_triggered: int
    stopping_reason: str
    execution_mode: ExecutionMode
    live_calls_count: int = 0
    simulated_calls_count: int = 0
    fallback_notice: Optional[str] = None


class InferenceResponse(BaseModel):
    run_id: str
    timestamp: str
    query: str
    effective_query: str
    mode: PipelineMode
    answer: str
    complexity: ComplexityProfile
    nodes: List[DAGNode]
    edges: List[DAGEdge]
    rag_chunks: List[RetrievedChunk] = Field(default_factory=list)
    web_sources: List[WebSource] = Field(default_factory=list)
    tool_results: List[ToolExecutionResult] = Field(default_factory=list)
    confidence: ConfidenceAssessment
    verification: Optional[VerificationResult] = None
    metrics: ExecutionMetrics
    orchestration: Optional[Dict[str, Any]] = None


class FeedbackRequest(BaseModel):
    run_id: str
    helpful: bool
    comment: Optional[str] = None


class PolicyState(BaseModel):
    small_to_medium_threshold: float
    medium_to_large_threshold: float
    rag_similarity_threshold: float
    default_confidence_threshold: float
    total_runs_observed: int
    escalation_rate: float
    positive_feedback_rate: float
    adaptation_count: int
    last_updated: str
    adaptation_log: List[Dict[str, Any]] = Field(default_factory=list)


class DocumentCreateRequest(BaseModel):
    title: str = Field(..., min_length=2, max_length=200)
    category: str = Field(default="Custom", max_length=80)
    content: str = Field(..., min_length=20)


class SettingsUpdateRequest(BaseModel):
    groq_api_key: str = ""
    force_simulation: bool = False


class BenchmarkCaseResult(BaseModel):
    case_id: str
    category: str
    query: str
    adaptive_latency_ms: float
    adaptive_cost_usd: float
    adaptive_tokens: int
    adaptive_score: float
    adaptive_path: List[str]
    adaptive_escalated: bool
    fixed_small_latency_ms: float
    fixed_small_cost_usd: float
    fixed_small_tokens: int
    fixed_small_score: float
    fixed_large_latency_ms: float
    fixed_large_cost_usd: float
    fixed_large_tokens: int
    fixed_large_score: float


class BenchmarkSummary(BaseModel):
    benchmark_id: str
    timestamp: str
    execution_mode: ExecutionMode
    grading_method: str = "negation_safe_numeric_rubric"
    mixed_grading: bool = False
    judge_model: Optional[str] = None
    judge_total_cost_usd: float = 0.0
    total_cases: int
    adaptive_avg_latency_ms: float
    fixed_small_avg_latency_ms: float
    fixed_large_avg_latency_ms: float
    adaptive_total_cost_usd: float
    fixed_small_total_cost_usd: float
    fixed_large_total_cost_usd: float
    adaptive_total_tokens: int
    fixed_small_total_tokens: int
    fixed_large_total_tokens: int
    adaptive_accuracy_pct: float
    fixed_small_accuracy_pct: float
    fixed_large_accuracy_pct: float
    latency_reduction_vs_large_pct: float
    cost_reduction_vs_large_pct: float
    token_reduction_vs_large_pct: float
    accuracy_gain_vs_small_pct: float
    escalation_rate_pct: float
    cases: List[BenchmarkCaseResult]


class BenchmarkCalibrationRequest(BaseModel):
    avg_large_cost_usd: float = Field(..., ge=0.0)
    avg_large_latency_ms: float = Field(..., ge=0.0)
    avg_large_tokens: int = Field(default=0, ge=0)
    execution_mode: ExecutionMode = "simulation"
