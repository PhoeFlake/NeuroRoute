export type PipelineMode =
  | 'adaptive'
  | 'fixed_small'
  | 'fixed_medium'
  | 'fixed_large'
  | 'orchestrated_auto'
  | 'orchestrated_forced';
export type NodeStatus = 'pending' | 'running' | 'completed' | 'skipped' | 'escalated' | 'failed';
export type ExecutionMode = 'live_groq' | 'simulation' | 'mixed';

export interface BudgetConfig {
  max_cost_usd: number;
  max_latency_ms: number;
  confidence_threshold: number;
  max_escalations: number;
  allow_verification: boolean;
  allow_rag: boolean;
  allow_web_search?: boolean;
  allow_tools: boolean;
}

export interface InferenceRequest {
  query: string;
  mode: PipelineMode;
  budget: BudgetConfig;
  image_base64?: string | null;
  image_mime_type?: string | null;
  audio_base64?: string | null;
  audio_filename?: string | null;
  force_escalation_demo?: boolean;
}

export interface ComplexityProfile {
  complexity_score: number;
  risk_level: 'low' | 'medium' | 'high';
  domain: string;
  estimated_tier: 'small' | 'medium' | 'large';
  needs_rag: boolean;
  rag_top_similarity: number;
  needs_tool: boolean;
  detected_tool: string | null;
  needs_vision: boolean;
  needs_audio: boolean;
  needs_verification: boolean;
  allocated_max_tokens: number;
  reasoning_signals: string[];
  estimator_latency_ms: number;
}

export interface DAGNode {
  id: string;
  label: string;
  node_type: string;
  model_id?: string | null;
  tier?: string | null;
  stage: number;
  lane: number;
  status: NodeStatus;
  is_escalation: boolean;
  latency_ms: number;
  prompt_tokens: number;
  completion_tokens: number;
  cost_usd: number;
  output_preview?: string | null;
  metadata: Record<string, unknown>;
}

export interface DAGEdge {
  id: string;
  source: string;
  target: string;
  label?: string | null;
  is_escalation: boolean;
  active: boolean;
}

export interface RetrievedChunk {
  doc_id: string;
  title: string;
  category: string;
  chunk_text: string;
  similarity: number;
}

export interface WebSource {
  title: string;
  url: string;
  snippet: string;
  engine: string;
}

export interface ToolExecutionResult {
  tool_name: string;
  expression: string;
  result: string;
  success: boolean;
  latency_ms: number;
}

export interface ConfidenceAssessment {
  score: number;
  threshold: number;
  passed: boolean;
  signals: Record<string, number>;
  rationale: string;
  action: 'terminate' | 'escalate' | 'budget_cap_terminate';
}

export interface VerificationResult {
  verifier_model: string;
  verdict: 'verified' | 'revised' | 'flagged';
  confidence_after: number;
  critique: string;
  latency_ms: number;
}

export interface ExecutionMetrics {
  total_latency_ms: number;
  total_prompt_tokens: number;
  total_completion_tokens: number;
  total_tokens: number;
  total_cost_usd: number;
  baseline_large_cost_usd: number;
  baseline_large_latency_ms: number;
  baseline_is_estimated?: boolean;
  baseline_source?: 'calibrated_compare' | 'heuristic_estimate' | 'measured_run';
  cost_savings_pct: number;
  latency_savings_pct: number;
  escalations_triggered: number;
  stopping_reason: string;
  execution_mode: ExecutionMode;
  live_calls_count?: number;
  simulated_calls_count?: number;
  fallback_notice?: string | null;
}

export interface OrchestrationWorkerResult {
  subtask_id: string;
  worker_name: string;
  tier: string;
  model_id?: string | null;
  status: string;
  success: boolean;
  output: string;
  latency_ms: number;
  prompt_tokens: number;
  completion_tokens: number;
  cost_usd: number;
  simulated: boolean;
  error?: string | null;
  tools_used: string[];
  attempt: number;
  wave: number;
}

export interface OrchestrationPlannerOutcome {
  plan?: {
    goal: string;
    subtasks: Array<{
      id: string;
      worker: string;
      instruction: string;
      inputs: Record<string, unknown>;
      depends_on: string[];
    }>;
    synthesis_instruction: string;
  } | null;
  planner_model: string;
  planner_tier: string;
  json_mode_used: boolean;
  attempts: number;
  first_try_valid: boolean;
  repaired: boolean;
  fell_back: boolean;
  cost_usd: number;
  latency_ms: number;
  prompt_tokens: number;
  completion_tokens: number;
  error_reason?: string | null;
  workers_offered: string[];
}

export interface OrchestrationCriticOutcome {
  triggered: boolean;
  trigger_reasons: string[];
  verdict: 'pass' | 'revise_subtask' | 'flag_unresolvable';
  target_subtask_id?: string | null;
  critique: string;
  critic_model?: string | null;
  critic_tier: string;
  cost_usd: number;
  latency_ms: number;
  revised_subtask_ran: boolean;
  revision_helped?: boolean | null;
  retry_worker_name?: string | null;
  retry_tier?: string | null;
  retry_cost_usd: number;
  retry_latency_ms: number;
}

export interface OrchestrationTrace {
  triggered: boolean;
  mode: string;
  bypass_reason?: string | null;
  planner?: OrchestrationPlannerOutcome | null;
  plan?: OrchestrationPlannerOutcome['plan'];
  worker_results: OrchestrationWorkerResult[];
  budget_events: Array<{ subtask_id: string; worker_name: string; reason: string }>;
  loop_guard_events: Array<{ subtask_id: string; worker_name: string; signature: string; reason: string }>;
  critic?: OrchestrationCriticOutcome | null;
  synthesis_model?: string | null;
  synthesis_tier?: string | null;
  synthesis_cost_usd: number;
  synthesis_latency_ms: number;
  total_orchestration_cost_usd: number;
  total_orchestration_latency_ms: number;
  failed_subtask_count: number;
  fell_back_to_adaptive: boolean;
}

export interface InferenceResponse {
  run_id: string;
  timestamp: string;
  query: string;
  effective_query: string;
  mode: PipelineMode;
  answer: string;
  complexity: ComplexityProfile;
  nodes: DAGNode[];
  edges: DAGEdge[];
  rag_chunks: RetrievedChunk[];
  web_sources?: WebSource[];
  tool_results: ToolExecutionResult[];
  confidence: ConfidenceAssessment;
  verification: VerificationResult | null;
  metrics: ExecutionMetrics;
  orchestration?: OrchestrationTrace | null;
}

export interface PresetItem {
  id: string;
  title: string;
  badge: string;
  color: string;
  query: string;
  expected_behavior: string;
  force_escalation_demo: boolean;
}

export interface ModelSpecInfo {
  tier: string;
  model_id: string;
  display_name: string;
  provider: string;
  input_cost_per_1m: number;
  output_cost_per_1m: number;
  audio_cost_per_hour: number;
  avg_tps: number;
  context_window: number;
  capabilities: string[];
}

export interface PolicyState {
  small_to_medium_threshold: number;
  medium_to_large_threshold: number;
  rag_similarity_threshold: number;
  default_confidence_threshold: number;
  total_runs_observed: number;
  escalation_rate: number;
  positive_feedback_rate: number;
  adaptation_count: number;
  last_updated: string;
  adaptation_log: Array<{
    timestamp: string;
    event: string;
    small_to_medium: number;
    medium_to_large: number;
  }>;
}

export interface HealthResponse {
  status: string;
  service: string;
  execution_mode: 'live_groq' | 'simulation';
  has_groq_key: boolean;
  force_simulation: boolean;
  models: ModelSpecInfo[];
  rag_stats: {
    embedding_engine: string;
    vector_dimensions: number;
    document_count: number;
    chunk_count: number;
    storage: string;
  };
  policy: PolicyState;
}

export interface RagDocumentSummary {
  doc_id: string;
  title: string;
  category: string;
  chunk_count: number;
  word_count: number;
  preview: string;
}

export interface BenchmarkCaseResult {
  case_id: string;
  category: string;
  query: string;
  adaptive_latency_ms: number;
  adaptive_cost_usd: number;
  adaptive_tokens: number;
  adaptive_score: number;
  adaptive_path: string[];
  adaptive_escalated: boolean;
  fixed_small_latency_ms: number;
  fixed_small_cost_usd: number;
  fixed_small_tokens: number;
  fixed_small_score: number;
  fixed_large_latency_ms: number;
  fixed_large_cost_usd: number;
  fixed_large_tokens: number;
  fixed_large_score: number;
}

export interface BenchmarkSummary {
  benchmark_id: string;
  timestamp: string;
  execution_mode: ExecutionMode;
  grading_method?: string;
  mixed_grading?: boolean;
  judge_model?: string | null;
  judge_total_cost_usd?: number;
  total_cases: number;
  adaptive_avg_latency_ms: number;
  fixed_small_avg_latency_ms: number;
  fixed_large_avg_latency_ms: number;
  adaptive_total_cost_usd: number;
  fixed_small_total_cost_usd: number;
  fixed_large_total_cost_usd: number;
  adaptive_total_tokens: number;
  fixed_small_total_tokens: number;
  fixed_large_total_tokens: number;
  adaptive_accuracy_pct: number;
  fixed_small_accuracy_pct: number;
  fixed_large_accuracy_pct: number;
  latency_reduction_vs_large_pct: number;
  cost_reduction_vs_large_pct: number;
  token_reduction_vs_large_pct: number;
  accuracy_gain_vs_small_pct: number;
  escalation_rate_pct: number;
  cases: BenchmarkCaseResult[];
}
