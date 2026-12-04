import type { DAGNode, InferenceResponse, PresetItem } from './types';

export function tierLabel(tier: string | null | undefined): string {
  switch ((tier || '').toLowerCase()) {
    case 'small':
      return 'Fast';
    case 'medium':
      return 'Balanced';
    case 'large':
      return 'Powerful';
    case 'verifier':
      return 'Second model';
    case 'vision':
      return 'Image reader';
    case 'audio':
      return 'Voice reader';
    default:
      return 'Fast';
  }
}

export function plainPresetTitle(preset: PresetItem): string {
  switch (preset.id) {
    case 'preset-easy':
      return 'Simple fact';
    case 'preset-rag':
      return 'Policy lookup';
    case 'preset-tool':
      return 'Compound interest math';
    case 'preset-escalate':
      return 'Tricky riddle';
    case 'preset-highrisk':
      return 'Medical safety check';
    default:
      return preset.title;
  }
}

export function plainWorkerName(workerName: string): string {
  switch (workerName) {
    case 'document_retriever':
      return 'Document lookup';
    case 'calculator':
      return 'Calculator';
    case 'web_researcher':
      return 'Web lookup';
    case 'writer_reasoner':
      return 'Writer & reasoning';
    case 'specialist':
      return 'Domain specialist';
    case 'code_runner':
      return 'Code runner';
    default:
      return workerName.replace(/_/g, ' ');
  }
}

export function plainWorkerStatus(status: string): string {
  switch (status) {
    case 'completed':
      return 'Done';
    case 'failed':
      return 'Failed';
    case 'disabled':
      return 'Not enabled';
    case 'rejected':
      return 'Blocked';
    case 'skipped_budget':
      return 'Skipped (limit reached)';
    case 'skipped_loop':
      return 'Skipped (duplicate)';
    case 'skipped_dependency':
      return 'Skipped (earlier step failed)';
    default:
      return status;
  }
}

export function plainCriticTrigger(reason: string): string {
  switch (reason) {
    case 'risk_flag':
      return 'high-risk topic';
    case 'worker_failure':
      return 'a step failed';
    case 'output_disagreement':
      return 'steps disagreed';
    default:
      return reason.replace(/_/g, ' ');
  }
}

export function plainNodeLabel(node: DAGNode): string {
  if (node.is_escalation) {
    if (node.node_type === 'verifier') {
      return 'Second model double-check';
    }
    if (node.node_type === 'worker') {
      const wn = String(node.metadata?.worker_name || '');
      return `Retried: ${wn ? plainWorkerName(wn) : tierLabel(node.tier)}`;
    }
    return `Retried: ${tierLabel(node.tier)} model`;
  }
  switch (node.node_type) {
    case 'estimator':
      return 'Understand question';
    case 'planner':
      return 'Break into steps';
    case 'worker': {
      const wn = String(node.metadata?.worker_name || '');
      return wn ? plainWorkerName(wn) : node.label;
    }
    case 'synthesizer':
      return 'Combine findings';
    case 'critic':
      return 'Quality check';
    case 'rag':
      return 'Looked up in documents';
    case 'web':
      return 'Looked up online';
    case 'tool':
      return 'Calculator';
    case 'vision':
      return 'Image reader';
    case 'audio':
      return 'Voice transcript';
    case 'verifier':
      return 'Second model double-check';
    case 'confidence':
      return 'Check certainty';
    default:
      return `${tierLabel(node.tier)} model`;
  }
}

export function finalUsedTier(response: InferenceResponse): string {
  const llmNodes = response.nodes.filter(
    (n) =>
      n.node_type === 'llm' ||
      n.node_type === 'synthesizer' ||
      (n.node_type === 'worker' && n.model_id)
  );
  const last = llmNodes[llmNodes.length - 1];
  return tierLabel(last?.tier || response.complexity.estimated_tier);
}

export function formatCostPlain(usd: number): string {
  if (usd < 0.00001) return '<$0.00001';
  if (usd < 0.001) return `$${usd.toFixed(5)}`;
  return `$${usd.toFixed(4)}`;
}

export function buildAnswerSummaryLine(response: InferenceResponse): string {
  const tier = finalUsedTier(response);
  const ms = Math.round(response.metrics.total_latency_ms);
  const cost = formatCostPlain(response.metrics.total_cost_usd);
  const costSaved = Math.round(response.metrics.cost_savings_pct);
  const latSaved = Math.round(response.metrics.latency_savings_pct);

  if (response.mode === 'fixed_large') {
    return `Answered by the Powerful model in ${ms} ms for ${cost} (measured always-large run).`;
  }
  if (costSaved > 5 && latSaved > 5) {
    return `Answered by the ${tier} model in ${ms} ms for ${cost} — Estimated vs always-large: ${costSaved}% cheaper and ${latSaved}% faster.`;
  }
  if (costSaved > 5) {
    return `Answered by the ${tier} model in ${ms} ms for ${cost} — Estimated vs always-large: ${costSaved}% cheaper.`;
  }
  return `Answered by the ${tier} model in ${ms} ms for ${cost} (Estimated vs always-large: similar cost because full verification ran).`;
}

export function plainEdgeLabel(label?: string | null): string {
  if (!label) return '';
  const l = label.toLowerCase();
  if (l.includes('escalat')) return 'retry with stronger model';
  if (l.includes('verify')) return 'double-check';
  if (l.includes('rag')) return 'documents';
  if (l.includes('tool')) return 'calculator';
  if (l.includes('route:small')) return 'Fast model';
  if (l.includes('route:medium')) return 'Balanced model';
  if (l.includes('route:large')) return 'Powerful model';
  if (l.includes('evidence')) return 'context';
  if (l.includes('evaluate')) return 'check';
  return label;
}

const SAMPLE_DOC_IDS = new Set([
  'doc-sla-01',
  'doc-clin-02',
  'doc-fin-03',
  'doc-arch-04',
  'doc-sec-05',
  'doc-ml-06',
]);

export function isSampleDocument(docId: string): boolean {
  return SAMPLE_DOC_IDS.has(docId);
}

export function formatLogDateTime(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    year: 'numeric',
    hour: 'numeric',
    minute: '2-digit',
  });
}

export function plainAuditMessage(raw: string): string {
  const lower = raw.toLowerCase();
  if (lower.includes('pareto-optimal')) {
    return 'Checked recent questions and kept the current routing rules because speed and retries are well balanced.';
  }
  if (lower.includes('initialized adaptive policy')) {
    return 'Started with balanced default routing rules.';
  }
  if (lower.includes('policy reset') || lower.includes('default balanced priors')) {
    return 'Reset routing rules back to the default settings.';
  }
  if (lower.includes('awaiting adaptive traffic')) {
    return 'No recent questions yet, so routing rules stayed at their current settings.';
  }
  if (lower.includes('positive feedback')) {
    return 'You marked an answer helpful, so NeuroRoute kept sending similar questions to the Fast model.';
  }
  if (lower.includes('negative user feedback') && lower.includes('small')) {
    return 'You marked a Fast model answer unhelpful, so NeuroRoute will use stronger models sooner.';
  }
  if (lower.includes('negative user feedback') && lower.includes('medium')) {
    return 'You marked a Balanced model answer unhelpful, so NeuroRoute will use the Powerful model sooner.';
  }
  if (lower.includes('tightened small->medium') || lower.includes('high escalation rate')) {
    return 'A Fast model question had to retry, so NeuroRoute now routes slightly harder questions to the Balanced model first.';
  }
  if (lower.includes('relaxed small->medium') || lower.includes('low escalation')) {
    return 'Recent answers looked steady, so NeuroRoute now lets slightly more questions start on the Fast model.';
  }
  return raw;
}

