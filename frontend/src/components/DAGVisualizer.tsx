import React, { useMemo } from 'react';
import {
  AlertTriangle,
  AudioLines,
  Brain,
  Calculator,
  CheckCircle2,
  Cpu,
  Database,
  Eye,
  Gauge,
  Loader2,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import type { DAGEdge, DAGNode } from '../types';

interface Props {
  nodes: DAGNode[];
  edges: DAGEdge[];
  selectedNodeId: string | null;
  onSelectNode: (node: DAGNode) => void;
  isStreaming: boolean;
}

const NODE_WIDTH = 204;
const NODE_HEIGHT = 86;
const STAGE_GAP_X = 258;
const LANE_GAP_Y = 114;
const PAD_X = 36;
const PAD_Y = 44;

function getNodePalette(node: DAGNode) {
  if (node.is_escalation) {
    return {
      border: 'border-amber-400/80',
      bg: 'bg-amber-950/35',
      badge: 'text-amber-300 bg-amber-500/15 border-amber-400/30',
      icon: 'text-amber-300',
    };
  }
  switch (node.node_type) {
    case 'estimator':
      return {
        border: 'border-cyan-400/50',
        bg: 'bg-cyan-950/25',
        badge: 'text-cyan-300 bg-cyan-500/15 border-cyan-400/30',
        icon: 'text-cyan-300',
      };
    case 'rag':
      return {
        border: 'border-teal-400/50',
        bg: 'bg-teal-950/25',
        badge: 'text-teal-300 bg-teal-500/15 border-teal-400/30',
        icon: 'text-teal-300',
      };
    case 'tool':
      return {
        border: 'border-indigo-400/50',
        bg: 'bg-indigo-950/30',
        badge: 'text-indigo-300 bg-indigo-500/15 border-indigo-400/30',
        icon: 'text-indigo-300',
      };
    case 'vision':
      return {
        border: 'border-fuchsia-400/50',
        bg: 'bg-fuchsia-950/25',
        badge: 'text-fuchsia-300 bg-fuchsia-500/15 border-fuchsia-400/30',
        icon: 'text-fuchsia-300',
      };
    case 'audio':
      return {
        border: 'border-sky-400/50',
        bg: 'bg-sky-950/25',
        badge: 'text-sky-300 bg-sky-500/15 border-sky-400/30',
        icon: 'text-sky-300',
      };
    case 'verifier':
      return {
        border: 'border-rose-400/50',
        bg: 'bg-rose-950/25',
        badge: 'text-rose-300 bg-rose-500/15 border-rose-400/30',
        icon: 'text-rose-300',
      };
    case 'confidence':
      return {
        border: 'border-emerald-400/50',
        bg: 'bg-emerald-950/25',
        badge: 'text-emerald-300 bg-emerald-500/15 border-emerald-400/30',
        icon: 'text-emerald-300',
      };
    default:
      if (node.tier === 'small') {
        return {
          border: 'border-emerald-400/60',
          bg: 'bg-emerald-950/30',
          badge: 'text-emerald-300 bg-emerald-500/15 border-emerald-400/30',
          icon: 'text-emerald-300',
        };
      }
      if (node.tier === 'large') {
        return {
          border: 'border-violet-400/60',
          bg: 'bg-violet-950/30',
          badge: 'text-violet-300 bg-violet-500/15 border-violet-400/30',
          icon: 'text-violet-300',
        };
      }
      return {
        border: 'border-blue-400/60',
        bg: 'bg-blue-950/30',
        badge: 'text-blue-300 bg-blue-500/15 border-blue-400/30',
        icon: 'text-blue-300',
      };
  }
}

function NodeIcon({ type, className }: { type: string; className?: string }) {
  const cls = `w-4 h-4 ${className || ''}`;
  switch (type) {
    case 'estimator':
      return <Gauge className={cls} />;
    case 'rag':
      return <Database className={cls} />;
    case 'tool':
      return <Calculator className={cls} />;
    case 'vision':
      return <Eye className={cls} />;
    case 'audio':
      return <AudioLines className={cls} />;
    case 'verifier':
      return <ShieldCheck className={cls} />;
    case 'confidence':
      return <Sparkles className={cls} />;
    default:
      return <Brain className={cls} />;
  }
}

export const DAGVisualizer: React.FC<Props> = ({
  nodes,
  edges,
  selectedNodeId,
  onSelectNode,
  isStreaming,
}) => {
  const layout = useMemo(() => {
    const stageCounts = new Map<number, number>();
    let maxStage = 0;
    let maxLanes = 1;
    for (const n of nodes) {
      maxStage = Math.max(maxStage, n.stage);
      const count = (stageCounts.get(n.stage) || 0) + 1;
      stageCounts.set(n.stage, count);
      maxLanes = Math.max(maxLanes, count);
    }

    const totalHeight = Math.max(250, maxLanes * LANE_GAP_Y + PAD_Y * 2);
    const totalWidth = Math.max(760, (maxStage + 1) * STAGE_GAP_X + PAD_X * 2);

    const positions = new Map<string, { x: number; y: number }>();
    const stageSeen = new Map<number, number>();

    for (const n of nodes) {
      const countInStage = stageCounts.get(n.stage) || 1;
      const idx = stageSeen.get(n.stage) || 0;
      stageSeen.set(n.stage, idx + 1);
      const blockHeight = (countInStage - 1) * LANE_GAP_Y + NODE_HEIGHT;
      const startY = (totalHeight - blockHeight) / 2;
      positions.set(n.id, {
        x: PAD_X + n.stage * STAGE_GAP_X,
        y: startY + idx * LANE_GAP_Y,
      });
    }

    return { positions, totalWidth, totalHeight };
  }, [nodes]);

  if (!nodes.length) {
    return (
      <div className="dag-grid-bg relative flex h-[280px] flex-col items-center justify-center rounded-2xl border border-slate-800/80 bg-[#080d18] p-6 text-center">
        <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-xl border border-cyan-500/30 bg-cyan-500/10 text-cyan-300">
          <Cpu className="h-6 w-6" />
        </div>
        <h3 className="text-sm font-semibold text-slate-200">
          Dynamic Computational Graph Ready
        </h3>
        <p className="mt-1 max-w-md text-xs text-slate-400">
          Submit a prompt or select a demo scenario above. NeuroRoute will synthesize a bespoke
          multi-model/tool execution DAG and animate confidence checks &amp; live escalations in real time.
        </p>
      </div>
    );
  }

  return (
    <div className="dag-grid-bg relative overflow-x-auto rounded-2xl border border-slate-800/90 bg-[#070b15]">
      <div className="flex items-center justify-between border-b border-slate-800/80 bg-[#0a101e]/90 px-4 py-2.5">
        <div className="flex items-center gap-2">
          <span
            className={`h-2 w-2 rounded-full ${
              isStreaming ? 'animate-ping bg-cyan-400' : 'bg-emerald-400'
            }`}
          />
          <span className="font-mono text-xs font-medium tracking-wide text-slate-200">
            LIVE COMPUTATIONAL GRAPH (DAG)
          </span>
          <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
            {nodes.length} nodes · {edges.length} edges
          </span>
        </div>
        <div className="flex items-center gap-3 text-[11px] text-slate-400">
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-cyan-400" /> Planned Path
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-amber-400" /> Auto-Escalation
          </span>
          <span className="hidden sm:inline text-slate-500">Click any node to inspect</span>
        </div>
      </div>

      <div
        className="relative"
        style={{ width: layout.totalWidth, height: layout.totalHeight, minWidth: '100%' }}
      >
        {/* SVG Edges Layer */}
        <svg
          className="pointer-events-none absolute inset-0"
          width={layout.totalWidth}
          height={layout.totalHeight}
        >
          <defs>
            <marker
              id="arrow-normal"
              markerWidth="8"
              markerHeight="8"
              refX="7"
              refY="3.5"
              orient="auto"
            >
              <polygon points="0 0, 8 3.5, 0 7" fill="#38bdf8" opacity="0.75" />
            </marker>
            <marker
              id="arrow-esc"
              markerWidth="8"
              markerHeight="8"
              refX="7"
              refY="3.5"
              orient="auto"
            >
              <polygon points="0 0, 8 3.5, 0 7" fill="#fbbf24" />
            </marker>
          </defs>

          {edges.map((edge) => {
            const src = layout.positions.get(edge.source);
            const dst = layout.positions.get(edge.target);
            if (!src || !dst) return null;
            const x1 = src.x + NODE_WIDTH;
            const y1 = src.y + NODE_HEIGHT / 2;
            const x2 = dst.x;
            const y2 = dst.y + NODE_HEIGHT / 2;
            const midX = (x1 + x2) / 2;
            const d = `M ${x1} ${y1} C ${midX} ${y1}, ${midX} ${y2}, ${x2} ${y2}`;
            const labelX = midX;
            const labelY = (y1 + y2) / 2 - 8;

            return (
              <g key={edge.id}>
                <path
                  d={d}
                  fill="none"
                  stroke={edge.is_escalation ? '#f59e0b' : '#38bdf8'}
                  strokeWidth={edge.is_escalation ? 2.4 : 1.8}
                  strokeOpacity={edge.is_escalation ? 0.95 : 0.55}
                  className={
                    edge.is_escalation
                      ? 'edge-escalation'
                      : isStreaming
                      ? 'edge-flow'
                      : ''
                  }
                  markerEnd={edge.is_escalation ? 'url(#arrow-esc)' : 'url(#arrow-normal)'}
                />
                {edge.label && (
                  <text
                    x={labelX}
                    y={labelY}
                    textAnchor="middle"
                    className="font-mono text-[9.5px]"
                    fill={edge.is_escalation ? '#fcd34d' : '#94a3b8'}
                  >
                    {edge.label}
                  </text>
                )}
              </g>
            );
          })}
        </svg>

        {/* HTML Interactive Nodes Layer */}
        {nodes.map((node) => {
          const pos = layout.positions.get(node.id);
          if (!pos) return null;
          const palette = getNodePalette(node);
          const isSelected = selectedNodeId === node.id;
          const isRunning = node.status === 'running';
          const isEscalated = node.status === 'escalated';

          return (
            <button
              key={node.id}
              type="button"
              onClick={() => onSelectNode(node)}
              style={{
                left: pos.x,
                top: pos.y,
                width: NODE_WIDTH,
                height: NODE_HEIGHT,
              }}
              className={`group absolute flex flex-col justify-between rounded-xl border p-2.5 text-left backdrop-blur-md transition-all duration-200 ${
                palette.bg
              } ${palette.border} ${
                isSelected
                  ? 'ring-2 ring-cyan-400 ring-offset-2 ring-offset-[#070b15] scale-[1.02]'
                  : 'hover:border-slate-400/70 hover:brightness-110'
              } ${isRunning ? 'shadow-[0_0_24px_rgba(34,211,238,0.35)]' : ''} ${
                node.is_escalation ? 'shadow-[0_0_22px_rgba(245,158,11,0.28)]' : ''
              }`}
            >
              <div className="flex items-start justify-between gap-1.5">
                <div className="flex items-center gap-1.5 min-w-0">
                  <NodeIcon type={node.node_type} className={`shrink-0 ${palette.icon}`} />
                  <span className="truncate text-xs font-semibold text-slate-100">
                    {node.label}
                  </span>
                </div>
                <span className="shrink-0">
                  {isRunning && <Loader2 className="h-3.5 w-3.5 animate-spin text-cyan-300" />}
                  {node.status === 'completed' && (
                    <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                  )}
                  {isEscalated && <AlertTriangle className="h-3.5 w-3.5 text-amber-400" />}
                </span>
              </div>

              <div className="truncate font-mono text-[10px] text-slate-400">
                {node.model_id || (node.is_escalation ? 'Dynamic Escalation' : node.node_type)}
              </div>

              <div className="flex items-center justify-between gap-1 font-mono text-[10px]">
                <span className={`rounded border px-1.5 py-0.5 ${palette.badge}`}>
                  {node.latency_ms > 0 ? `${node.latency_ms.toFixed(0)} ms` : node.status}
                </span>
                <span className="text-slate-400">
                  {node.prompt_tokens + node.completion_tokens > 0
                    ? `${node.prompt_tokens + node.completion_tokens} tok`
                    : node.cost_usd > 0
                    ? `$${node.cost_usd.toFixed(5)}`
                    : node.is_escalation
                    ? 'ESCALATED'
                    : 'CPU'}
                </span>
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
};
