import React, { useMemo } from 'react';
import {
  AlertTriangle,
  AudioLines,
  Brain,
  Calculator,
  Check,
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

const NODE_WIDTH = 212;
const NODE_HEIGHT = 90;
const STAGE_GAP_X = 266;
const LANE_GAP_Y = 120;
const PAD_X = 36;
const PAD_Y = 42;

function getBrutalNodeStyle(node: DAGNode) {
  if (node.is_escalation || node.status === 'escalated' || node.node_type === 'verifier') {
    return {
      border: '#FF5436',
      shadow: '#FF5436',
      tagBg: 'bg-[#FF5436] text-white',
      accentText: 'text-[#FF5436]',
    };
  }
  if (node.node_type === 'llm' || node.node_type === 'vision' || node.node_type === 'audio') {
    return {
      border: '#3875F6',
      shadow: '#3875F6',
      tagBg: 'bg-[#3875F6] text-white',
      accentText: 'text-[#3875F6]',
    };
  }
  return {
    border: '#F4F4F0',
    shadow: '#F4F4F0',
    tagBg: 'bg-[#F4F4F0] text-[#09090B]',
    accentText: 'text-[#F4F4F0]',
  };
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

    const totalHeight = Math.max(254, maxLanes * LANE_GAP_Y + PAD_Y * 2);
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
      <div className="dag-grid-bg flex h-[250px] flex-col items-center justify-center rounded-[5px] border-[1.5px] border-dashed border-[#F4F4F0]/35 p-6 text-center">
        <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-[4px] border-[1.5px] border-[#3875F6] bg-[#111116] text-[#3875F6] shadow-[3px_3px_0px_#3875F6]">
          <Cpu className="h-5 w-5" />
        </div>
        <div className="font-display text-sm font-black tracking-wide text-[#F4F4F0] uppercase">
          COMPUTATIONAL GRAPH STANDBY
        </div>
        <p className="mt-1 max-w-md font-mono text-[11px] text-[#9A9AA6]">
          Select a scenario or execute a prompt to synthesize a live multi-model / tool DAG with
          confidence checks and real-time escalation.
        </p>
      </div>
    );
  }

  return (
    <div className="dag-grid-bg overflow-x-auto rounded-[5px] border-[1.5px] border-[#F4F4F0]/40">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#F4F4F0]/25 bg-[#0C0C10] px-4 py-2">
        <div className="flex items-center gap-2.5 font-mono text-[11px] uppercase tracking-wider">
          <span
            className={`h-2.5 w-2.5 ${
              isStreaming ? 'animate-pulse bg-[#3875F6]' : 'bg-[#F4F4F0]'
            }`}
          />
          <span className="font-bold text-[#F4F4F0]">LIVE EXECUTION GRAPH</span>
          <span className="rounded-[3px] border border-[#F4F4F0]/40 px-1.5 py-0.5 text-[10px] text-[#A1A1AA]">
            {nodes.length} NODES · {edges.length} EDGES
          </span>
        </div>
        <div className="flex items-center gap-4 font-mono text-[10px] tracking-wider text-[#A1A1AA] uppercase">
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 bg-[#3875F6]" /> AI / MODEL
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 bg-[#F4F4F0]" /> RAG / TOOL
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 bg-[#FF5436]" /> ESCALATION / VERIFIER
          </span>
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
              id="arrow-brutal-normal"
              markerWidth="8"
              markerHeight="8"
              refX="7"
              refY="3.5"
              orient="auto"
            >
              <polygon points="0 0, 8 3.5, 0 7" fill="#F4F4F0" />
            </marker>
            <marker
              id="arrow-brutal-esc"
              markerWidth="8"
              markerHeight="8"
              refX="7"
              refY="3.5"
              orient="auto"
            >
              <polygon points="0 0, 8 3.5, 0 7" fill="#FF5436" />
            </marker>
          </defs>

          {edges.map((edge) => {
            const src = layout.positions.get(edge.source);
            const dst = layout.positions.get(edge.target);
            if (!src || !dst) return null;
            const x1 = src.x + NODE_WIDTH + 3;
            const y1 = src.y + NODE_HEIGHT / 2;
            const x2 = dst.x - 2;
            const y2 = dst.y + NODE_HEIGHT / 2;
            const midX = (x1 + x2) / 2;
            const d = `M ${x1} ${y1} C ${midX} ${y1}, ${midX} ${y2}, ${x2} ${y2}`;
            const labelX = midX;
            const labelY = (y1 + y2) / 2 - 9;

            return (
              <g key={edge.id}>
                <path
                  d={d}
                  fill="none"
                  stroke={edge.is_escalation ? '#FF5436' : '#F4F4F0'}
                  strokeWidth={edge.is_escalation ? 2.5 : 1.8}
                  strokeOpacity={edge.is_escalation ? 1 : 0.72}
                  className={
                    edge.is_escalation
                      ? 'edge-escalation'
                      : isStreaming
                      ? 'edge-flow'
                      : ''
                  }
                  markerEnd={
                    edge.is_escalation ? 'url(#arrow-brutal-esc)' : 'url(#arrow-brutal-normal)'
                  }
                />
                {edge.label && (
                  <text
                    x={labelX}
                    y={labelY}
                    textAnchor="middle"
                    className="font-mono text-[9.5px] uppercase"
                    fill={edge.is_escalation ? '#FF5436' : '#A1A1AA'}
                  >
                    {edge.label}
                  </text>
                )}
              </g>
            );
          })}
        </svg>

        {/* Neo-Brutalist Interactive Nodes Layer */}
        {nodes.map((node) => {
          const pos = layout.positions.get(node.id);
          if (!pos) return null;
          const style = getBrutalNodeStyle(node);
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
                borderColor: style.border,
                boxShadow: isSelected
                  ? `6px 6px 0px ${style.shadow}`
                  : `4px 4px 0px ${style.shadow}`,
              }}
              className={`absolute flex flex-col justify-between rounded-[5px] border-[1.5px] bg-[#111116] p-2.5 text-left transition-transform duration-150 ${
                isSelected ? '-translate-x-0.5 -translate-y-0.5' : 'hover:-translate-x-0.5 hover:-translate-y-0.5'
              }`}
            >
              <div className="flex items-start justify-between gap-1.5">
                <div className="flex items-center gap-1.5 min-w-0">
                  <NodeIcon type={node.node_type} className={`shrink-0 ${style.accentText}`} />
                  <span className="truncate font-display text-xs font-extrabold uppercase tracking-tight text-[#F4F4F0]">
                    {node.label}
                  </span>
                </div>
                <span className="shrink-0">
                  {isRunning && <Loader2 className="h-3.5 w-3.5 animate-spin text-[#3875F6]" />}
                  {node.status === 'completed' && (
                    <span className="flex h-4 w-4 items-center justify-center rounded-[2px] bg-[#F4F4F0] text-[#09090B]">
                      <Check className="h-3 w-3 stroke-[3]" />
                    </span>
                  )}
                  {isEscalated && <AlertTriangle className="h-4 w-4 text-[#FF5436]" />}
                </span>
              </div>

              <div className="truncate font-mono text-[10px] text-[#9A9AA6]">
                {node.model_id || (node.is_escalation ? 'LIVE ESCALATION' : node.node_type.toUpperCase())}
              </div>

              <div className="flex items-center justify-between gap-1 font-mono text-[10px] font-semibold">
                <span className={`rounded-[3px] px-1.5 py-0.5 uppercase ${style.tagBg}`}>
                  {node.latency_ms > 0 ? `${node.latency_ms.toFixed(0)} ms` : node.status}
                </span>
                <span className="text-[#D4D4D8]">
                  {node.prompt_tokens + node.completion_tokens > 0
                    ? `${node.prompt_tokens + node.completion_tokens} TOK`
                    : node.cost_usd > 0
                    ? `$${node.cost_usd.toFixed(5)}`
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
