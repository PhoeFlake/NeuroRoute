import React, { useRef, useState } from 'react';
import {
  AlertTriangle,
  AudioLines,
  Calculator,
  Database,
  Image as ImageIcon,
  Mic,
  MicOff,
  Play,
  ShieldCheck,
  SlidersHorizontal,
  ThumbsDown,
  ThumbsUp,
  X,
  Zap,
} from 'lucide-react';
import { api, streamInference } from '../api';
import type {
  BudgetConfig,
  ComplexityProfile,
  DAGEdge,
  DAGNode,
  InferenceResponse,
  PipelineMode,
  PolicyState,
  PresetItem,
} from '../types';
import { DAGVisualizer } from './DAGVisualizer';

interface Props {
  presets: PresetItem[];
  onPolicyUpdated: (policy: PolicyState) => void;
  onRunCompleted: () => void;
}

const DEFAULT_BUDGET: BudgetConfig = {
  max_cost_usd: 0.01,
  max_latency_ms: 4500,
  confidence_threshold: 0.78,
  max_escalations: 2,
  allow_verification: true,
  allow_rag: true,
  allow_tools: true,
};

export const InferenceStudio: React.FC<Props> = ({
  presets,
  onPolicyUpdated,
  onRunCompleted,
}) => {
  const [query, setQuery] = useState(
    'According to our Enterprise Cloud SLA policy, what service credit applies when Tier-1 monthly uptime drops to 98.2% on a $48,000 invoice?'
  );
  const [mode, setMode] = useState<PipelineMode>('adaptive');
  const [budget, setBudget] = useState<BudgetConfig>(DEFAULT_BUDGET);
  const [showBudget, setShowBudget] = useState(false);
  const [forceEscalationDemo, setForceEscalationDemo] = useState(false);

  const [imageBase64, setImageBase64] = useState<string | null>(null);
  const [imageMime, setImageMime] = useState<string>('image/png');
  const [imageName, setImageName] = useState<string | null>(null);
  const [audioBase64, setAudioBase64] = useState<string | null>(null);
  const [audioFilename, setAudioFilename] = useState<string | null>(null);
  const [isRecording, setIsRecording] = useState(false);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);

  const [isStreaming, setIsStreaming] = useState(false);
  const [nodes, setNodes] = useState<DAGNode[]>([]);
  const [edges, setEdges] = useState<DAGEdge[]>([]);
  const [complexity, setComplexity] = useState<ComplexityProfile | null>(null);
  const [response, setResponse] = useState<InferenceResponse | null>(null);
  const [selectedNode, setSelectedNode] = useState<DAGNode | null>(null);
  const [escalationBanner, setEscalationBanner] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [feedbackSent, setFeedbackSent] = useState<'up' | 'down' | null>(null);

  const imageInputRef = useRef<HTMLInputElement>(null);
  const audioInputRef = useRef<HTMLInputElement>(null);

  const runInference = async (
    overrideQuery?: string,
    overrideForceEsc?: boolean,
    overrideMode?: PipelineMode
  ) => {
    const activeQuery = (overrideQuery ?? query).trim();
    if (!activeQuery && !audioBase64) return;

    setIsStreaming(true);
    setErrorMsg(null);
    setEscalationBanner(null);
    setFeedbackSent(null);
    setResponse(null);
    setSelectedNode(null);
    setNodes([]);
    setEdges([]);

    try {
      const result = await streamInference(
        {
          query: activeQuery || 'Transcribe and answer this audio query',
          mode: overrideMode ?? mode,
          budget,
          image_base64: imageBase64,
          image_mime_type: imageMime,
          audio_base64: audioBase64,
          audio_filename: audioFilename,
          force_escalation_demo: overrideForceEsc ?? forceEscalationDemo,
        },
        (evt) => {
          if (evt.type === 'dag_initialized') {
            setComplexity(evt.complexity as ComplexityProfile);
            setNodes(evt.nodes as DAGNode[]);
            setEdges(evt.edges as DAGEdge[]);
          } else if (evt.type === 'node_update') {
            const updated = evt.node as DAGNode;
            setNodes((prev) => prev.map((n) => (n.id === updated.id ? updated : n)));
            setSelectedNode((curr) => (curr && curr.id === updated.id ? updated : curr));
          } else if (evt.type === 'dag_escalated') {
            setNodes(evt.nodes as DAGNode[]);
            setEdges(evt.edges as DAGEdge[]);
            setEscalationBanner(String(evt.reason || 'Automatic live escalation triggered!'));
          } else if (evt.type === 'completed' && evt.response) {
            const full = evt.response as InferenceResponse;
            setResponse(full);
            setNodes(full.nodes);
            setEdges(full.edges);
            setComplexity(full.complexity);
          } else if (evt.type === 'error') {
            setErrorMsg(String(evt.message || 'Execution error'));
          }
        }
      );
      if (result) {
        setResponse(result);
        onRunCompleted();
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Request failed');
    } finally {
      setIsStreaming(false);
    }
  };

  const handlePresetClick = (preset: PresetItem) => {
    setQuery(preset.query);
    setForceEscalationDemo(preset.force_escalation_demo);
    setMode('adaptive');
    runInference(preset.query, preset.force_escalation_demo, 'adaptive');
  };

  const handleImageFile = (file: File | undefined) => {
    if (!file) return;
    setImageMime(file.type || 'image/png');
    setImageName(file.name);
    const reader = new FileReader();
    reader.onload = () => setImageBase64(String(reader.result || ''));
    reader.readAsDataURL(file);
  };

  const handleAudioFile = (file: File | undefined) => {
    if (!file) return;
    setAudioFilename(file.name);
    const reader = new FileReader();
    reader.onload = () => setAudioBase64(String(reader.result || ''));
    reader.readAsDataURL(file);
  };

  const toggleRecording = async () => {
    if (isRecording && mediaRecorderRef.current) {
      mediaRecorderRef.current.stop();
      setIsRecording(false);
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      audioChunksRef.current = [];
      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) audioChunksRef.current.push(e.data);
      };
      recorder.onstop = () => {
        const blob = new Blob(audioChunksRef.current, { type: 'audio/webm' });
        setAudioFilename('mic-recording.webm');
        const reader = new FileReader();
        reader.onload = () => setAudioBase64(String(reader.result || ''));
        reader.readAsDataURL(blob);
        stream.getTracks().forEach((t) => t.stop());
      };
      recorder.start();
      mediaRecorderRef.current = recorder;
      setIsRecording(true);
    } catch {
      setErrorMsg('Microphone permission unavailable; upload an audio file instead.');
    }
  };

  const handleFeedback = async (helpful: boolean) => {
    if (!response) return;
    try {
      const policy = await api.submitFeedback(response.run_id, helpful);
      setFeedbackSent(helpful ? 'up' : 'down');
      onPolicyUpdated(policy);
    } catch {
      // ignore
    }
  };

  const activeComplexity = response?.complexity || complexity;

  return (
    <div className="space-y-7">
      {/* SECTION 01: MULTIMODAL PROMPT & SCENARIO ROUTER (Signature White Left-Rail Card) */}
      <div className="brutal-card flex overflow-hidden">
        <div className="hidden sm:flex w-16 shrink-0 flex-col items-center bg-[#F4F4F0] pt-6 font-display text-2xl font-black text-[#09090B]">
          01
        </div>
        <div className="flex-1 p-5 sm:p-6">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="font-display text-xl font-black tracking-tight text-[#F4F4F0] uppercase">
                INPUT &amp; ROUTING COMPOSER
              </h2>
              <p className="mt-0.5 font-mono text-[11px] text-[#9A9AA6]">
                Trigger a preset scenario or submit any text, image, or voice query.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              {(
                [
                  ['adaptive', 'ADAPTIVE DAG'],
                  ['fixed_small', 'FIXED 8B'],
                  ['fixed_large', 'FIXED 120B'],
                ] as const
              ).map(([val, label]) => (
                <button
                  key={val}
                  type="button"
                  onClick={() => setMode(val)}
                  className={`rounded-[4px] border-[1.5px] px-2.5 py-1 font-mono text-[10px] font-bold tracking-wider uppercase transition ${
                    mode === val
                      ? 'border-[#3875F6] bg-[#3875F6] text-white'
                      : 'border-[#F4F4F0]/50 bg-[#09090B] text-[#D4D4D8] hover:border-[#F4F4F0]'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          {/* Preset Scenarios Grid */}
          <div className="mt-4 grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-5">
            {presets.map((p, idx) => {
              const accentClass =
                p.id === 'preset-escalate' || p.id === 'preset-highrisk'
                  ? 'border-[#FF5436] hover:shadow-[3px_3px_0px_#FF5436]'
                  : idx === 1 || idx === 2
                  ? 'border-[#3875F6] hover:shadow-[3px_3px_0px_#3875F6]'
                  : 'border-[#F4F4F0]/75 hover:shadow-[3px_3px_0px_#F4F4F0]';
              const tagClass =
                p.id === 'preset-escalate' || p.id === 'preset-highrisk'
                  ? 'bg-[#FF5436] text-white'
                  : idx === 1 || idx === 2
                  ? 'bg-[#3875F6] text-white'
                  : 'bg-[#F4F4F0] text-[#09090B]';
              return (
                <button
                  key={p.id}
                  type="button"
                  disabled={isStreaming}
                  onClick={() => handlePresetClick(p)}
                  className={`flex flex-col justify-between rounded-[5px] border-[1.5px] bg-[#0B0B0F] p-2.5 text-left transition hover:-translate-x-0.5 hover:-translate-y-0.5 disabled:opacity-50 ${accentClass}`}
                >
                  <div className="flex items-center justify-between gap-1">
                    <span className="font-display text-xs font-extrabold uppercase text-[#F4F4F0]">
                      {p.title}
                    </span>
                    <Play className="h-3 w-3 shrink-0 text-[#A1A1AA]" />
                  </div>
                  <span
                    className={`mt-2 inline-block self-start rounded-[3px] px-1.5 py-0.5 font-mono text-[9.5px] font-bold ${tagClass}`}
                  >
                    {p.badge}
                  </span>
                </button>
              );
            })}
          </div>

          {/* Prompt Textarea */}
          <textarea
            rows={3}
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setForceEscalationDemo(false);
            }}
            placeholder="Enter prompt (general QA, internal SLA/financial RAG, math calculation, high-risk clinical triage, or attach image/audio)..."
            className="mt-4 w-full resize-none rounded-[5px] border-[1.5px] border-[#F4F4F0]/60 bg-[#09090B] px-3.5 py-2.5 text-sm text-[#F4F4F0] placeholder-[#71717A] focus:border-[#3875F6] focus:outline-none"
          />

          {/* Attachments & Execute Bar */}
          <div className="mt-3.5 flex flex-wrap items-center justify-between gap-2.5">
            <div className="flex flex-wrap items-center gap-2">
              <input
                ref={imageInputRef}
                type="file"
                accept="image/*"
                className="hidden"
                onChange={(e) => handleImageFile(e.target.files?.[0])}
              />
              <input
                ref={audioInputRef}
                type="file"
                accept="audio/*"
                className="hidden"
                onChange={(e) => handleAudioFile(e.target.files?.[0])}
              />
              <button
                type="button"
                onClick={() => imageInputRef.current?.click()}
                className="brutal-btn-white flex items-center gap-1.5 px-2.5 py-1.5 font-mono text-[10.5px] font-semibold uppercase text-[#F4F4F0]"
              >
                <ImageIcon className="h-3.5 w-3.5 text-[#3875F6]" />
                IMAGE
              </button>
              <button
                type="button"
                onClick={() => audioInputRef.current?.click()}
                className="brutal-btn-white flex items-center gap-1.5 px-2.5 py-1.5 font-mono text-[10.5px] font-semibold uppercase text-[#F4F4F0]"
              >
                <AudioLines className="h-3.5 w-3.5 text-[#3875F6]" />
                AUDIO
              </button>
              <button
                type="button"
                onClick={toggleRecording}
                className={`flex items-center gap-1.5 px-2.5 py-1.5 font-mono text-[10.5px] font-semibold uppercase ${
                  isRecording
                    ? 'brutal-btn-orange text-[#FF5436]'
                    : 'brutal-btn-white text-[#F4F4F0]'
                }`}
              >
                {isRecording ? <MicOff className="h-3.5 w-3.5" /> : <Mic className="h-3.5 w-3.5" />}
                {isRecording ? 'STOP MIC' : 'VOICE'}
              </button>
              <button
                type="button"
                onClick={() => setShowBudget((s) => !s)}
                className={`flex items-center gap-1.5 rounded-[5px] border-[1.5px] px-2.5 py-1.5 font-mono text-[10.5px] font-semibold uppercase ${
                  showBudget
                    ? 'border-[#3875F6] bg-[#3875F6] text-white'
                    : 'border-[#F4F4F0]/60 bg-[#09090B] text-[#D4D4D8] hover:border-[#F4F4F0]'
                }`}
              >
                <SlidersHorizontal className="h-3.5 w-3.5" />
                BUDGET / SLA
              </button>

              {imageName && (
                <span className="flex items-center gap-1 rounded-[3px] bg-[#3875F6] px-2 py-1 font-mono text-[10px] font-bold text-white">
                  IMG: {imageName.slice(0, 16)}
                  <button
                    type="button"
                    onClick={() => {
                      setImageBase64(null);
                      setImageName(null);
                    }}
                  >
                    <X className="h-3 w-3" />
                  </button>
                </span>
              )}
              {audioFilename && (
                <span className="flex items-center gap-1 rounded-[3px] bg-[#3875F6] px-2 py-1 font-mono text-[10px] font-bold text-white">
                  AUD: {audioFilename.slice(0, 16)}
                  <button
                    type="button"
                    onClick={() => {
                      setAudioBase64(null);
                      setAudioFilename(null);
                    }}
                  >
                    <X className="h-3 w-3" />
                  </button>
                </span>
              )}
            </div>

            <button
              type="button"
              disabled={isStreaming}
              onClick={() => runInference()}
              className="brutal-btn-blue flex items-center gap-2 bg-[#3875F6] px-5 py-2 font-mono text-xs font-bold tracking-widest text-white uppercase disabled:opacity-50"
            >
              <Zap className="h-3.5 w-3.5" />
              {isStreaming ? 'EXECUTING DAG...' : 'ROUTE & EXECUTE'}
            </button>
          </div>

          {showBudget && (
            <div className="mt-4 grid grid-cols-1 gap-4 rounded-[5px] border-[1.5px] border-[#3875F6] bg-[#09090B] p-4 sm:grid-cols-2 lg:grid-cols-4">
              <div>
                <label className="flex justify-between font-mono text-[10.5px] uppercase text-[#A1A1AA]">
                  <span>CONFIDENCE GUARD</span>
                  <span className="font-bold text-[#3875F6]">
                    {(budget.confidence_threshold * 100).toFixed(0)}%
                  </span>
                </label>
                <input
                  type="range"
                  min={0.5}
                  max={0.95}
                  step={0.01}
                  value={budget.confidence_threshold}
                  onChange={(e) =>
                    setBudget({ ...budget, confidence_threshold: Number(e.target.value) })
                  }
                  className="mt-2 w-full accent-[#3875F6]"
                />
              </div>
              <div>
                <label className="flex justify-between font-mono text-[10.5px] uppercase text-[#A1A1AA]">
                  <span>MAX COST CAP</span>
                  <span className="font-bold text-[#F4F4F0]">
                    ${budget.max_cost_usd.toFixed(4)}
                  </span>
                </label>
                <input
                  type="range"
                  min={0.0005}
                  max={0.03}
                  step={0.0005}
                  value={budget.max_cost_usd}
                  onChange={(e) => setBudget({ ...budget, max_cost_usd: Number(e.target.value) })}
                  className="mt-2 w-full accent-[#F4F4F0]"
                />
              </div>
              <div>
                <label className="flex justify-between font-mono text-[10.5px] uppercase text-[#A1A1AA]">
                  <span>LATENCY SLA</span>
                  <span className="font-bold text-[#FF5436]">{budget.max_latency_ms} MS</span>
                </label>
                <input
                  type="range"
                  min={500}
                  max={10000}
                  step={250}
                  value={budget.max_latency_ms}
                  onChange={(e) =>
                    setBudget({ ...budget, max_latency_ms: Number(e.target.value) })
                  }
                  className="mt-2 w-full accent-[#FF5436]"
                />
              </div>
              <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] uppercase text-[#F4F4F0]">
                <label className="flex items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={budget.allow_rag}
                    onChange={(e) => setBudget({ ...budget, allow_rag: e.target.checked })}
                    className="accent-[#3875F6]"
                  />
                  RAG
                </label>
                <label className="flex items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={budget.allow_tools}
                    onChange={(e) => setBudget({ ...budget, allow_tools: e.target.checked })}
                    className="accent-[#3875F6]"
                  />
                  TOOLS
                </label>
                <label className="flex items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={budget.allow_verification}
                    onChange={(e) =>
                      setBudget({ ...budget, allow_verification: e.target.checked })
                    }
                    className="accent-[#FF5436]"
                  />
                  VERIFIER
                </label>
              </div>
            </div>
          )}
        </div>
      </div>

      {errorMsg && (
        <div className="brutal-card-orange px-4 py-3 font-mono text-xs text-[#FF5436]">
          ERROR // {errorMsg}
        </div>
      )}

      {escalationBanner && (
        <div className="brutal-card-orange flex items-center gap-3 px-4 py-3">
          <AlertTriangle className="h-4 w-4 shrink-0 text-[#FF5436]" />
          <div className="font-mono text-xs text-[#F4F4F0]">
            <span className="mr-2 rounded-[3px] bg-[#FF5436] px-1.5 py-0.5 font-bold text-white uppercase">
              AUTO-ESCALATION
            </span>
            {escalationBanner}
          </div>
        </div>
      )}

      {/* SECTION 02: LIVE COMPUTATIONAL DAG CANVAS */}
      <div className="brutal-card flex overflow-hidden">
        <div className="hidden sm:flex w-16 shrink-0 flex-col items-center bg-[#F4F4F0] pt-6 font-display text-2xl font-black text-[#09090B]">
          02
        </div>
        <div className="min-w-0 flex-1 p-5 sm:p-6">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="font-display text-xl font-black tracking-tight text-[#F4F4F0] uppercase">
                MODEL / TOOL GRAPH EXECUTION
              </h2>
              <p className="mt-0.5 font-mono text-[11px] text-[#9A9AA6]">
                Click any executed node to inspect latency, token footprint, and USD cost.
              </p>
            </div>
            {response && (
              <span className="rounded-[4px] border border-[#3875F6] bg-[#3875F6]/15 px-2.5 py-1 font-mono text-[10px] font-bold uppercase text-[#F4F4F0]">
                {response.metrics.stopping_reason}
              </span>
            )}
          </div>

          <DAGVisualizer
            nodes={nodes}
            edges={edges}
            selectedNodeId={selectedNode?.id || null}
            onSelectNode={setSelectedNode}
            isStreaming={isStreaming}
          />

          {selectedNode && (
            <div className="mt-4 brutal-card-blue p-4">
              <div className="flex items-center justify-between">
                <div>
                  <span className="rounded-[3px] bg-[#3875F6] px-2 py-0.5 font-mono text-[10px] font-bold uppercase text-white">
                    NODE INSPECTOR · {selectedNode.node_type}
                  </span>
                  <h4 className="mt-1.5 font-display text-base font-black uppercase text-[#F4F4F0]">
                    {selectedNode.label}
                  </h4>
                </div>
                <button
                  type="button"
                  onClick={() => setSelectedNode(null)}
                  className="rounded-[4px] border border-[#F4F4F0]/40 p-1 text-[#F4F4F0] hover:border-[#F4F4F0]"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
              <div className="mt-3 grid grid-cols-2 gap-2.5 font-mono text-xs sm:grid-cols-4">
                <div className="rounded-[4px] border border-[#F4F4F0]/25 bg-[#09090B] p-2.5">
                  <div className="text-[10px] text-[#8E8E9B]">MODEL / ENGINE</div>
                  <div className="mt-0.5 truncate text-[#F4F4F0]">
                    {selectedNode.model_id || 'LOCAL CPU'}
                  </div>
                </div>
                <div className="rounded-[4px] border border-[#F4F4F0]/25 bg-[#09090B] p-2.5">
                  <div className="text-[10px] text-[#8E8E9B]">LATENCY</div>
                  <div className="mt-0.5 font-bold text-[#3875F6]">
                    {selectedNode.latency_ms.toFixed(1)} MS
                  </div>
                </div>
                <div className="rounded-[4px] border border-[#F4F4F0]/25 bg-[#09090B] p-2.5">
                  <div className="text-[10px] text-[#8E8E9B]">TOKENS (IN / OUT)</div>
                  <div className="mt-0.5 text-[#F4F4F0]">
                    {selectedNode.prompt_tokens} / {selectedNode.completion_tokens}
                  </div>
                </div>
                <div className="rounded-[4px] border border-[#F4F4F0]/25 bg-[#09090B] p-2.5">
                  <div className="text-[10px] text-[#8E8E9B]">USD COST</div>
                  <div className="mt-0.5 font-bold text-[#F4F4F0]">
                    ${selectedNode.cost_usd.toFixed(6)}
                  </div>
                </div>
              </div>
              {selectedNode.output_preview && (
                <div className="mt-2.5 rounded-[4px] border border-[#F4F4F0]/20 bg-[#09090B] p-2.5 font-mono text-[11px] text-[#D4D4D8]">
                  {selectedNode.output_preview}
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      {/* SECTION 03: SYNTHESIZED OUTPUT & TELEMETRY */}
      {(response || activeComplexity) && (
        <div className="brutal-card flex overflow-hidden">
          <div className="hidden sm:flex w-16 shrink-0 flex-col items-center bg-[#F4F4F0] pt-6 font-display text-2xl font-black text-[#09090B]">
            03
          </div>
          <div className="flex-1 p-5 sm:p-6">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
              <h2 className="font-display text-xl font-black tracking-tight text-[#F4F4F0] uppercase">
                OUTPUT, CONFIDENCE &amp; COST TELEMETRY
              </h2>
              {response && (
                <div className="flex items-center gap-2 font-mono text-[10px] uppercase">
                  <span className="text-[#8E8E9B]">TRAIN SELF-OPTIMIZER:</span>
                  <button
                    type="button"
                    onClick={() => handleFeedback(true)}
                    className={`rounded-[4px] border-[1.5px] p-1.5 transition ${
                      feedbackSent === 'up'
                        ? 'border-[#3875F6] bg-[#3875F6] text-white'
                        : 'border-[#F4F4F0]/50 text-[#F4F4F0] hover:border-[#3875F6]'
                    }`}
                    title="Reinforce routing efficiency"
                  >
                    <ThumbsUp className="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => handleFeedback(false)}
                    className={`rounded-[4px] border-[1.5px] p-1.5 transition ${
                      feedbackSent === 'down'
                        ? 'border-[#FF5436] bg-[#FF5436] text-white'
                        : 'border-[#F4F4F0]/50 text-[#F4F4F0] hover:border-[#FF5436]'
                    }`}
                    title="Tighten complexity & confidence thresholds"
                  >
                    <ThumbsDown className="h-3.5 w-3.5" />
                  </button>
                </div>
              )}
            </div>

            {response && (
              <div className="mb-5 grid grid-cols-2 gap-3.5 lg:grid-cols-4">
                <div className="brutal-card-blue p-3.5">
                  <div className="font-mono text-[10px] tracking-wider text-[#9A9AA6] uppercase">
                    END-TO-END LATENCY
                  </div>
                  <div className="mt-1 font-display text-2xl font-black text-[#F4F4F0]">
                    {response.metrics.total_latency_ms.toFixed(0)} ms
                  </div>
                  <div className="mt-1 font-mono text-[10px] font-bold text-[#3875F6]">
                    {response.metrics.latency_savings_pct > 0
                      ? `-${response.metrics.latency_savings_pct}% VS FIXED LARGE`
                      : 'MONOLITHIC BASELINE'}
                  </div>
                </div>

                <div className="brutal-card-sm p-3.5">
                  <div className="font-mono text-[10px] tracking-wider text-[#9A9AA6] uppercase">
                    INFERENCE COST
                  </div>
                  <div className="mt-1 font-display text-2xl font-black text-[#F4F4F0]">
                    ${response.metrics.total_cost_usd.toFixed(5)}
                  </div>
                  <div className="mt-1 font-mono text-[10px] font-bold text-[#F4F4F0]">
                    {response.metrics.cost_savings_pct > 0
                      ? `-${response.metrics.cost_savings_pct}% COST SAVED`
                      : 'MONOLITHIC BASELINE'}
                  </div>
                </div>

                <div className="brutal-card-sm p-3.5">
                  <div className="font-mono text-[10px] tracking-wider text-[#9A9AA6] uppercase">
                    TOTAL TOKENS
                  </div>
                  <div className="mt-1 font-display text-2xl font-black text-[#F4F4F0]">
                    {response.metrics.total_tokens.toLocaleString()}
                  </div>
                  <div className="mt-1 font-mono text-[10px] text-[#9A9AA6]">
                    {response.metrics.total_prompt_tokens} IN ·{' '}
                    {response.metrics.total_completion_tokens} OUT
                  </div>
                </div>

                <div
                  className={
                    response.metrics.escalations_triggered > 0
                      ? 'brutal-card-orange p-3.5'
                      : 'brutal-card-blue p-3.5'
                  }
                >
                  <div className="font-mono text-[10px] tracking-wider text-[#9A9AA6] uppercase">
                    CONFIDENCE SCORE
                  </div>
                  <div className="mt-1 font-display text-2xl font-black text-[#F4F4F0]">
                    {(response.confidence.score * 100).toFixed(1)}%
                  </div>
                  <div
                    className={`mt-1 font-mono text-[10px] font-bold uppercase ${
                      response.metrics.escalations_triggered > 0
                        ? 'text-[#FF5436]'
                        : 'text-[#3875F6]'
                    }`}
                  >
                    {response.metrics.escalations_triggered > 0
                      ? `ESCALATED ${response.metrics.escalations_triggered}X`
                      : 'EARLY TERMINATION'}
                  </div>
                </div>
              </div>
            )}

            {/* 3-Track Inspired Split: Answer vs Complexity vs Confidence */}
            <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
              <div className="space-y-4 lg:col-span-8">
                {response && (
                  <div className="rounded-[5px] border-[1.5px] border-[#F4F4F0]/50 bg-[#09090B] p-5">
                    <span className="inline-block rounded-[3px] bg-[#F4F4F0] px-2 py-0.5 font-mono text-[10px] font-bold text-[#09090B] uppercase">
                      FINAL SYNTHESIZED ANSWER
                    </span>
                    <div className="mt-3 whitespace-pre-wrap text-sm leading-relaxed text-[#F4F4F0]">
                      {response.answer}
                    </div>

                    {response.tool_results.length > 0 && (
                      <div className="mt-4 rounded-[5px] border-[1.5px] border-[#3875F6] bg-[#111116] p-3">
                        <div className="mb-1.5 flex items-center gap-1.5 font-mono text-[10.5px] font-bold uppercase text-[#3875F6]">
                          <Calculator className="h-3.5 w-3.5" />
                          SANDBOXED AST TOOL OUTPUT
                        </div>
                        {response.tool_results.map((t, idx) => (
                          <div key={idx} className="font-mono text-xs text-[#F4F4F0]">
                            ▪ {t.tool_name}({t.expression}) →{' '}
                            <span className="font-bold text-[#3875F6]">{t.result}</span>{' '}
                            <span className="text-[#8E8E9B]">({t.latency_ms}ms)</span>
                          </div>
                        ))}
                      </div>
                    )}

                    {response.rag_chunks.length > 0 && (
                      <div className="mt-3 rounded-[5px] border-[1.5px] border-[#F4F4F0]/60 bg-[#111116] p-3">
                        <div className="mb-2 flex items-center gap-1.5 font-mono text-[10.5px] font-bold uppercase text-[#F4F4F0]">
                          <Database className="h-3.5 w-3.5" />
                          RETRIEVED RAG EVIDENCE ({response.rag_chunks.length})
                        </div>
                        <div className="space-y-2">
                          {response.rag_chunks.map((c, idx) => (
                            <div
                              key={idx}
                              className="rounded-[4px] border border-[#F4F4F0]/20 bg-[#09090B] p-2.5 text-xs"
                            >
                              <div className="flex items-center justify-between gap-2">
                                <span className="font-semibold text-[#F4F4F0]">▪ {c.title}</span>
                                <span className="rounded-[3px] bg-[#3875F6] px-1.5 py-0.5 font-mono text-[10px] font-bold text-white">
                                  COSINE {c.similarity.toFixed(2)}
                                </span>
                              </div>
                              <p className="mt-1 text-[#A1A1AA]">{c.chunk_text}</p>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    {response.verification && (
                      <div className="mt-3 rounded-[5px] border-[1.5px] border-[#FF5436] bg-[#111116] p-3">
                        <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[10.5px]">
                          <span className="flex items-center gap-1.5 font-bold uppercase text-[#FF5436]">
                            <ShieldCheck className="h-3.5 w-3.5" />
                            CROSS-MODEL VERIFIER ({response.verification.verifier_model})
                          </span>
                          <span className="rounded-[3px] bg-[#FF5436] px-2 py-0.5 font-bold text-white uppercase">
                            {response.verification.verdict} ·{' '}
                            {(response.verification.confidence_after * 100).toFixed(0)}%
                          </span>
                        </div>
                        <p className="mt-1.5 text-xs text-[#D4D4D8]">
                          {response.verification.critique}
                        </p>
                      </div>
                    )}
                  </div>
                )}
              </div>

              <div className="space-y-4 lg:col-span-4">
                {activeComplexity && (
                  <div className="rounded-[5px] border-[1.5px] border-[#3875F6] bg-[#09090B] p-4 shadow-[4px_4px_0px_#3875F6]">
                    <div className="flex items-center justify-between">
                      <span className="rounded-[3px] bg-[#3875F6] px-2 py-0.5 font-mono text-[10px] font-bold uppercase text-white">
                        COMPLEXITY PROFILE
                      </span>
                      <span className="font-mono text-[10px] text-[#A1A1AA]">
                        {activeComplexity.estimator_latency_ms.toFixed(1)} MS
                      </span>
                    </div>

                    <div className="mt-3 flex items-baseline justify-between">
                      <span className="font-mono text-[11px] uppercase text-[#A1A1AA]">SCORE</span>
                      <span className="font-display text-2xl font-black text-[#F4F4F0]">
                        {(activeComplexity.complexity_score * 100).toFixed(0)}/100
                      </span>
                    </div>
                    <div className="mt-1.5 h-2.5 border border-[#F4F4F0]/40 bg-[#111116]">
                      <div
                        className="h-full bg-[#3875F6] transition-all duration-300"
                        style={{ width: `${activeComplexity.complexity_score * 100}%` }}
                      />
                    </div>

                    <div className="mt-3 grid grid-cols-2 gap-2 font-mono text-[10.5px]">
                      <div className="border border-[#F4F4F0]/20 bg-[#111116] p-2">
                        <div className="text-[#8E8E9B]">DOMAIN</div>
                        <div className="mt-0.5 font-bold uppercase text-[#F4F4F0]">
                          {activeComplexity.domain}
                        </div>
                      </div>
                      <div className="border border-[#F4F4F0]/20 bg-[#111116] p-2">
                        <div className="text-[#8E8E9B]">RISK</div>
                        <div
                          className={`mt-0.5 font-bold uppercase ${
                            activeComplexity.risk_level === 'high'
                              ? 'text-[#FF5436]'
                              : 'text-[#3875F6]'
                          }`}
                        >
                          {activeComplexity.risk_level}
                        </div>
                      </div>
                    </div>

                    <ul className="mt-3 space-y-1.5 text-xs text-[#D4D4D8]">
                      {activeComplexity.reasoning_signals.map((sig, i) => (
                        <li key={i} className="flex items-start gap-2">
                          <span className="mt-1.5 h-1.5 w-1.5 shrink-0 bg-[#F4F4F0]" />
                          <span>{sig}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                {response && (
                  <div className="rounded-[5px] border-[1.5px] border-[#FF5436] bg-[#09090B] p-4 shadow-[4px_4px_0px_#FF5436]">
                    <div className="flex items-center justify-between">
                      <span className="rounded-[3px] bg-[#FF5436] px-2 py-0.5 font-mono text-[10px] font-bold uppercase text-white">
                        CONFIDENCE CHECK
                      </span>
                      <span className="font-mono text-[10px] font-bold uppercase text-[#F4F4F0]">
                        {response.confidence.passed ? 'PASSED' : response.confidence.action}
                      </span>
                    </div>

                    <div className="mt-3 space-y-2.5">
                      {Object.entries(response.confidence.signals).map(([key, val]) => (
                        <div key={key}>
                          <div className="flex justify-between font-mono text-[10.5px] uppercase">
                            <span className="text-[#A1A1AA]">{key.replace(/_/g, ' ')}</span>
                            <span className="font-bold text-[#F4F4F0]">
                              {(val * 100).toFixed(0)}%
                            </span>
                          </div>
                          <div className="mt-1 h-2 border border-[#F4F4F0]/30 bg-[#111116]">
                            <div
                              className={`h-full ${val >= 0.78 ? 'bg-[#3875F6]' : 'bg-[#FF5436]'}`}
                              style={{ width: `${Math.min(100, val * 100)}%` }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>

                    <p className="mt-3 border-t border-[#F4F4F0]/20 pt-2.5 font-mono text-[10.5px] leading-relaxed text-[#A1A1AA]">
                      {response.confidence.rationale}
                    </p>
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
