import React, { useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  AudioLines,
  Calculator,
  CheckCircle2,
  Clock,
  Coins,
  Database,
  Image as ImageIcon,
  Mic,
  MicOff,
  Play,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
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

  // Multimodal attachments
  const [imageBase64, setImageBase64] = useState<string | null>(null);
  const [imageMime, setImageMime] = useState<string>('image/png');
  const [imageName, setImageName] = useState<string | null>(null);
  const [audioBase64, setAudioBase64] = useState<string | null>(null);
  const [audioFilename, setAudioFilename] = useState<string | null>(null);
  const [isRecording, setIsRecording] = useState(false);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);

  // Live streaming execution state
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
      setErrorMsg('Microphone permission unavailable; you can upload an audio file instead.');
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
    <div className="space-y-5">
      {/* One-Click Demo Scenarios */}
      <div className="rounded-2xl border border-slate-800/80 bg-[#0b101d]/90 p-3.5">
        <div className="mb-2.5 flex items-center justify-between">
          <span className="flex items-center gap-1.5 font-mono text-[11px] font-medium uppercase tracking-wider text-slate-400">
            <Sparkles className="h-3.5 w-3.5 text-cyan-400" />
            One-Click Adaptive Routing Scenarios
          </span>
          <span className="text-[11px] text-slate-500">
            Watch the DAG adapt from 120ms small-path to multi-model verified escalation
          </span>
        </div>
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-5">
          {presets.map((p) => (
            <button
              key={p.id}
              type="button"
              disabled={isStreaming}
              onClick={() => handlePresetClick(p)}
              className="group flex flex-col justify-between rounded-xl border border-slate-800 bg-[#0f172a]/70 p-2.5 text-left transition hover:border-cyan-500/50 hover:bg-slate-900 disabled:opacity-50"
            >
              <div className="flex items-center justify-between gap-1">
                <span className="text-xs font-semibold text-slate-100 group-hover:text-cyan-300">
                  {p.title}
                </span>
                <Play className="h-3 w-3 text-slate-500 group-hover:text-cyan-400" />
              </div>
              <span className="mt-1 inline-block font-mono text-[10px] text-cyan-400/90">
                {p.badge}
              </span>
            </button>
          ))}
        </div>
      </div>

      {/* Multimodal Prompt Composer */}
      <div className="rounded-2xl border border-slate-800/90 bg-[#0b101d] p-4 shadow-xl">
        <div className="flex flex-wrap items-center justify-between gap-2 pb-3">
          <div className="flex items-center gap-1.5 rounded-lg border border-slate-800 bg-[#070b15] p-1">
            {(
              [
                ['adaptive', 'NeuroRoute Adaptive'],
                ['fixed_small', 'Fixed Small (8B)'],
                ['fixed_large', 'Fixed Large (120B+RAG+Ver)'],
              ] as const
            ).map(([val, label]) => (
              <button
                key={val}
                type="button"
                onClick={() => setMode(val)}
                className={`rounded-md px-2.5 py-1 text-xs font-medium transition ${
                  mode === val
                    ? 'bg-cyan-500/20 text-cyan-300 ring-1 ring-cyan-500/40'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setShowBudget((s) => !s)}
              className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
                showBudget
                  ? 'border-cyan-500/40 bg-cyan-500/10 text-cyan-300'
                  : 'border-slate-800 bg-[#070b15] text-slate-300 hover:border-slate-700'
              }`}
            >
              <SlidersHorizontal className="h-3.5 w-3.5" />
              Budget &amp; SLA Controls
            </button>
          </div>
        </div>

        <textarea
          rows={3}
          value={query}
          onChange={(e) => {
            setQuery(e.target.value);
            setForceEscalationDemo(false);
          }}
          placeholder="Ask anything — simple QA, internal SLA/financial RAG lookup, math calculation, high-risk clinical analysis, or attach an image/audio..."
          className="w-full resize-none rounded-xl border border-slate-800 bg-[#070b15] px-3.5 py-2.5 text-sm text-slate-100 placeholder-slate-500 focus:border-cyan-500/60 focus:outline-none"
        />

        {/* Attachments & Action Bar */}
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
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
              className="flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/80 px-2.5 py-1.5 text-xs text-slate-300 hover:border-fuchsia-500/40 hover:text-fuchsia-300"
            >
              <ImageIcon className="h-3.5 w-3.5" />
              Attach Image (Vision)
            </button>
            <button
              type="button"
              onClick={() => audioInputRef.current?.click()}
              className="flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/80 px-2.5 py-1.5 text-xs text-slate-300 hover:border-sky-500/40 hover:text-sky-300"
            >
              <AudioLines className="h-3.5 w-3.5" />
              Upload Audio (Whisper)
            </button>
            <button
              type="button"
              onClick={toggleRecording}
              className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs transition ${
                isRecording
                  ? 'border-rose-500 bg-rose-500/20 text-rose-300 animate-pulse'
                  : 'border-slate-800 bg-slate-900/80 text-slate-300 hover:border-sky-500/40'
              }`}
            >
              {isRecording ? <MicOff className="h-3.5 w-3.5" /> : <Mic className="h-3.5 w-3.5" />}
              {isRecording ? 'Stop Recording' : 'Record Voice'}
            </button>

            {imageName && (
              <span className="flex items-center gap-1 rounded-full border border-fuchsia-500/40 bg-fuchsia-500/10 px-2.5 py-1 font-mono text-[11px] text-fuchsia-300">
                IMG: {imageName.slice(0, 18)}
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
              <span className="flex items-center gap-1 rounded-full border border-sky-500/40 bg-sky-500/10 px-2.5 py-1 font-mono text-[11px] text-sky-300">
                AUD: {audioFilename.slice(0, 18)}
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
            className="flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 px-5 py-2 text-xs font-semibold text-white shadow-lg shadow-cyan-500/20 transition hover:brightness-110 disabled:opacity-50"
          >
            <Zap className="h-3.5 w-3.5" />
            {isStreaming ? 'Routing & Executing DAG...' : 'Route & Execute'}
          </button>
        </div>

        {/* Collapsible Budget & SLA Drawer */}
        {showBudget && (
          <div className="mt-4 grid grid-cols-1 gap-4 rounded-xl border border-slate-800 bg-[#070b15] p-3.5 sm:grid-cols-2 lg:grid-cols-4">
            <div>
              <label className="flex justify-between font-mono text-[11px] text-slate-400">
                <span>Confidence Guard</span>
                <span className="text-cyan-300">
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
                className="mt-1.5 w-full accent-cyan-400"
              />
            </div>
            <div>
              <label className="flex justify-between font-mono text-[11px] text-slate-400">
                <span>Max Cost Ceiling</span>
                <span className="text-emerald-300">${budget.max_cost_usd.toFixed(4)}</span>
              </label>
              <input
                type="range"
                min={0.0005}
                max={0.03}
                step={0.0005}
                value={budget.max_cost_usd}
                onChange={(e) => setBudget({ ...budget, max_cost_usd: Number(e.target.value) })}
                className="mt-1.5 w-full accent-emerald-400"
              />
            </div>
            <div>
              <label className="flex justify-between font-mono text-[11px] text-slate-400">
                <span>Latency SLA Cap</span>
                <span className="text-amber-300">{budget.max_latency_ms} ms</span>
              </label>
              <input
                type="range"
                min={500}
                max={10000}
                step={250}
                value={budget.max_latency_ms}
                onChange={(e) => setBudget({ ...budget, max_latency_ms: Number(e.target.value) })}
                className="mt-1.5 w-full accent-amber-400"
              />
            </div>
            <div className="flex flex-wrap items-center gap-3 text-xs text-slate-300">
              <label className="flex items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={budget.allow_rag}
                  onChange={(e) => setBudget({ ...budget, allow_rag: e.target.checked })}
                  className="accent-cyan-400"
                />
                RAG
              </label>
              <label className="flex items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={budget.allow_tools}
                  onChange={(e) => setBudget({ ...budget, allow_tools: e.target.checked })}
                  className="accent-cyan-400"
                />
                Tools
              </label>
              <label className="flex items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={budget.allow_verification}
                  onChange={(e) => setBudget({ ...budget, allow_verification: e.target.checked })}
                  className="accent-cyan-400"
                />
                Verifier
              </label>
            </div>
          </div>
        )}
      </div>

      {errorMsg && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-950/30 px-4 py-2.5 text-xs text-rose-200">
          {errorMsg}
        </div>
      )}

      {escalationBanner && (
        <div className="flex items-center gap-2.5 rounded-xl border border-amber-500/50 bg-amber-950/30 px-4 py-2.5 text-xs text-amber-200">
          <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
          <div>
            <span className="font-semibold text-amber-300">Automatic Live Escalation Triggered: </span>
            {escalationBanner}
          </div>
        </div>
      )}

      {/* Live DAG Canvas */}
      <DAGVisualizer
        nodes={nodes}
        edges={edges}
        selectedNodeId={selectedNode?.id || null}
        onSelectNode={setSelectedNode}
        isStreaming={isStreaming}
      />

      {/* Selected Node Inspector */}
      {selectedNode && (
        <div className="rounded-2xl border border-cyan-500/30 bg-[#0b1222] p-4">
          <div className="flex items-center justify-between">
            <div>
              <span className="font-mono text-[10px] uppercase tracking-wider text-cyan-400">
                Node Inspector · {selectedNode.node_type}
              </span>
              <h4 className="text-sm font-semibold text-slate-100">{selectedNode.label}</h4>
            </div>
            <button
              type="button"
              onClick={() => setSelectedNode(null)}
              className="rounded-lg p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
          <div className="mt-3 grid grid-cols-2 gap-2.5 font-mono text-xs sm:grid-cols-4">
            <div className="rounded-lg bg-[#070b15] p-2.5">
              <div className="text-[10px] text-slate-500">MODEL / ENGINE</div>
              <div className="truncate text-slate-200">{selectedNode.model_id || 'Local CPU'}</div>
            </div>
            <div className="rounded-lg bg-[#070b15] p-2.5">
              <div className="text-[10px] text-slate-500">LATENCY</div>
              <div className="text-cyan-300">{selectedNode.latency_ms.toFixed(1)} ms</div>
            </div>
            <div className="rounded-lg bg-[#070b15] p-2.5">
              <div className="text-[10px] text-slate-500">TOKENS (IN / OUT)</div>
              <div className="text-slate-200">
                {selectedNode.prompt_tokens} / {selectedNode.completion_tokens}
              </div>
            </div>
            <div className="rounded-lg bg-[#070b15] p-2.5">
              <div className="text-[10px] text-slate-500">NODE COST</div>
              <div className="text-emerald-300">${selectedNode.cost_usd.toFixed(6)}</div>
            </div>
          </div>
          {selectedNode.output_preview && (
            <div className="mt-2.5 rounded-lg bg-[#070b15] p-2.5 font-mono text-[11px] text-slate-300">
              {selectedNode.output_preview}
            </div>
          )}
        </div>
      )}

      {/* Metrics Strip & Final Output Grid */}
      {(response || activeComplexity) && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          {/* Left: Final Answer + Evidence */}
          <div className="space-y-4 lg:col-span-8">
            {response && (
              <>
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <div className="rounded-xl border border-slate-800 bg-[#0b101d] p-3">
                    <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
                      <Clock className="h-3.5 w-3.5 text-cyan-400" />
                      End-to-End Latency
                    </div>
                    <div className="mt-1 font-mono text-lg font-semibold text-slate-100">
                      {response.metrics.total_latency_ms.toFixed(0)} ms
                    </div>
                    <div className="font-mono text-[10px] text-emerald-400">
                      {response.metrics.latency_savings_pct > 0
                        ? `-${response.metrics.latency_savings_pct}% vs Fixed Large`
                        : 'Monolithic baseline'}
                    </div>
                  </div>
                  <div className="rounded-xl border border-slate-800 bg-[#0b101d] p-3">
                    <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
                      <Coins className="h-3.5 w-3.5 text-emerald-400" />
                      Inference Cost
                    </div>
                    <div className="mt-1 font-mono text-lg font-semibold text-slate-100">
                      ${response.metrics.total_cost_usd.toFixed(5)}
                    </div>
                    <div className="font-mono text-[10px] text-emerald-400">
                      {response.metrics.cost_savings_pct > 0
                        ? `-${response.metrics.cost_savings_pct}% vs Fixed Large`
                        : 'Monolithic baseline'}
                    </div>
                  </div>
                  <div className="rounded-xl border border-slate-800 bg-[#0b101d] p-3">
                    <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
                      <Activity className="h-3.5 w-3.5 text-violet-400" />
                      Total Tokens
                    </div>
                    <div className="mt-1 font-mono text-lg font-semibold text-slate-100">
                      {response.metrics.total_tokens.toLocaleString()}
                    </div>
                    <div className="font-mono text-[10px] text-slate-400">
                      {response.metrics.total_prompt_tokens} in ·{' '}
                      {response.metrics.total_completion_tokens} out
                    </div>
                  </div>
                  <div className="rounded-xl border border-slate-800 bg-[#0b101d] p-3">
                    <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
                      <ShieldCheck className="h-3.5 w-3.5 text-amber-400" />
                      Confidence
                    </div>
                    <div className="mt-1 font-mono text-lg font-semibold text-slate-100">
                      {(response.confidence.score * 100).toFixed(1)}%
                    </div>
                    <div className="font-mono text-[10px] text-cyan-400">
                      {response.metrics.escalations_triggered > 0
                        ? `Escalated ${response.metrics.escalations_triggered}x`
                        : 'Early exit passed'}
                    </div>
                  </div>
                </div>

                {/* Answer Card */}
                <div className="rounded-2xl border border-slate-800/90 bg-[#0b101d] p-5">
                  <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 pb-3">
                    <div className="flex items-center gap-2">
                      <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                      <h3 className="text-sm font-semibold text-slate-100">Synthesized Output</h3>
                      <span className="rounded-full border border-slate-700 bg-slate-800/80 px-2 py-0.5 font-mono text-[10px] text-slate-300">
                        {response.metrics.stopping_reason}
                      </span>
                    </div>

                    {/* Live Self-Optimizer Feedback */}
                    <div className="flex items-center gap-1.5 text-xs">
                      <span className="text-[11px] text-slate-500">Train Optimizer:</span>
                      <button
                        type="button"
                        onClick={() => handleFeedback(true)}
                        className={`rounded-lg border p-1.5 transition ${
                          feedbackSent === 'up'
                            ? 'border-emerald-500 bg-emerald-500/20 text-emerald-300'
                            : 'border-slate-800 text-slate-400 hover:border-emerald-500/40 hover:text-emerald-300'
                        }`}
                        title="Accurate & efficient — reinforce policy"
                      >
                        <ThumbsUp className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() => handleFeedback(false)}
                        className={`rounded-lg border p-1.5 transition ${
                          feedbackSent === 'down'
                            ? 'border-rose-500 bg-rose-500/20 text-rose-300'
                            : 'border-slate-800 text-slate-400 hover:border-rose-500/40 hover:text-rose-300'
                        }`}
                        title="Under-routed — tighten policy thresholds"
                      >
                        <ThumbsDown className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>

                  <div className="whitespace-pre-wrap text-sm leading-relaxed text-slate-200">
                    {response.answer}
                  </div>

                  {/* Tool Execution Trace */}
                  {response.tool_results.length > 0 && (
                    <div className="mt-4 rounded-xl border border-indigo-500/30 bg-indigo-950/20 p-3">
                      <div className="mb-1.5 flex items-center gap-1.5 font-mono text-[11px] font-semibold text-indigo-300">
                        <Calculator className="h-3.5 w-3.5" />
                        SANDBOXED TOOL EXECUTION TRACE
                      </div>
                      {response.tool_results.map((t, idx) => (
                        <div key={idx} className="font-mono text-xs text-slate-300">
                          <span className="text-indigo-300">{t.tool_name}</span>({t.expression}) →{' '}
                          <span className="font-semibold text-emerald-300">{t.result}</span>{' '}
                          <span className="text-slate-500">({t.latency_ms}ms)</span>
                        </div>
                      ))}
                    </div>
                  )}

                  {/* RAG Citations */}
                  {response.rag_chunks.length > 0 && (
                    <div className="mt-3 rounded-xl border border-teal-500/30 bg-teal-950/20 p-3">
                      <div className="mb-2 flex items-center gap-1.5 font-mono text-[11px] font-semibold text-teal-300">
                        <Database className="h-3.5 w-3.5" />
                        RETRIEVED KNOWLEDGE-BASE EVIDENCE ({response.rag_chunks.length})
                      </div>
                      <div className="space-y-2">
                        {response.rag_chunks.map((c, idx) => (
                          <div
                            key={idx}
                            className="rounded-lg border border-teal-500/20 bg-[#070b15]/80 p-2.5 text-xs"
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="font-semibold text-teal-200">{c.title}</span>
                              <span className="rounded bg-teal-500/15 px-1.5 py-0.5 font-mono text-[10px] text-teal-300">
                                cosine {c.similarity.toFixed(2)}
                              </span>
                            </div>
                            <p className="mt-1 text-slate-400">{c.chunk_text}</p>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Cross-Model Verifier Verdict */}
                  {response.verification && (
                    <div className="mt-3 rounded-xl border border-rose-500/30 bg-rose-950/20 p-3">
                      <div className="flex items-center justify-between font-mono text-[11px]">
                        <span className="flex items-center gap-1.5 font-semibold text-rose-300">
                          <ShieldCheck className="h-3.5 w-3.5" />
                          INDEPENDENT VERIFIER AUDIT ({response.verification.verifier_model})
                        </span>
                        <span className="rounded bg-emerald-500/15 px-2 py-0.5 text-emerald-300 uppercase">
                          {response.verification.verdict} ·{' '}
                          {(response.verification.confidence_after * 100).toFixed(0)}%
                        </span>
                      </div>
                      <p className="mt-1.5 text-xs text-slate-300">
                        {response.verification.critique}
                      </p>
                    </div>
                  )}
                </div>
              </>
            )}
          </div>

          {/* Right: Complexity & Confidence Telemetry Panel */}
          <div className="space-y-4 lg:col-span-4">
            {activeComplexity && (
              <div className="rounded-2xl border border-slate-800/90 bg-[#0b101d] p-4">
                <div className="flex items-center justify-between">
                  <h3 className="font-mono text-xs font-semibold uppercase tracking-wider text-slate-300">
                    Complexity Estimator
                  </h3>
                  <span className="font-mono text-[11px] text-cyan-400">
                    {activeComplexity.estimator_latency_ms.toFixed(1)} ms
                  </span>
                </div>

                <div className="mt-3">
                  <div className="flex items-end justify-between">
                    <span className="text-xs text-slate-400">Complexity Score</span>
                    <span className="font-mono text-xl font-bold text-slate-100">
                      {(activeComplexity.complexity_score * 100).toFixed(0)}
                      <span className="text-xs text-slate-500">/100</span>
                    </span>
                  </div>
                  <div className="mt-1.5 h-2 overflow-hidden rounded-full bg-slate-800">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-emerald-400 via-cyan-400 to-violet-500 transition-all duration-500"
                      style={{ width: `${activeComplexity.complexity_score * 100}%` }}
                    />
                  </div>
                </div>

                <div className="mt-3 grid grid-cols-2 gap-2 font-mono text-[11px]">
                  <div className="rounded-lg bg-[#070b15] p-2">
                    <span className="text-slate-500">DOMAIN</span>
                    <div className="mt-0.5 text-slate-200 uppercase">{activeComplexity.domain}</div>
                  </div>
                  <div className="rounded-lg bg-[#070b15] p-2">
                    <span className="text-slate-500">RISK LEVEL</span>
                    <div
                      className={`mt-0.5 uppercase font-semibold ${
                        activeComplexity.risk_level === 'high'
                          ? 'text-rose-400'
                          : activeComplexity.risk_level === 'medium'
                          ? 'text-amber-400'
                          : 'text-emerald-400'
                      }`}
                    >
                      {activeComplexity.risk_level}
                    </div>
                  </div>
                  <div className="rounded-lg bg-[#070b15] p-2">
                    <span className="text-slate-500">INITIAL TIER</span>
                    <div className="mt-0.5 text-cyan-300 uppercase">
                      {activeComplexity.estimated_tier}
                    </div>
                  </div>
                  <div className="rounded-lg bg-[#070b15] p-2">
                    <span className="text-slate-500">TOKEN BUDGET</span>
                    <div className="mt-0.5 text-slate-200">
                      {activeComplexity.allocated_max_tokens} max
                    </div>
                  </div>
                </div>

                <div className="mt-3">
                  <div className="mb-1.5 font-mono text-[10px] uppercase text-slate-500">
                    Routing Decision Signals
                  </div>
                  <ul className="space-y-1 text-xs text-slate-300">
                    {activeComplexity.reasoning_signals.map((sig, i) => (
                      <li key={i} className="flex items-start gap-1.5">
                        <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-cyan-400" />
                        <span>{sig}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              </div>
            )}

            {response && (
              <div className="rounded-2xl border border-slate-800/90 bg-[#0b101d] p-4">
                <div className="flex items-center justify-between">
                  <h3 className="font-mono text-xs font-semibold uppercase tracking-wider text-slate-300">
                    Confidence Signals
                  </h3>
                  <span
                    className={`rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold uppercase ${
                      response.confidence.passed
                        ? 'bg-emerald-500/15 text-emerald-300'
                        : 'bg-amber-500/15 text-amber-300'
                    }`}
                  >
                    {response.confidence.passed ? 'Passed' : response.confidence.action}
                  </span>
                </div>

                <div className="mt-3 space-y-2.5">
                  {Object.entries(response.confidence.signals).map(([key, val]) => (
                    <div key={key}>
                      <div className="flex justify-between font-mono text-[11px]">
                        <span className="text-slate-400">{key.replace(/_/g, ' ')}</span>
                        <span className="text-slate-200">{(val * 100).toFixed(0)}%</span>
                      </div>
                      <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-slate-800">
                        <div
                          className={`h-full rounded-full ${
                            val >= 0.78 ? 'bg-emerald-400' : 'bg-amber-400'
                          }`}
                          style={{ width: `${Math.min(100, val * 100)}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>

                <p className="mt-3 rounded-lg bg-[#070b15] p-2.5 text-[11px] leading-relaxed text-slate-400">
                  {response.confidence.rationale}
                </p>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
