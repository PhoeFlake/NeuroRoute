import React, { useRef, useState } from 'react';
import {
  AlertTriangle,
  AudioLines,
  Check,
  ChevronDown,
  ChevronRight,
  Image as ImageIcon,
  Loader2,
  Mic,
  MicOff,
  SlidersHorizontal,
  X,
} from 'lucide-react';
import { api, streamInference } from '../api';
import { recordLocalRun } from '../localHistory';
import {
  buildAnswerSummaryLine,
  finalUsedTier,
  formatCostPlain,
  plainCriticTrigger,
  plainNodeLabel,
  plainPresetTitle,
  plainWorkerName,
  plainWorkerStatus,
  tierLabel,
} from '../plainLanguage';
import type {
  BudgetConfig,
  ComplexityProfile,
  DAGEdge,
  DAGNode,
  ExecutionMode,
  InferenceResponse,
  PipelineMode,
  PolicyState,
  PresetItem,
} from '../types';
import { DAGVisualizer } from './DAGVisualizer';

interface Props {
  presets: PresetItem[];
  onPolicyUpdated: (policy: PolicyState) => void;
  onRunCompleted: (mode: ExecutionMode) => void;
}

const DEFAULT_BUDGET: BudgetConfig = {
  max_cost_usd: 0.01,
  max_latency_ms: 4500,
  confidence_threshold: 0.78,
  max_escalations: 2,
  allow_verification: true,
  allow_rag: true,
  allow_web_search: true,
  allow_tools: true,
};

function renderFormattedText(text: string): React.ReactNode {
  return text.split('\n').map((line, lineIdx) => {
    const cleaned = line.replace(/^###\s+/, '');
    const isHeading = line.startsWith('### ');
    const segments = cleaned.split(/(\*\*[^*]+\*\*)/g);
    const rendered = segments.map((seg, i) => {
      if (seg.startsWith('**') && seg.endsWith('**')) {
        return (
          <strong key={i} className="font-semibold text-white">
            {seg.slice(2, -2)}
          </strong>
        );
      }
      return <React.Fragment key={i}>{seg}</React.Fragment>;
    });

    if (isHeading) {
      return (
        <div key={lineIdx} className="mt-3 mb-1 font-display text-lg font-bold text-[#F4F4F0]">
          {rendered}
        </div>
      );
    }
    if (!cleaned.trim()) {
      return <div key={lineIdx} className="h-3" />;
    }
    return (
      <p key={lineIdx} className="leading-relaxed text-[#F4F4F0]">
        {rendered}
      </p>
    );
  });
}

export const InferenceStudio: React.FC<Props> = ({
  presets,
  onPolicyUpdated,
  onRunCompleted,
}) => {
  const [query, setQuery] = useState('');
  const [mode, setMode] = useState<PipelineMode>('adaptive');
  const [budget, setBudget] = useState<BudgetConfig>(DEFAULT_BUDGET);
  const [showOptions, setShowOptions] = useState(false);
  const [showHowItWorked, setShowHowItWorked] = useState(false);
  const [showOrchAdvanced, setShowOrchAdvanced] = useState(false);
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
  const [retriedDuringStream, setRetriedDuringStream] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [feedbackSent, setFeedbackSent] = useState<'yes' | 'no' | null>(null);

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
    setRetriedDuringStream(false);
    setFeedbackSent(null);
    setResponse(null);
    setSelectedNode(null);
    setShowHowItWorked(false);
    setShowOrchAdvanced(false);
    setNodes([]);
    setEdges([]);

    try {
      const result = await streamInference(
        {
          query: activeQuery || 'Answer this voice question',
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
            setRetriedDuringStream(true);
          } else if (evt.type === 'completed' && evt.response) {
            const full = evt.response as InferenceResponse;
            setResponse(full);
            setNodes(full.nodes);
            setEdges(full.edges);
            setComplexity(full.complexity);
          } else if (evt.type === 'error') {
            setErrorMsg(
              String(evt.message || 'Something went wrong while answering your question. Please try again.')
            );
          }
        }
      );
      if (result) {
        setResponse(result);
        recordLocalRun(result);
        onRunCompleted(result.metrics.execution_mode);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Request failed.');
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
        setAudioFilename('voice-note.webm');
        const reader = new FileReader();
        reader.onload = () => setAudioBase64(String(reader.result || ''));
        reader.readAsDataURL(blob);
        stream.getTracks().forEach((t) => t.stop());
      };
      recorder.start();
      mediaRecorderRef.current = recorder;
      setIsRecording(true);
    } catch {
      setErrorMsg('Microphone permission is unavailable. You can upload an audio file under Options.');
    }
  };

  const handleFeedback = async (helpful: boolean) => {
    if (!response) return;
    try {
      const policy = await api.submitFeedback(response.run_id, helpful);
      setFeedbackSent(helpful ? 'yes' : 'no');
      onPolicyUpdated(policy);
    } catch {
      // ignore
    }
  };

  const hasRetried =
    retriedDuringStream || Boolean(response && response.metrics.escalations_triggered > 0);
  const understandDone = Boolean(complexity || response);
  const answerRunning =
    isStreaming && nodes.some((n) => n.node_type === 'llm' && n.status === 'running');
  const answerDone = Boolean(
    response || nodes.some((n) => n.node_type === 'llm' && n.status === 'completed')
  );
  const checkRunning =
    isStreaming &&
    nodes.some(
      (n) => (n.node_type === 'confidence' || n.node_type === 'verifier') && n.status === 'running'
    );
  const checkDone = Boolean(response);

  const understandNote = response
    ? [
        `Picked the ${tierLabel(response.complexity.estimated_tier)} model`,
        response.rag_chunks.length > 0 ? 'looked up in your documents' : null,
        (response.web_sources?.length || 0) > 0 ? 'searched online sources' : null,
        response.tool_results.length > 0 ? 'used Calculator' : null,
      ]
        .filter(Boolean)
        .join(', ') + '.'
    : complexity
    ? `Picked the ${tierLabel(complexity.estimated_tier)} model.`
    : 'Reads your question and picks the lightest model needed.';

  const answerNote = response
    ? `Answered with the ${finalUsedTier(response)} model.`
    : answerRunning
    ? 'Writing the answer...'
    : 'Generates the answer using any needed documents or Calculator.';

  const checkNote = response
    ? hasRetried
      ? 'Retried with a stronger model because the first answer looked unsure.'
      : response.verification
      ? 'Checked by a second model that double-checks high-risk answers.'
      : 'First answer looked sure, so no extra model was needed.'
    : checkRunning
    ? 'Checking whether the answer looks sure...'
    : 'Checks how sure the system is and retries if needed.';

  return (
    <div className="space-y-10">
      {/* Top Explainer Strip */}
      <section className="brutal-card-blue p-6">
        <p className="text-base leading-relaxed text-[#F4F4F0]">
          You ask a question. NeuroRoute picks the cheapest model that can answer it well. If the
          answer looks unsure, it retries with a stronger model.
        </p>
        <p className="mt-2.5 text-base text-[#A1A1AA]">
          Type a question below or click an example to see how NeuroRoute answers it.
        </p>
      </section>

      {/* Main Ask Card */}
      <section className="brutal-card p-6 sm:p-8">
        <h1 className="font-display text-3xl font-black text-[#F4F4F0]">Ask</h1>

        <div className="mt-5">
          <textarea
            rows={3}
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setForceEscalationDemo(false);
            }}
            onKeyDown={(e) => {
              if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
                runInference();
              }
            }}
            placeholder="Ask any question..."
            className="w-full resize-none rounded-[5px] border-[1.5px] border-[#F4F4F0]/70 bg-[#09090B] px-4 py-3.5 text-base text-[#F4F4F0] placeholder-[#71717A] focus:border-[#3875F6] focus:outline-none"
          />
        </div>

        <div className="mt-4">
          <div className="mb-2 font-mono text-xs text-[#A1A1AA]">Try an example</div>
          <div className="flex flex-wrap items-center gap-2.5">
            {presets.slice(0, 5).map((preset) => (
              <button
                key={preset.id}
                type="button"
                disabled={isStreaming}
                onClick={() => handlePresetClick(preset)}
                className="rounded-[4px] border-[1.5px] border-[#F4F4F0]/50 bg-[#09090B] px-3.5 py-1.5 font-sans text-sm font-medium text-[#F4F4F0] transition hover:border-[#3875F6] hover:text-[#3875F6] disabled:opacity-50"
              >
                {plainPresetTitle(preset)}
              </button>
            ))}
          </div>
        </div>

        <div className="mt-6 flex flex-wrap items-center justify-between gap-4">
          <button
            type="button"
            onClick={() => setShowOptions((v) => !v)}
            className="flex items-center gap-2 font-sans text-sm font-medium text-[#A1A1AA] hover:text-[#F4F4F0]"
          >
            <SlidersHorizontal className="h-4 w-4" />
            <span>Options</span>
            {showOptions ? (
              <ChevronDown className="h-4 w-4" />
            ) : (
              <ChevronRight className="h-4 w-4" />
            )}
            {(imageName || audioFilename || mode !== 'adaptive') && (
              <span className="rounded-[3px] bg-[#3875F6] px-2 py-0.5 font-mono text-xs text-white">
                Active
              </span>
            )}
          </button>

          <button
            type="button"
            disabled={isStreaming || (!query.trim() && !audioBase64)}
            onClick={() => runInference()}
            className="brutal-btn-primary px-8 py-3 font-sans text-base font-bold disabled:opacity-50"
          >
            {isStreaming ? 'Working...' : 'Ask'}
          </button>
        </div>

        {showOptions && (
          <div className="mt-6 space-y-6 border-t border-[#F4F4F0]/20 pt-6">
            <div>
              <div className="mb-2.5 font-mono text-xs text-[#A1A1AA]">Routing mode</div>
              <div className="flex flex-wrap gap-2.5">
                {(
                  [
                    ['adaptive', 'Smart routing'],
                    ['orchestrated_auto', 'Multi-step team (auto)'],
                    ['orchestrated_forced', 'Multi-step team (always)'],
                    ['fixed_small', 'Always small model'],
                    ['fixed_large', 'Always large model'],
                  ] as const
                ).map(([val, label]) => (
                  <button
                    key={val}
                    type="button"
                    onClick={() => setMode(val)}
                    className={`rounded-[4px] border-[1.5px] px-3.5 py-2 font-sans text-sm font-medium transition ${
                      mode === val
                        ? 'border-[#3875F6] bg-[#3875F6] text-white'
                        : 'border-[#F4F4F0]/50 bg-[#09090B] text-[#F4F4F0] hover:border-[#F4F4F0]'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="mb-2.5 font-mono text-xs text-[#A1A1AA]">
                Add an image or voice recording
              </div>
              <div className="flex flex-wrap items-center gap-3">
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
                  className="brutal-btn-white flex items-center gap-2 px-3.5 py-2 font-sans text-sm font-medium text-[#F4F4F0]"
                >
                  <ImageIcon className="h-4 w-4 text-[#3875F6]" />
                  Attach image
                </button>
                <button
                  type="button"
                  onClick={() => audioInputRef.current?.click()}
                  className="brutal-btn-white flex items-center gap-2 px-3.5 py-2 font-sans text-sm font-medium text-[#F4F4F0]"
                >
                  <AudioLines className="h-4 w-4 text-[#3875F6]" />
                  Upload audio
                </button>
                <button
                  type="button"
                  onClick={toggleRecording}
                  className={`flex items-center gap-2 px-3.5 py-2 font-sans text-sm font-medium ${
                    isRecording
                      ? 'brutal-btn-orange text-[#FF5436]'
                      : 'brutal-btn-white text-[#F4F4F0]'
                  }`}
                >
                  {isRecording ? (
                    <MicOff className="h-4 w-4" />
                  ) : (
                    <Mic className="h-4 w-4 text-[#3875F6]" />
                  )}
                  {isRecording ? 'Stop recording' : 'Record voice'}
                </button>

                {imageName && (
                  <span className="flex items-center gap-1.5 rounded-[4px] bg-[#3875F6] px-2.5 py-1 font-mono text-xs text-white">
                    Image: {imageName.slice(0, 20)}
                    <button
                      type="button"
                      onClick={() => {
                        setImageBase64(null);
                        setImageName(null);
                      }}
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  </span>
                )}
                {audioFilename && (
                  <span className="flex items-center gap-1.5 rounded-[4px] bg-[#3875F6] px-2.5 py-1 font-mono text-xs text-white">
                    Audio: {audioFilename.slice(0, 20)}
                    <button
                      type="button"
                      onClick={() => {
                        setAudioBase64(null);
                        setAudioFilename(null);
                      }}
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  </span>
                )}
              </div>
            </div>

            <div className="grid grid-cols-1 gap-5 sm:grid-cols-3">
              <div>
                <label className="flex justify-between text-sm text-[#A1A1AA]">
                  <span>Minimum certainty</span>
                  <span className="font-mono text-[#F4F4F0]">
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
                <label className="flex justify-between text-sm text-[#A1A1AA]">
                  <span>Cost limit</span>
                  <span className="font-mono text-[#F4F4F0]">${budget.max_cost_usd.toFixed(4)}</span>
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
                <label className="flex justify-between text-sm text-[#A1A1AA]">
                  <span>Time limit</span>
                  <span className="font-mono text-[#F4F4F0]">{budget.max_latency_ms} ms</span>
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
            </div>

            <div className="flex flex-wrap items-center gap-6 text-base text-[#D4D4D8]">
              <label className="flex items-center gap-2.5">
                <input
                  type="checkbox"
                  checked={budget.allow_rag}
                  onChange={(e) => setBudget({ ...budget, allow_rag: e.target.checked })}
                  className="h-4 w-4 accent-[#3875F6]"
                />
                Look up in your documents
              </label>
              <label className="flex items-center gap-2.5">
                <input
                  type="checkbox"
                  checked={budget.allow_web_search ?? true}
                  onChange={(e) => setBudget({ ...budget, allow_web_search: e.target.checked })}
                  className="h-4 w-4 accent-[#3875F6]"
                />
                Search online when documents don&apos;t have it
              </label>
              <label className="flex items-center gap-2.5">
                <input
                  type="checkbox"
                  checked={budget.allow_tools}
                  onChange={(e) => setBudget({ ...budget, allow_tools: e.target.checked })}
                  className="h-4 w-4 accent-[#3875F6]"
                />
                Use Calculator
              </label>
              <label className="flex items-center gap-2.5">
                <input
                  type="checkbox"
                  checked={budget.allow_verification}
                  onChange={(e) =>
                    setBudget({ ...budget, allow_verification: e.target.checked })
                  }
                  className="h-4 w-4 accent-[#FF5436]"
                />
                Second model that double-checks
              </label>
            </div>
          </div>
        )}
      </section>

      {errorMsg && (
        <div className="brutal-card-orange p-5 text-base text-[#F4F4F0]">{errorMsg}</div>
      )}

      {isStreaming && !response && (
        <section className="brutal-card p-6 sm:p-8">
          <div className="flex items-center gap-3 text-base text-[#F4F4F0]">
            <Loader2 className="h-5 w-5 animate-spin text-[#3875F6]" />
            <span>
              {retriedDuringStream
                ? 'First answer looked unsure. Retrying with a stronger model...'
                : 'Finding the best model and answering your question...'}
            </span>
          </div>
        </section>
      )}

      {response && (
        <section className="space-y-8">
          <div className="brutal-card p-6 sm:p-8">
            <h2 className="font-display text-2xl font-black text-[#F4F4F0]">Answer</h2>

            {response.metrics.execution_mode !== 'live_groq' && (
              <div className="mt-4 flex items-center gap-3 rounded-[5px] border-[1.5px] border-[#FF5436] bg-[#FF5436]/15 px-4 py-3 text-base text-[#F4F4F0]">
                <AlertTriangle className="h-5 w-5 shrink-0 text-[#FF5436]" />
                <span>
                  {response.metrics.fallback_notice ||
                    (response.metrics.execution_mode === 'mixed'
                      ? 'Mixed execution: one or more calls in this run used simulation instead of live Groq.'
                      : 'Simulated answer (Demo mode): this response was not generated by live Groq models.')}
                </span>
              </div>
            )}

            {hasRetried && (
              <div className="mt-4 flex items-center gap-3 rounded-[5px] border-[1.5px] border-[#FF5436] bg-[#09090B] px-4 py-3 text-base text-[#F4F4F0]">
                <AlertTriangle className="h-5 w-5 shrink-0 text-[#FF5436]" />
                <span>Retried with a stronger model because the first answer looked unsure.</span>
              </div>
            )}

            <div className="mt-5 space-y-2 text-base">
              {renderFormattedText(response.answer)}
            </div>

            {response.web_sources && response.web_sources.length > 0 ? (
              <div className="mt-5 rounded-[5px] border border-[#3875F6]/70 bg-[#09090B] p-4">
                <div className="font-mono text-xs text-[#3875F6]">Sources from the web</div>
                <ul className="mt-2 space-y-1.5 text-sm">
                  {response.web_sources.map((src, idx) => (
                    <li key={idx}>
                      <a
                        href={src.url}
                        target="_blank"
                        rel="noreferrer"
                        className="font-medium text-[#F4F4F0] underline decoration-[#3875F6] underline-offset-4 hover:text-[#3875F6]"
                      >
                        {src.title}
                      </a>
                      <span className="ml-2 font-mono text-xs text-[#8E8E9B]">({src.engine})</span>
                    </li>
                  ))}
                </ul>
              </div>
            ) : (
              response.nodes.some((n) => n.id === 'web_search') && (
                <p className="mt-4 text-sm text-[#A1A1AA]">
                  Searched online, but no matching web sources were found.
                </p>
              )
            )}

            <div className="mt-6 border-t border-[#F4F4F0]/20 pt-5 text-base text-[#D4D4D8]">
              {buildAnswerSummaryLine(response)}
            </div>

            <div className="mt-5 flex flex-wrap items-center gap-3 text-base text-[#A1A1AA]">
              <span>Was this answer helpful?</span>
              <button
                type="button"
                onClick={() => handleFeedback(true)}
                className={`rounded-[4px] border-[1.5px] px-3.5 py-1 font-sans text-sm font-semibold transition ${
                  feedbackSent === 'yes'
                    ? 'border-[#3875F6] bg-[#3875F6] text-white'
                    : 'border-[#F4F4F0]/40 text-[#F4F4F0] hover:border-[#3875F6]'
                }`}
              >
                Yes
              </button>
              <button
                type="button"
                onClick={() => handleFeedback(false)}
                className={`rounded-[4px] border-[1.5px] px-3.5 py-1 font-sans text-sm font-semibold transition ${
                  feedbackSent === 'no'
                    ? 'border-[#FF5436] bg-[#FF5436] text-white'
                    : 'border-[#F4F4F0]/40 text-[#F4F4F0] hover:border-[#FF5436]'
                }`}
              >
                No
              </button>
              {feedbackSent && (
                <span className="text-sm font-medium text-[#3875F6]">Saved to Learning.</span>
              )}
            </div>
          </div>

          <div className="grid grid-cols-1 gap-5 md:grid-cols-3">
            <div
              className={`p-5 ${understandDone ? 'brutal-card-blue' : 'brutal-card-sm opacity-75'}`}
            >
              <div className="flex items-center justify-between">
                <span className="font-display text-lg font-black text-[#F4F4F0]">Understand</span>
                {understandDone && (
                  <span className="flex h-6 w-6 items-center justify-center rounded-[3px] bg-[#3875F6] text-white">
                    <Check className="h-4 w-4 stroke-[3]" />
                  </span>
                )}
              </div>
              <p className="mt-2.5 text-base text-[#D4D4D8]">{understandNote}</p>
            </div>

            <div
              className={`p-5 ${answerDone ? 'brutal-card-blue' : 'brutal-card-sm opacity-75'}`}
            >
              <div className="flex items-center justify-between">
                <span className="font-display text-lg font-black text-[#F4F4F0]">Answer</span>
                {answerDone && (
                  <span className="flex h-6 w-6 items-center justify-center rounded-[3px] bg-[#3875F6] text-white">
                    <Check className="h-4 w-4 stroke-[3]" />
                  </span>
                )}
              </div>
              <p className="mt-2.5 text-base text-[#D4D4D8]">{answerNote}</p>
            </div>

            <div
              className={`p-5 ${
                hasRetried
                  ? 'brutal-card-orange'
                  : checkDone
                  ? 'brutal-card-blue'
                  : 'brutal-card-sm opacity-75'
              }`}
            >
              <div className="flex items-center justify-between">
                <span className="font-display text-lg font-black text-[#F4F4F0]">
                  Double-check
                </span>
                {hasRetried ? (
                  <span className="flex h-6 w-6 items-center justify-center rounded-[3px] bg-[#FF5436] text-white">
                    <AlertTriangle className="h-4 w-4" />
                  </span>
                ) : (
                  checkDone && (
                    <span className="flex h-6 w-6 items-center justify-center rounded-[3px] bg-[#3875F6] text-white">
                      <Check className="h-4 w-4 stroke-[3]" />
                    </span>
                  )
                )}
              </div>
              <p className="mt-2.5 text-base text-[#D4D4D8]">{checkNote}</p>
            </div>
          </div>

          <div className="brutal-card p-6">
            <button
              type="button"
              onClick={() => setShowHowItWorked((v) => !v)}
              className="flex w-full items-center justify-between text-left"
            >
              <span className="flex items-center gap-2.5 font-sans text-base font-bold text-[#F4F4F0]">
                {showHowItWorked ? (
                  <ChevronDown className="h-5 w-5 text-[#3875F6]" />
                ) : (
                  <ChevronRight className="h-5 w-5 text-[#3875F6]" />
                )}
                Show how it worked
              </span>
              <span className="text-sm text-[#A1A1AA]">
                {showHowItWorked ? 'Hide details' : 'Graph, sources, and technical details'}
              </span>
            </button>

            {showHowItWorked && (
              <div className="mt-6 space-y-6 border-t border-[#F4F4F0]/20 pt-6">
                <DAGVisualizer
                  nodes={nodes}
                  edges={edges}
                  selectedNodeId={selectedNode?.id || null}
                  onSelectNode={setSelectedNode}
                  isStreaming={isStreaming}
                />

                {selectedNode && (
                  <div className="brutal-card-blue p-5">
                    <div className="flex items-center justify-between">
                      <h4 className="font-display text-lg font-bold text-[#F4F4F0]">
                        Step details: {plainNodeLabel(selectedNode)}
                      </h4>
                      <button
                        type="button"
                        onClick={() => setSelectedNode(null)}
                        className="rounded-[4px] border border-[#F4F4F0]/40 p-1 text-[#F4F4F0]"
                      >
                        <X className="h-4 w-4" />
                      </button>
                    </div>
                    <div className="mt-4 grid grid-cols-2 gap-3 font-mono text-sm sm:grid-cols-4">
                      <div className="rounded-[4px] border border-[#F4F4F0]/25 bg-[#09090B] p-3">
                        <div className="text-xs text-[#8E8E9B]">Model</div>
                        <div className="mt-1 truncate text-[#F4F4F0]">
                          {selectedNode.model_id || 'Local check'}
                        </div>
                      </div>
                      <div className="rounded-[4px] border border-[#F4F4F0]/25 bg-[#09090B] p-3">
                        <div className="text-xs text-[#8E8E9B]">Time</div>
                        <div className="mt-1 text-[#3875F6]">
                          {selectedNode.latency_ms.toFixed(0)} ms
                        </div>
                      </div>
                      <div className="rounded-[4px] border border-[#F4F4F0]/25 bg-[#09090B] p-3">
                        <div className="text-xs text-[#8E8E9B]">Tokens</div>
                        <div className="mt-1 text-[#F4F4F0]">
                          {selectedNode.prompt_tokens + selectedNode.completion_tokens}
                        </div>
                      </div>
                      <div className="rounded-[4px] border border-[#F4F4F0]/25 bg-[#09090B] p-3">
                        <div className="text-xs text-[#8E8E9B]">Cost</div>
                        <div className="mt-1 text-[#F4F4F0]">
                          ${selectedNode.cost_usd.toFixed(6)}
                        </div>
                      </div>
                    </div>
                  </div>
                )}

                {response.orchestration && (
                  <div className="rounded-[5px] border border-[#3875F6]/70 bg-[#09090B] p-5 space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <h4 className="font-display text-lg font-bold text-[#F4F4F0]">
                        How the team handled this
                      </h4>
                      <span className="font-mono text-xs text-[#A1A1AA]">
                        {response.orchestration.triggered
                          ? response.orchestration.fell_back_to_adaptive
                            ? 'Fell back to smart routing'
                            : `${response.orchestration.worker_results.length} step${
                                response.orchestration.worker_results.length === 1 ? '' : 's'
                              }`
                          : 'Went straight to smart routing'}
                      </span>
                    </div>

                    {!response.orchestration.triggered ? (
                      <p className="text-base text-[#D4D4D8]">
                        This was a straightforward question, so NeuroRoute skipped multi-step
                        planning and answered directly with no extra planning cost.
                      </p>
                    ) : response.orchestration.fell_back_to_adaptive ? (
                      <div className="rounded-[4px] border border-[#FF5436] bg-[#FF5436]/10 p-3.5 text-sm text-[#F4F4F0]">
                        Could not build a valid step-by-step plan, so NeuroRoute fell back to
                        standard smart routing. The planning attempt cost (
                        <span className="font-mono">
                          {formatCostPlain(response.orchestration.planner?.cost_usd || 0)}
                        </span>
                        ) is included in the total above.
                      </div>
                    ) : (
                      <div className="space-y-3">
                        {response.orchestration.worker_results.map((wr, idx) => (
                          <div
                            key={`${wr.subtask_id}-${wr.attempt}-${idx}`}
                            className={`rounded-[4px] border p-3.5 ${
                              wr.success
                                ? 'border-[#F4F4F0]/20 bg-[#111116]'
                                : 'border-[#FF5436]/70 bg-[#FF5436]/10'
                            }`}
                          >
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <div className="font-sans text-sm font-semibold text-[#F4F4F0]">
                                {idx + 1}. {plainWorkerName(wr.worker_name)}
                                {wr.attempt > 1 ? ' (retried on stronger model)' : ''}
                              </div>
                              <div className="flex items-center gap-2 font-mono text-xs">
                                <span
                                  className={`rounded-[3px] px-2 py-0.5 ${
                                    wr.success
                                      ? 'bg-[#3875F6]/20 text-[#3875F6]'
                                      : 'bg-[#FF5436]/20 text-[#FF5436]'
                                  }`}
                                >
                                  {plainWorkerStatus(wr.status)}
                                </span>
                                <span className="text-[#8E8E9B]">
                                  {Math.round(wr.latency_ms)} ms
                                </span>
                              </div>
                            </div>
                            <p className="mt-1.5 text-sm text-[#A1A1AA]">
                              {wr.error
                                ? wr.error
                                : wr.output
                                ? wr.output.slice(0, 220) + (wr.output.length > 220 ? '...' : '')
                                : 'Completed.'}
                            </p>
                          </div>
                        ))}

                        {response.orchestration.critic?.triggered && (
                          <div className="rounded-[4px] border border-[#FF5436]/60 bg-[#111116] p-3.5">
                            <div className="font-sans text-sm font-semibold text-[#F4F4F0]">
                              Quality check ran because of:{' '}
                              {response.orchestration.critic.trigger_reasons
                                .map(plainCriticTrigger)
                                .join(', ')}
                            </div>
                            <p className="mt-1 text-sm text-[#D4D4D8]">
                              {response.orchestration.critic.critique}
                            </p>
                            {response.orchestration.critic.revised_subtask_ran && (
                              <p className="mt-1 font-mono text-xs text-[#3875F6]">
                                Retried{' '}
                                {plainWorkerName(
                                  response.orchestration.critic.retry_worker_name || ''
                                )}{' '}
                                on the {tierLabel(response.orchestration.critic.retry_tier)} model
                                {response.orchestration.critic.revision_helped === true
                                  ? ' — revision improved the answer.'
                                  : ' — revision did not change the outcome.'}
                              </p>
                            )}
                          </div>
                        )}
                      </div>
                    )}

                    {/* Collapsed Advanced: raw plan JSON & per-worker technical metrics */}
                    <div className="border-t border-[#F4F4F0]/15 pt-3">
                      <button
                        type="button"
                        onClick={() => setShowOrchAdvanced((v) => !v)}
                        className="flex items-center gap-2 font-sans text-sm font-medium text-[#A1A1AA] hover:text-[#F4F4F0]"
                      >
                        {showOrchAdvanced ? (
                          <ChevronDown className="h-4 w-4 text-[#3875F6]" />
                        ) : (
                          <ChevronRight className="h-4 w-4 text-[#3875F6]" />
                        )}
                        <span>Advanced: raw plan &amp; worker metrics</span>
                      </button>

                      {showOrchAdvanced && (
                        <div className="mt-4 space-y-4 font-mono text-xs text-[#D4D4D8]">
                          {response.orchestration.planner && (
                            <div className="rounded-[4px] border border-[#F4F4F0]/20 bg-[#111116] p-3">
                              <div className="text-[#8E8E9B]">Planner</div>
                              <div className="mt-1">
                                model={response.orchestration.planner.planner_model} | tier=
                                {response.orchestration.planner.planner_tier} | attempts=
                                {response.orchestration.planner.attempts} | json_mode=
                                {String(response.orchestration.planner.json_mode_used)} | cost=$
                                {response.orchestration.planner.cost_usd.toFixed(6)} | latency=
                                {response.orchestration.planner.latency_ms.toFixed(1)}ms
                              </div>
                            </div>
                          )}

                          {response.orchestration.worker_results.length > 0 && (
                            <div className="overflow-x-auto rounded-[4px] border border-[#F4F4F0]/20 bg-[#111116] p-3">
                              <div className="mb-2 text-[#8E8E9B]">Worker runs</div>
                              <table className="w-full text-left">
                                <thead className="text-[#8E8E9B]">
                                  <tr>
                                    <th className="pr-3 pb-1">ID</th>
                                    <th className="pr-3 pb-1">Worker</th>
                                    <th className="pr-3 pb-1">Tier</th>
                                    <th className="pr-3 pb-1">Status</th>
                                    <th className="pr-3 pb-1">Latency</th>
                                    <th className="pb-1">Cost</th>
                                  </tr>
                                </thead>
                                <tbody>
                                  {response.orchestration.worker_results.map((wr, idx) => (
                                    <tr key={`${wr.subtask_id}-${idx}`} className="border-t border-[#F4F4F0]/10">
                                      <td className="py-1 pr-3">{wr.subtask_id}</td>
                                      <td className="py-1 pr-3">{wr.worker_name}</td>
                                      <td className="py-1 pr-3">{wr.tier}</td>
                                      <td className="py-1 pr-3">{wr.status}</td>
                                      <td className="py-1 pr-3">{wr.latency_ms.toFixed(1)}ms</td>
                                      <td className="py-1">${wr.cost_usd.toFixed(6)}</td>
                                    </tr>
                                  ))}
                                </tbody>
                              </table>
                            </div>
                          )}

                          {(response.orchestration.budget_events.length > 0 ||
                            response.orchestration.loop_guard_events.length > 0) && (
                            <div className="rounded-[4px] border border-[#FF5436]/50 bg-[#111116] p-3">
                              <div className="text-[#FF5436]">Guard events</div>
                              {response.orchestration.budget_events.map((e, i) => (
                                <div key={`b-${i}`} className="mt-1">
                                  [budget] {e.subtask_id} ({e.worker_name}): {e.reason}
                                </div>
                              ))}
                              {response.orchestration.loop_guard_events.map((e, i) => (
                                <div key={`l-${i}`} className="mt-1">
                                  [loop_guard] {e.subtask_id} ({e.worker_name}): {e.reason}
                                </div>
                              ))}
                            </div>
                          )}

                          {response.orchestration.plan && (
                            <div className="rounded-[4px] border border-[#F4F4F0]/20 bg-[#111116] p-3">
                              <div className="mb-1 text-[#8E8E9B]">Raw plan JSON</div>
                              <pre className="max-h-56 overflow-auto whitespace-pre-wrap text-[11px] text-[#A1A1AA]">
                                {JSON.stringify(response.orchestration.plan, null, 2)}
                              </pre>
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  </div>
                )}

                <div className="rounded-[5px] border border-[#F4F4F0]/30 bg-[#09090B] p-5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h4 className="font-display text-lg font-bold text-[#F4F4F0]">
                      How sure the system is
                    </h4>
                    <span className="font-mono text-base font-bold text-[#3875F6]">
                      {(response.confidence.score * 100).toFixed(0)}% sure (needed{' '}
                      {(response.confidence.threshold * 100).toFixed(0)}%)
                    </span>
                  </div>
                  <p className="mt-2 text-base text-[#A1A1AA]">{response.confidence.rationale}</p>
                </div>

                {response.tool_results.length > 0 && (
                  <div className="rounded-[5px] border border-[#3875F6] bg-[#09090B] p-5">
                    <h4 className="font-display text-lg font-bold text-[#F4F4F0]">Calculator</h4>
                    <div className="mt-2 space-y-2 font-mono text-sm text-[#D4D4D8]">
                      {response.tool_results.map((t, i) => (
                        <div key={i}>
                          {t.expression} → <strong className="text-[#3875F6]">{t.result}</strong>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {response.rag_chunks.length > 0 && (
                  <div className="rounded-[5px] border border-[#F4F4F0]/35 bg-[#09090B] p-5">
                    <h4 className="font-display text-lg font-bold text-[#F4F4F0]">
                      Looked up in your documents
                    </h4>
                    <div className="mt-3 space-y-3">
                      {response.rag_chunks.map((c, i) => (
                        <div
                          key={i}
                          className="rounded-[4px] border border-[#F4F4F0]/20 bg-[#111116] p-3.5"
                        >
                          <div className="font-semibold text-[#F4F4F0]">{c.title}</div>
                          <p className="mt-1 text-base text-[#A1A1AA]">{c.chunk_text}</p>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {response.verification && (
                  <div className="rounded-[5px] border border-[#FF5436] bg-[#09090B] p-5">
                    <h4 className="font-display text-lg font-bold text-[#F4F4F0]">
                      Second model that double-checks
                    </h4>
                    <p className="mt-2 text-base text-[#D4D4D8]">
                      {response.verification.critique}
                    </p>
                  </div>
                )}
              </div>
            )}
          </div>
        </section>
      )}
    </div>
  );
};
