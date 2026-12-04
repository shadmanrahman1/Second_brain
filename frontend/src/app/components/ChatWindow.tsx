import React, { useState, useEffect, useRef, useMemo, useCallback } from 'react';
import { SendHorizontal, Paperclip, Search, BrainCircuit, GraduationCap, Library, Loader2, ChevronDown, Copy, Check, Square, PanelLeft, FileText, Image as ImageIcon, X, Wrench, Sparkles, Brain, RotateCw, Pencil, UploadCloud, Plus, CheckCircle2 } from 'lucide-react';
import { useLocation, useNavigate } from 'react-router-dom';
import { Virtuoso, VirtuosoHandle } from 'react-virtuoso';
import { cn, ModeToggle, Tag, Badge } from './UI';
import { OcrQualityPicker } from './OcrQualityPicker';
import { useChatStore, Mode, StudyResponseProfile } from '../store';
import {
  sendMessage,
  getChatHistory,
  getChatModels,
  getGroupedModels,
  ChatModel,
  GroupedModel,
  ModelGroup,
  triggerPdfProcessing,
  getBillingSummary,
  BillingSummary,
  API_BASE,
  uploadLocalDocument,
  listLocalDocuments,
  PrivacyMode,
  WorkerMode,
} from '../../imports/api';
import { readStream, CitationItem } from '../../imports/streaming';
import { databases, storage, ID, Query, DB_ID, COLLECTIONS, BUCKETS } from '../../imports/appwrite';
import { AssistantMarkdown } from './AssistantMarkdown';
import { ToolCallCard, ToolCallState } from './ToolCallCard';
import { TopContextStrip } from './TopContextStrip';
import { toast } from 'sonner';

const MAX_PASTED_IMAGE_BYTES = 5 * 1024 * 1024;
// Lifted from 20 MB to 100 MB. Per-page Azure DI splitting now handles
// arbitrarily large handwritten/scanned PDFs (azure_ocr.py slices into
// single-page submissions when the whole-doc payload exceeds Azure's
// per-request limit). Appwrite Storage caps individual files at 5 GB; this
// 100 MB ceiling is a UX guardrail, not a hard requirement.
const MAX_PASTED_PDF_BYTES = 100 * 1024 * 1024;
// Above this size, surface a "this will take a few minutes" hint so users
// don't think the upload froze during multi-page OCR.
const LARGE_PDF_NOTICE_THRESHOLD = 50 * 1024 * 1024;
// How many file uploads run in parallel from the composer queue. Three is
// the sweet spot — Appwrite Storage handles concurrent PUTs well and FastAPI
// has plenty of headroom, but going higher saturates the user's uplink.
const UPLOAD_CONCURRENCY = 3;

const STUDY_RESPONSE_PROFILE_OPTIONS: { value: StudyResponseProfile; label: string }[] = [
  { value: 'auto', label: 'Auto' },
  { value: 'quick', label: 'Quick' },
  { value: 'deep', label: 'Deep' },
  { value: 'exam', label: 'Exam' },
  { value: 'visual', label: 'Visual' },
];

interface ActiveSkill {
  slug: string;
  name: string;
  description: string;
}

interface ArtifactRef {
  id: string;
  kind: string;
  title: string;
  version: number;
}

interface MemorySavedRef {
  id: string;
  content: string;
  was_update: boolean;
}

interface Message {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  model?: string;
  timestamp: string;
  isStreaming?: boolean;
  // Agent-flow additions: populated when streaming through /chat/agent/send.
  toolCalls?: ToolCallState[];
  activeSkill?: ActiveSkill | null;
  artifacts?: ArtifactRef[];
  memoriesSaved?: MemorySavedRef[];
  citations?: CitationItem[];
}

function getModelProviderLabel(model: ChatModel): string {
  const inferred = model.id.includes('/')
    ? model.id.split('/')[0].trim().toLowerCase()
    : model.provider.trim().toLowerCase();

  if (inferred === 'openai') return 'OpenAI';
  if (inferred === 'nvidia') return 'NVIDIA';
  if (inferred === 'google') return 'Google';
  if (inferred === 'z-ai' || inferred === 'zai') return 'Z.AI';
  if (inferred === 'groq') return 'Groq';
  if (inferred === 'openrouter') return 'OpenRouter';
  if (!inferred) return 'Other';

  return inferred.charAt(0).toUpperCase() + inferred.slice(1);
}

/**
 * Memory chip rendered under an assistant message — collapses N memory-save
 * pills into one expandable chip so the message stream doesn't get cluttered
 * when the agent saves multiple facts in a single turn.
 */
function MemoryChip({ memories }: { memories: MemorySavedRef[] }) {
  const [open, setOpen] = useState(false);
  const updated = memories.filter(m => m.was_update).length;
  const created = memories.length - updated;
  const summary =
    memories.length === 1
      ? (memories[0].was_update ? 'Memory updated' : 'Memory saved')
      : [created && `${created} saved`, updated && `${updated} updated`]
          .filter(Boolean)
          .join(' · ') + ` (${memories.length} memories)`;

  return (
    <div className="flex flex-col gap-1.5">
      <button
        type="button"
        onClick={() => setOpen(o => !o)}
        className="inline-flex w-fit items-center gap-1.5 px-2 py-1 rounded-md bg-violet-500/10 border border-violet-400/20 text-violet-200 text-[11px] hover:bg-violet-500/15 transition-colors focus-visible:ring-2 focus-visible:ring-violet-400/60"
        title={open ? 'Collapse' : 'Show details'}
      >
        <Brain className="w-3 h-3" />
        {summary}
        <ChevronDown
          className={cn('w-3 h-3 text-violet-300/70 transition-transform', open && 'rotate-180')}
          strokeWidth={2}
        />
      </button>
      {open && (
        <ul className="text-[11px] text-zinc-300 space-y-1 pl-4 border-l border-violet-400/20 ml-1">
          {memories.map(m => (
            <li key={m.id} className="leading-snug">
              <span className="text-violet-300/80 mr-1">{m.was_update ? '↻' : '＋'}</span>
              {m.content}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

/**
 * "Tune" button for the composer header. Hides the Agent toggle + Response
 * Profile selector behind a single icon-button + popover, so the composer
 * row stays clean. Mirrors the GitHub Copilot Chat "model & settings" gear.
 */
function ComposerTuneButton({
  agentMode,
  setAgentMode,
  showResponseProfile,
  studyResponseProfile,
  setStudyResponseProfile,
  selectedModelId,
  setSelectedModelId,
  sourceOnly,
  setSourceOnly,
  privacyMode,
  setPrivacyMode,
  workerMode,
  setWorkerMode,
}: {
  agentMode: boolean;
  setAgentMode: (on: boolean) => void;
  showResponseProfile: boolean;
  studyResponseProfile: StudyResponseProfile;
  setStudyResponseProfile: (p: StudyResponseProfile) => void;
  selectedModelId: string;
  setSelectedModelId: (id: string) => void;
  sourceOnly: boolean;
  setSourceOnly: (on: boolean) => void;
  privacyMode: PrivacyMode;
  setPrivacyMode: (m: PrivacyMode) => void;
  workerMode: WorkerMode;
  setWorkerMode: (m: WorkerMode) => void;
}) {
  const [open, setOpen] = useState(false);
  const popRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const onDoc = (e: MouseEvent) => {
      if (!popRef.current) return;
      if (!popRef.current.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') setOpen(false); };
    document.addEventListener('mousedown', onDoc);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDoc);
      document.removeEventListener('keydown', onKey);
    };
  }, [open]);

  return (
    <div className="relative" ref={popRef}>
      <button
        type="button"
        onClick={() => setOpen(v => !v)}
        data-testid="composer-tune-btn"
        className={cn(
          'inline-flex items-center gap-1.5 px-2 py-1 rounded-md text-[11px] font-medium border transition-colors focus-visible:ring-2 focus-visible:ring-emerald-500/60',
          'border-white/10 bg-white/[0.03] text-zinc-300 hover:bg-white/10',
          open && 'bg-white/10',
        )}
        title="Tune assistant (agent, privacy, source-only, response style)"
        aria-haspopup="dialog"
        aria-expanded={open}
      >
        <Wrench className={cn('w-3 h-3', agentMode ? 'text-emerald-300' : 'text-zinc-500')} />
        Tune
      </button>

      {open && (
        <div
          role="dialog"
          aria-label="Tune assistant"
          className="absolute z-30 bottom-full left-0 mb-2 w-[300px] rounded-xl border border-white/10 bg-[#161616] shadow-2xl p-3 space-y-3 animate-in fade-in zoom-in-95 duration-150"
        >
          {/* Agent toggle */}
          <div className="flex items-center justify-between gap-3">
            <div className="min-w-0">
              <div className="text-[12px] font-medium text-zinc-100">Agent mode</div>
              <div className="text-[10px] text-zinc-500 leading-snug">
                Lets the model call tools, create artifacts, use skills.
              </div>
            </div>
            <button
              type="button"
              role="switch"
              aria-checked={agentMode}
              onClick={() => setAgentMode(!agentMode)}
              className={cn(
                'relative w-9 h-5 rounded-full transition-colors shrink-0',
                agentMode ? 'bg-emerald-500/80' : 'bg-zinc-700',
              )}
            >
              <span
                className={cn(
                  'absolute top-0.5 w-4 h-4 rounded-full bg-white transition-all',
                  agentMode ? 'left-[18px]' : 'left-0.5',
                )}
              />
            </button>
          </div>

          {/* Source-only toggle */}
          <div className="flex items-center justify-between gap-3 border-t border-white/5 pt-2.5">
            <div className="min-w-0">
              <div className="text-[12px] font-medium text-zinc-100">Source-only grounding</div>
              <div className="text-[10px] text-zinc-500 leading-snug">
                Block web search; answer strictly from uploaded docs &amp; memory.
              </div>
            </div>
            <button
              type="button"
              role="switch"
              aria-checked={sourceOnly}
              data-testid="source-only-switch"
              onClick={() => setSourceOnly(!sourceOnly)}
              className={cn(
                'relative w-9 h-5 rounded-full transition-colors shrink-0',
                sourceOnly ? 'bg-amber-500/80' : 'bg-zinc-700',
              )}
            >
              <span
                className={cn(
                  'absolute top-0.5 w-4 h-4 rounded-full bg-white transition-all',
                  sourceOnly ? 'left-[18px]' : 'left-0.5',
                )}
              />
            </button>
          </div>

          {/* Privacy mode */}
          <div className="border-t border-white/5 pt-2.5">
            <div className="text-[12px] font-medium text-zinc-100 mb-1.5">Privacy boundary</div>
            <div className="grid grid-cols-3 gap-1">
              {([
                { value: 'local_only', label: 'Local-Only' },
                { value: 'local_default', label: 'Local Default' },
                { value: 'configured_external', label: 'External OK' },
              ] as const).map(opt => (
                <button
                  key={opt.value}
                  type="button"
                  onClick={() => setPrivacyMode(opt.value)}
                  className={cn(
                    'text-[10px] px-1.5 py-1.5 rounded-md border transition-colors',
                    privacyMode === opt.value
                      ? 'bg-emerald-500/15 border-emerald-500/30 text-emerald-200'
                      : 'bg-white/[0.02] border-white/10 text-zinc-400 hover:text-zinc-200 hover:bg-white/5',
                  )}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          {/* Worker mode */}
          <div className="border-t border-white/5 pt-2.5">
            <div className="text-[12px] font-medium text-zinc-100 mb-1.5">Worker engine</div>
            <div className="grid grid-cols-3 gap-1">
              {([
                { value: 'agent', label: 'Agent' },
                { value: 'direct', label: 'Direct' },
                { value: 'opencode', label: 'OpenCode' },
              ] as const).map(opt => (
                <button
                  key={opt.value}
                  type="button"
                  onClick={() => setWorkerMode(opt.value)}
                  className={cn(
                    'text-[10px] px-1.5 py-1.5 rounded-md border transition-colors',
                    workerMode === opt.value
                      ? 'bg-indigo-500/20 border-indigo-500/35 text-indigo-200'
                      : 'bg-white/[0.02] border-white/10 text-zinc-400 hover:text-zinc-200 hover:bg-white/5',
                  )}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          {showResponseProfile && (
            <>
              <div className="border-t border-white/5" />
              <div>
                <div className="text-[12px] font-medium text-zinc-100 mb-1.5">Response depth</div>
                <div className="grid grid-cols-3 gap-1">
                  {STUDY_RESPONSE_PROFILE_OPTIONS.map(opt => (
                    <button
                      key={opt.value}
                      type="button"
                      onClick={() => {
                        setStudyResponseProfile(opt.value);
                        // C5 Deep affordance: suggest Kimi K2-Thinking when
                        // user picks Deep and is on a free model.
                        if (opt.value === 'deep' && selectedModelId.endsWith(':free')) {
                          setTimeout(() => {
                            const ok = window.confirm(
                              'Deep mode works best with Kimi K2-Thinking (0.9 BDT/turn). Switch model?'
                            );
                            if (ok) setSelectedModelId('moonshotai/kimi-k2-thinking');
                          }, 80);
                        }
                      }}
                      className={cn(
                        'text-[11px] px-2 py-1.5 rounded-md border transition-colors',
                        studyResponseProfile === opt.value
                          ? 'bg-emerald-500/15 border-emerald-500/30 text-emerald-200'
                          : 'bg-white/[0.02] border-white/10 text-zinc-400 hover:text-zinc-200 hover:bg-white/5',
                      )}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
                <p className="text-[10px] text-zinc-500 mt-1.5 leading-snug">
                  Auto detects intent from your message. Override for one-off control.
                </p>
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
}

/**
 * Composer attachment popover — replaces the old single-purpose paperclip
 * that opened the full Document Library panel. Frontier-style UX:
 *
 *   📎 → popover
 *        ├── Upload PDF
 *        ├── Open Document Library
 *        └── Quick-toggle list of recent docs in this scope
 *
 * Each row in the list shows the doc filename + OCR profile badge + a
 * checkbox; clicking flips `studyDocumentIdsByScope[scope]` so the doc
 * rides along with the next message. Selected docs appear as pills above
 * the textarea (see AttachmentsBar below).
 */
type LiteDoc = {
  $id: string;
  filename: string;
  status: 'pending' | 'processing' | 'ready' | 'error';
  processing_profile?: string;
  chunk_count?: number;
};

function AttachComposerButton({
  scopeId,
  selectedDocIds,
  onToggleDoc,
  onOpenLibrary,
  onPickFile,
  isUploading,
  uploadProgress,
}: {
  scopeId: string;
  selectedDocIds: string[];
  onToggleDoc: (docId: string) => void;
  onOpenLibrary: () => void;
  onPickFile: () => void;
  isUploading: boolean;
  uploadProgress: { completed: number; total: number } | null;
}) {
  const [open, setOpen] = useState(false);
  const [docs, setDocs] = useState<LiteDoc[] | null>(null);
  const [loading, setLoading] = useState(false);
  const isLocalMode = useChatStore(s => s.isLocalMode);
  const popRef = useRef<HTMLDivElement>(null);

  // Lazy-load on first open. Refresh each open so newly-uploaded docs surface
  // without a panel round-trip.
  useEffect(() => {
    if (!open) return;
    setLoading(true);
    if (isLocalMode) {
      listLocalDocuments(scopeId)
        .then(res => setDocs(res.map(d => ({
          $id: d.id,
          filename: d.filename,
          status: d.status as LiteDoc['status'],
          processing_profile: d.processing_profile,
          chunk_count: d.chunk_count,
        }))))
        .catch(() => setDocs([]))
        .finally(() => setLoading(false));
      return;
    }
    databases.listDocuments(DB_ID, COLLECTIONS.documents, [
      Query.equal('project_id', scopeId),
      Query.orderDesc('$createdAt'),
      Query.limit(12),
    ])
      .then(res => setDocs(res.documents as unknown as LiteDoc[]))
      .catch(() => setDocs([]))
      .finally(() => setLoading(false));
  }, [open, scopeId, isLocalMode]);

  useEffect(() => {
    if (!open) return;
    const onDoc = (e: MouseEvent) => {
      if (!popRef.current) return;
      if (!popRef.current.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') setOpen(false); };
    document.addEventListener('mousedown', onDoc);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDoc);
      document.removeEventListener('keydown', onKey);
    };
  }, [open]);

  return (
    <div className="relative" ref={popRef}>
      <button
        type="button"
        onClick={() => setOpen(v => !v)}
        className={cn(
          'relative p-2 hover:bg-white/10 rounded-xl text-zinc-400 hover:text-emerald-400 transition-colors',
          open && 'bg-white/10 text-emerald-400',
        )}
        title="Attach files"
        aria-haspopup="dialog"
        aria-expanded={open}
      >
        <Paperclip className="w-5 h-5" strokeWidth={1.5} />
        {selectedDocIds.length > 0 && (
          <span
            className="absolute -top-0.5 -right-0.5 min-w-[16px] h-[16px] px-1 rounded-full bg-emerald-500 text-[9px] font-bold text-white flex items-center justify-center"
            title={`${selectedDocIds.length} attached`}
          >
            {selectedDocIds.length}
          </span>
        )}
      </button>

      {open && (
        <div
          role="dialog"
          aria-label="Attach files"
          className="absolute z-40 bottom-full left-0 mb-2 w-[320px] rounded-xl border border-white/10 bg-[#161616] shadow-2xl p-2 animate-in fade-in zoom-in-95 duration-150"
        >
          <div className="px-2 pt-1 pb-2 flex items-center justify-between">
            <span className="text-[11px] font-medium text-zinc-200">Attach</span>
            <span className="text-[10px] text-zinc-500 font-mono">Azure DI · Qdrant</span>
          </div>

          <button
            type="button"
            onClick={() => { setOpen(false); onPickFile(); }}
            disabled={isUploading}
            className="w-full flex items-center gap-2 px-2.5 py-2 rounded-md text-[12px] text-zinc-200 hover:bg-white/5 transition-colors disabled:opacity-40"
          >
            {isUploading ? (
              <Loader2 className="w-3.5 h-3.5 text-emerald-400 animate-spin" />
            ) : (
              <UploadCloud className="w-3.5 h-3.5 text-emerald-400" />
            )}
            {isUploading && uploadProgress
              ? `Uploading ${uploadProgress.completed}/${uploadProgress.total}…`
              : 'Upload PDFs'}
            <span className="ml-auto text-[10px] text-zinc-500">multi · max 100MB</span>
          </button>

          {/* OCR Quality row — compact picker sits right in the popover */}
          <div className="flex items-center gap-2 px-2.5 py-1.5">
            <span className="text-[11px] text-zinc-400 flex-shrink-0">Quality:</span>
            <OcrQualityPicker value={pdfOcrQualityMode ?? 'standard'} onChange={setPdfOcrQualityMode} compact />
          </div>

          <button
            type="button"
            onClick={() => { setOpen(false); onOpenLibrary(); }}
            className="w-full flex items-center gap-2 px-2.5 py-2 rounded-md text-[12px] text-zinc-200 hover:bg-white/5 transition-colors"
          >
            <Library className="w-3.5 h-3.5 text-zinc-400" />
            Open Document Library
            <span className="ml-auto text-[10px] text-zinc-500">manage</span>
          </button>

          <div className="border-t border-white/5 my-1" />

          <div className="px-2 pt-1 pb-1 flex items-center justify-between">
            <span className="text-[10px] uppercase tracking-wide text-zinc-500">In this scope</span>
            <span className="text-[10px] text-zinc-600">{docs?.length ?? 0}</span>
          </div>

          {loading && (
            <div className="px-3 py-3 text-[11px] text-zinc-500 flex items-center gap-2">
              <Loader2 className="w-3 h-3 animate-spin" /> Loading documents…
            </div>
          )}

          {!loading && docs?.length === 0 && (
            <div className="px-3 py-3 text-[11px] text-zinc-500 italic">
              No documents yet. Upload to start.
            </div>
          )}

          <div className="max-h-[220px] overflow-y-auto custom-scrollbar">
            {docs?.map(doc => {
              const isReady = doc.status === 'ready';
              const isSelected = selectedDocIds.includes(doc.$id);
              const profile = (doc.processing_profile || 'auto').toLowerCase();
              return (
                <button
                  key={doc.$id}
                  type="button"
                  disabled={!isReady}
                  onClick={() => onToggleDoc(doc.$id)}
                  className={cn(
                    'w-full flex items-center gap-2 px-2.5 py-1.5 rounded-md text-left transition-colors',
                    isSelected
                      ? 'bg-emerald-500/10 text-emerald-100 hover:bg-emerald-500/15'
                      : isReady
                        ? 'text-zinc-300 hover:bg-white/5'
                        : 'text-zinc-500 opacity-60 cursor-not-allowed',
                  )}
                  title={isReady ? doc.filename : `${doc.status}…`}
                >
                  <FileText
                    className={cn('w-3.5 h-3.5 shrink-0', isSelected ? 'text-emerald-400' : 'text-zinc-500')}
                  />
                  <span className="text-[12px] truncate flex-1">{doc.filename}</span>
                  {profile !== 'auto' && (
                    <span
                      className="text-[9px] uppercase font-mono px-1 py-0.5 rounded bg-white/[0.04] border border-white/10 text-zinc-400 shrink-0"
                      title={`OCR profile: ${profile}`}
                    >
                      {profile.slice(0, 4)}
                    </span>
                  )}
                  {isSelected ? (
                    <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                  ) : isReady ? (
                    <Plus className="w-3.5 h-3.5 text-zinc-500 shrink-0" />
                  ) : (
                    <Loader2 className="w-3 h-3 animate-spin text-amber-400 shrink-0" />
                  )}
                </button>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}

/**
 * Pill bar above the textarea — shows every PDF currently riding along with
 * the next user turn (chat-scope selection from studyDocumentIdsByScope) plus
 * any pasted images. ChatGPT-style: each pill has an ✕ to remove. Keeps the
 * "what am I sending?" answer visible at all times instead of hidden behind
 * the documents side-panel.
 */
function AttachmentsBar({
  selectedDocs,
  onRemoveDoc,
  pastedImages,
  onRemoveImage,
  onClearAllImages,
  isProcessingPastedPdf,
  pasteNotice,
  onDismissNotice,
}: {
  selectedDocs: LiteDoc[];
  onRemoveDoc: (id: string) => void;
  pastedImages: { dataUrl: string; name: string }[];
  onRemoveImage: (idx: number) => void;
  onClearAllImages: () => void;
  isProcessingPastedPdf: boolean;
  pasteNotice: string | null;
  onDismissNotice: () => void;
}) {
  const hasDocs = selectedDocs.length > 0;
  const hasImages = pastedImages.length > 0;
  if (!hasDocs && !hasImages && !isProcessingPastedPdf && !pasteNotice) return null;

  return (
    <div className="px-2 sm:px-3 pb-1 space-y-2">
      {hasDocs && (
        <div className="flex flex-wrap gap-1.5">
          {selectedDocs.map(doc => {
            const profile = (doc.processing_profile || 'auto').toLowerCase();
            return (
              <span
                key={doc.$id}
                className="inline-flex items-center gap-1.5 max-w-[260px] pl-1.5 pr-1 py-0.5 rounded-md bg-emerald-500/10 border border-emerald-500/25 text-emerald-100 text-[11px]"
              >
                <FileText className="w-3 h-3 text-emerald-400 shrink-0" />
                <span className="truncate" title={doc.filename}>{doc.filename}</span>
                {profile !== 'auto' && (
                  <span
                    className="text-[9px] uppercase font-mono px-1 py-px rounded bg-white/[0.05] border border-white/10 text-zinc-300/80 shrink-0"
                    title={`OCR: ${profile}`}
                  >
                    {profile.slice(0, 4)}
                  </span>
                )}
                <button
                  type="button"
                  onClick={() => onRemoveDoc(doc.$id)}
                  className="p-0.5 rounded hover:bg-white/10 hover:text-white text-emerald-300/80 transition-colors"
                  title="Remove from this chat"
                  aria-label={`Remove ${doc.filename}`}
                >
                  <X className="w-3 h-3" strokeWidth={2.5} />
                </button>
              </span>
            );
          })}
        </div>
      )}

      {hasImages && (
        <div className="rounded-xl border border-white/10 bg-black/25 px-2 py-2">
          <div className="flex items-center justify-between mb-1.5 px-0.5">
            <p className="text-[10px] uppercase tracking-wide text-emerald-400">
              {pastedImages.length} image{pastedImages.length > 1 ? 's' : ''} attached
            </p>
            {pastedImages.length > 1 && (
              <button
                onClick={onClearAllImages}
                className="text-[10px] text-zinc-500 hover:text-zinc-200 transition-colors"
              >
                Clear all
              </button>
            )}
          </div>
          <div className="flex gap-2 overflow-x-auto custom-scrollbar pb-1">
            {pastedImages.map((img, idx) => (
              <div
                key={`${img.name}-${idx}`}
                className="relative shrink-0 group"
                title={img.name || 'clipboard image'}
              >
                <div className="w-16 h-16 rounded-lg overflow-hidden border border-white/10 bg-zinc-900/60">
                  <img src={img.dataUrl} alt={img.name || 'pasted'} className="w-full h-full object-cover" />
                </div>
                <button
                  onClick={() => onRemoveImage(idx)}
                  className="absolute -top-1.5 -right-1.5 p-0.5 rounded-full bg-zinc-900 border border-white/15 text-zinc-300 hover:text-white hover:bg-red-500/30 hover:border-red-500/40 transition-colors opacity-90"
                  title="Remove this image"
                  aria-label={`Remove image ${idx + 1}`}
                >
                  <X className="w-3 h-3" strokeWidth={2} />
                </button>
              </div>
            ))}
          </div>
        </div>
      )}

      {isProcessingPastedPdf && (
        <div className="flex items-center justify-between gap-3 rounded-xl border border-emerald-500/20 bg-emerald-500/10 px-2.5 py-2 text-xs text-emerald-300">
          <div className="flex items-center gap-2 min-w-0">
            <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" />
            <span className="truncate">Processing pasted PDF in Documents…</span>
          </div>
          <button
            onClick={onDismissNotice}
            className="p-1 rounded-md text-emerald-200/70 hover:text-emerald-100 hover:bg-emerald-500/20 transition-colors"
            title="Dismiss"
          >
            <X className="w-3.5 h-3.5" strokeWidth={1.8} />
          </button>
        </div>
      )}

      {!!pasteNotice && !isProcessingPastedPdf && (
        <div className="flex items-center justify-between gap-3 rounded-xl border border-white/10 bg-black/25 px-2.5 py-2 text-xs text-zinc-300">
          <div className="flex items-center gap-2 min-w-0">
            {pasteNotice.toLowerCase().includes('pdf') ? (
              <FileText className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
            ) : (
              <ImageIcon className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
            )}
            <span className="truncate">{pasteNotice}</span>
          </div>
          <button
            onClick={onDismissNotice}
            className="p-1 rounded-md text-zinc-500 hover:text-zinc-200 hover:bg-white/5 transition-colors"
            title="Clear attachment notice"
          >
            <X className="w-3.5 h-3.5" strokeWidth={1.8} />
          </button>
        </div>
      )}
    </div>
  );
}

function deriveChatTitle(query: string): string {
  const cleaned = query.replace(/\s+/g, ' ').trim();
  if (!cleaned) return 'New Chat';
  const words = cleaned.split(' ');
  const short = words.slice(0, 8).join(' ');
  return short.length > 48 ? `${short.slice(0, 48).trim()}...` : short;
}

export function ChatWindow({ chatId, onOpenPanel }: { chatId: string, onOpenPanel: (panel: 'pdf') => void }) {
  const location = useLocation();
  const navigate = useNavigate();
  const [inputMessage, setInputMessage] = useState('');
  const [messages, setMessages] = useState<Message[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [models, setModels] = useState<ChatModel[]>([]);
  const [modelMenuOpen, setModelMenuOpen] = useState(false);
  const [modelSearch, setModelSearch] = useState('');
  // Grouped model state from /chat/models/grouped
  const [groupedModelData, setGroupedModelData] = useState<{ groups: ModelGroup[]; default_model: string } | null>(null);
  const [activeGroupTab, setActiveGroupTab] = useState<'free' | 'cheap_paid' | 'premium'>('free');
  const [copiedMessageId, setCopiedMessageId] = useState<string | null>(null);
  // ChatGPT-style inline edit: when set, this user message is editable in place.
  const [editingMessageId, setEditingMessageId] = useState<string | null>(null);
  const [editingDraft, setEditingDraft] = useState('');
  const [assistantStatus, setAssistantStatus] = useState<'idle' | 'thinking' | 'responding'>('idle');
  const [lastUsage, setLastUsage] = useState<{ in: number; out: number } | undefined>();
  // Multiple images can ride along on a single user turn. We keep them in
  // order: oldest paste first → rightmost in the UI strip. Each item carries
  // its display name for the "Image attached: foo.png" placeholder line.
  const [pastedImages, setPastedImages] = useState<{ dataUrl: string; name: string }[]>([]);
  const [isProcessingPastedPdf, setIsProcessingPastedPdf] = useState(false);
  const [pasteNotice, setPasteNotice] = useState<string | null>(null);
  const {
    mode,
    setMode,
    user,
    isLocalMode,
    activeProjectId,
    activeDocumentId,
    pdfProcessingProfile,
    pdfOcrQualityMode,
    setPdfOcrQualityMode,
    studyResponseProfile,
    setStudyResponseProfile,
    setActiveDocument,
    studyDocumentIdsByScope,
    setStudyDocumentIdsForScope,
    toggleStudyDocumentForScope,
    isSidebarOpen,
    toggleSidebar,
    agentMode,
    setAgentMode,
    sourceOnly,
    setSourceOnly,
    privacyMode,
    setPrivacyMode,
    workerMode,
    setWorkerMode,
    viewerPageIndex,
    openDocViewer,
    openArtifactPanel,
    autoExtractMemories,
    selectedModelId,
    setSelectedModelId,
  } = useChatStore();
  // Alias for readability — keeps the rest of the file's call sites short.
  const selectedModel = selectedModelId ?? '';
  const setSelectedModel = setSelectedModelId;
  const modelMenuRef = useRef<HTMLDivElement>(null);
  const activeReaderRef = useRef<ReadableStreamDefaultReader<Uint8Array> | null>(null);
  const pendingInitialPromptRef = useRef<string | null>(null);
  const stopRequestedRef = useRef(false);
  const shouldAutoScrollRef = useRef(true);
  const virtuosoRef = useRef<VirtuosoHandle | null>(null);

  const modes: { id: Mode, label: string, icon: React.ElementType }[] = [
    { id: 'study', label: 'Study', icon: GraduationCap },
    { id: 'question_bank', label: 'Q&A', icon: Library },
    { id: 'research', label: 'Research', icon: Search },
  ];

  const userInitial = (user?.name || user?.email || 'U').charAt(0).toUpperCase();
  const selectedModelMeta = useMemo(
    () => models.find(m => m.id === selectedModel),
    [models, selectedModel]
  );

  const filteredModels = useMemo(() => {
    const q = modelSearch.trim().toLowerCase();
    return models.filter(m => {
      if (!q) return m.supports_chat;
      return (
        m.supports_chat
        && (m.label.toLowerCase().includes(q) || m.id.toLowerCase().includes(q) || m.provider.toLowerCase().includes(q))
      );
    });
  }, [models, modelSearch]);

  const groupedModels = useMemo(() => {
    const groups = new Map<string, ChatModel[]>();

    for (const model of filteredModels) {
      const provider = getModelProviderLabel(model);
      const list = groups.get(provider) ?? [];
      list.push(model);
      groups.set(provider, list);
    }

    return Array.from(groups.entries())
      .map(([provider, items]) => ({
        provider,
        items: items.sort((a, b) => a.label.localeCompare(b.label)),
      }))
      .sort((a, b) => a.provider.localeCompare(b.provider));
  }, [filteredModels]);

  const contextScopeId = activeProjectId || `chat:${chatId}`;
  const selectedDocIdsForScope = studyDocumentIdsByScope[contextScopeId] ?? [];

  // ── Soft-block: when over budget, downgrade default to a free model + show
  // a banner. We poll /billing/summary every 60s while the chat is open. One
  // auto-downgrade per "budget-hit" event so we don't fight the user if they
  // manually flip back to a paid model to confirm a single turn.
  const [billing, setBilling] = useState<BillingSummary | null>(null);
  const [softBlockBannerDismissed, setSoftBlockBannerDismissed] = useState(false);
  const [didAutoDowngrade, setDidAutoDowngrade] = useState(false);
  useEffect(() => {
    if (!user?.$id) return;
    let cancelled = false;
    const refresh = () => {
      getBillingSummary()
        .then(s => { if (!cancelled) setBilling(s); })
        .catch(() => {});
    };
    refresh();
    const interval = window.setInterval(refresh, 60_000);
    return () => { cancelled = true; window.clearInterval(interval); };
  }, [user?.$id]);

  const isOverBudget = !!billing && (billing.over_budget_openrouter || billing.over_hard_ceiling);
  const isPaidModel = !!selectedModel && !selectedModel.endsWith(':free');

  useEffect(() => {
    // Auto-downgrade once when crossing the budget line. Skip if the current
    // model is already free or the user explicitly switched back to paid in
    // this session (didAutoDowngrade tracks whether we already swapped).
    if (!billing || !isOverBudget || didAutoDowngrade || !isPaidModel) return;
    const firstFree = (groupedModelData?.groups.find(g => g.group === 'free')?.models ?? [])[0];
    if (firstFree) {
      setSelectedModel(firstFree.id);
      setDidAutoDowngrade(true);
      setSoftBlockBannerDismissed(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isOverBudget, isPaidModel, billing?.over_budget_openrouter, billing?.over_hard_ceiling]);

  // Reset the auto-downgrade memory when the budget situation clears so the
  // next time it hits we can downgrade again.
  useEffect(() => {
    if (!isOverBudget && didAutoDowngrade) setDidAutoDowngrade(false);
  }, [isOverBudget, didAutoDowngrade]);

  // Lightweight metadata cache for the selected-docs pill bar. We fetch only
  // the ids currently in scope so the header doesn't re-render on every doc
  // upload elsewhere. Refreshed when the selection set changes.
  const [selectedDocsMeta, setSelectedDocsMeta] = useState<LiteDoc[]>([]);
  useEffect(() => {
    const ids = selectedDocIdsForScope;
    if (ids.length === 0) {
      setSelectedDocsMeta([]);
      return;
    }
    let cancelled = false;
    (async () => {
      if (isLocalMode) {
        try {
          const allLocal = await listLocalDocuments(contextScopeId);
          if (cancelled) return;
          const byId = new Map(allLocal.map(d => [d.id, d]));
          const matched: LiteDoc[] = [];
          for (const id of ids) {
            const d = byId.get(id);
            if (d) {
              matched.push({
                $id: d.id,
                filename: d.filename,
                status: d.status as LiteDoc['status'],
                processing_profile: d.processing_profile,
                chunk_count: d.chunk_count,
              });
            }
          }
          setSelectedDocsMeta(matched);
        } catch {
          if (!cancelled) setSelectedDocsMeta([]);
        }
        return;
      }
      const results = await Promise.all(
        ids.map(id => databases.getDocument(DB_ID, COLLECTIONS.documents, id)
          .then(d => d as unknown as LiteDoc)
          .catch(() => null))
      );
      if (cancelled) return;
      setSelectedDocsMeta(results.filter((d): d is LiteDoc => !!d));
    })();
    return () => { cancelled = true; };
  }, [selectedDocIdsForScope.join('|'), isLocalMode, contextScopeId]); // eslint-disable-line react-hooks/exhaustive-deps

  // File input for the paperclip-popover "Upload PDF" action. Supports
  // multi-file batches: each file goes through the same upload + process
  // pipeline as the pasted-PDF path, but with a concurrency cap of
  // UPLOAD_CONCURRENCY so 10 files don't open 10 simultaneous PUTs.
  const composerFileInputRef = useRef<HTMLInputElement>(null);
  const [composerUploadProgress, setComposerUploadProgress] = useState<{
    inFlight: number;
    completed: number;
    total: number;
  } | null>(null);
  const isComposerUploading = !!composerUploadProgress && composerUploadProgress.completed < composerUploadProgress.total;

  const uploadOneFile = async (file: File): Promise<{ ok: boolean; name: string; error?: string }> => {
    const lower = file.name.toLowerCase();
    const isPdf = lower.endsWith('.pdf');
    const isImage = /\.(png|jpe?g|webp)$/.test(lower);
    if (!isPdf && !isImage) {
      return { ok: false, name: file.name, error: 'not a PDF or image' };
    }
    if (file.size > MAX_PASTED_PDF_BYTES) {
      return { ok: false, name: file.name, error: 'over 100 MB' };
    }
    try {
      if (isLocalMode) {
        const res = await uploadLocalDocument({
          file,
          projectId: contextScopeId,
          processingProfile: pdfProcessingProfile,
          qualityMode: pdfOcrQualityMode,
          privacyMode,
        });
        if (!selectedDocIdsForScope.includes(res.document.id)) {
          toggleStudyDocumentForScope(contextScopeId, res.document.id);
        }
        setActiveDocument(res.document.id);
        if (res.deduplicated) {
          toast.info(`${file.name} already indexed (reused existing v${res.document.version_num}).`);
        }
        return { ok: true, name: file.name };
      }
      if (!isPdf) {
        return { ok: false, name: file.name, error: 'images require Local Workspace' };
      }
      const uploadedFile = await storage.createFile(BUCKETS.pdfUploads, ID.unique(), file);
      const docRecord = await databases.createDocument(DB_ID, COLLECTIONS.documents, ID.unique(), {
        project_id: contextScopeId,
        storage_file_id: uploadedFile.$id,
        filename: file.name,
        status: 'pending',
        chunk_count: 0,
      });
      await triggerPdfProcessing(docRecord.$id, uploadedFile.$id, pdfProcessingProfile, pdfOcrQualityMode);
      toggleStudyDocumentForScope(contextScopeId, docRecord.$id);
      setActiveDocument(docRecord.$id);
      return { ok: true, name: file.name };
    } catch (err) {
      console.error('Composer upload failed', file.name, err);
      return { ok: false, name: file.name, error: err instanceof Error ? err.message : 'upload failed' };
    }
  };

  const handleComposerFilesPicked = async (files: FileList | File[]) => {
    if (!user) {
      setPasteNotice('Please sign in before uploading files.');
      return;
    }

    const list = Array.from(files);
    if (list.length === 0) return;

    const large = list.filter(f => f.size > LARGE_PDF_NOTICE_THRESHOLD);
    if (large.length > 0) {
      setPasteNotice(
        `${large.length === 1 ? 'This is' : `${large.length} files are`} over 50 MB — OCR may take a few minutes per file.`
      );
    } else {
      setPasteNotice(null);
    }

    setComposerUploadProgress({ inFlight: 0, completed: 0, total: list.length });

    // Bounded concurrency: keep UPLOAD_CONCURRENCY workers pulling from the
    // queue until everything's done. Each worker upserts state inside its
    // resolved callback so the progress counter is always accurate.
    const queue = [...list];
    const failures: { name: string; error?: string }[] = [];
    const worker = async () => {
      while (true) {
        const file = queue.shift();
        if (!file) return;
        setComposerUploadProgress(p => p && { ...p, inFlight: p.inFlight + 1 });
        const r = await uploadOneFile(file);
        if (!r.ok) failures.push({ name: r.name, error: r.error });
        setComposerUploadProgress(p => p && {
          ...p,
          inFlight: p.inFlight - 1,
          completed: p.completed + 1,
        });
      }
    };
    await Promise.all(Array.from({ length: Math.min(UPLOAD_CONCURRENCY, list.length) }, worker));

    if (failures.length > 0) {
      const head = failures.slice(0, 2).map(f => `${f.name}${f.error ? ` (${f.error})` : ''}`).join(', ');
      const more = failures.length > 2 ? ` +${failures.length - 2} more` : '';
      setPasteNotice(`Some uploads failed: ${head}${more}`);
    } else {
      setPasteNotice(`Uploaded ${list.length} file${list.length === 1 ? '' : 's'}. Processing started.`);
    }

    // Clear progress so the spinner stops; keep it on screen if the user
    // re-opens the popover.
    window.setTimeout(() => setComposerUploadProgress(null), 800);
  };

  useEffect(() => {
    let cancelled = false;
    // Load grouped models (new endpoint) + fallback to flat catalog.
    getGroupedModels()
      .then(data => {
        if (cancelled) return;
        setGroupedModelData(data);
        // Build flat models list for TopContextStrip label lookup.
        const allModels = data.groups.flatMap(g => g.models).map(m => ({
          id: m.id, label: m.label, provider: '', supports_chat: true,
        } as ChatModel));
        setModels(allModels);
        const stillExists = selectedModel && allModels.some(m => m.id === selectedModel);
        if (!stillExists) setSelectedModel(data.default_model);
      })
      .catch(() => {
        // Fallback to legacy flat catalog.
        getChatModels()
          .then(catalog => {
            if (cancelled) return;
            const chatModels = catalog.filter(m => m.supports_chat);
            setModels(chatModels);
            const stillExists = selectedModel && chatModels.some(m => m.id === selectedModel);
            if (!stillExists && chatModels.length > 0) setSelectedModel(chatModels[0].id);
          })
          .catch(() => { if (!cancelled) setModels([]); });
      });
    return () => { cancelled = true; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    const closeOnOutsideClick = (e: MouseEvent) => {
      if (!modelMenuRef.current) return;
      if (!modelMenuRef.current.contains(e.target as Node)) {
        setModelMenuOpen(false);
      }
    };
    document.addEventListener('mousedown', closeOnOutsideClick);
    return () => document.removeEventListener('mousedown', closeOnOutsideClick);
  }, []);

  // Load real history from Appwrite on chat change
  useEffect(() => {
    let cancelled = false;
    shouldAutoScrollRef.current = true;
    setMessages([]);
    setIsLoading(true);

    getChatHistory(chatId)
      .then(history => {
        if (cancelled) return;
        if (history.length === 0) {
          setMessages([]);
        } else {
          setMessages(history.map((m, i) => ({
            id: `h${i}`,
            role: m.role as 'user' | 'assistant',
            content: m.content,
            model: m.model,
            citations: Array.isArray((m as { citations?: CitationItem[] }).citations)
              ? (m as { citations?: CitationItem[] }).citations
              : undefined,
            timestamp: '',
          })));
        }
      })
      .catch(() => {
        if (!cancelled) setMessages([]);
      })
      .finally(() => { if (!cancelled) setIsLoading(false); });

    return () => { cancelled = true; };
  }, [chatId]);

  // Auto-scroll during streaming is handled by Virtuoso's `followOutput` prop
  // below; we just need to nudge it when a brand-new chat loads.
  useEffect(() => {
    if (!virtuosoRef.current) return;
    if (messages.length === 0) return;
    virtuosoRef.current.scrollToIndex({ index: messages.length - 1, align: 'end' });
  }, [chatId]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    const navState = location.state as { initialPrompt?: string; autoSend?: boolean } | null;
    const initialPrompt = (navState?.initialPrompt ?? '').trim();

    if (!navState?.autoSend || !initialPrompt) return;

    pendingInitialPromptRef.current = initialPrompt;
    navigate(location.pathname, { replace: true, state: null });
  }, [chatId, location.pathname, location.state, navigate]);

  useEffect(() => {
    return () => {
      if (activeReaderRef.current) {
        stopRequestedRef.current = true;
        void activeReaderRef.current.cancel().catch(() => {});
        activeReaderRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    setPastedImages([]);
    setPasteNotice(null);
    setIsProcessingPastedPdf(false);
  }, [chatId]);

  const readFileAsDataUrl = (file: File): Promise<string> => (
    new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result || ''));
      reader.onerror = () => reject(new Error('Failed to read pasted image.'));
      reader.readAsDataURL(file);
    })
  );

  const handlePastedPdf = async (file: File) => {
    if (!user) {
      setPasteNotice('Please sign in before pasting files.');
      return;
    }

    setIsProcessingPastedPdf(true);
    setPasteNotice(null);

    try {
      const scopeId = activeProjectId || `chat:${chatId}`;
      if (isLocalMode) {
        const res = await uploadLocalDocument({
          file,
          projectId: scopeId,
          processingProfile: pdfProcessingProfile,
          qualityMode: pdfOcrQualityMode,
          privacyMode,
        });
        if (!selectedDocIdsForScope.includes(res.document.id)) {
          toggleStudyDocumentForScope(scopeId, res.document.id);
        }
        setActiveDocument(res.document.id);
        setMode('study');
        setPasteNotice(
          res.deduplicated
            ? `PDF already indexed: ${file.name} (v${res.document.version_num}).`
            : `PDF indexed: ${file.name}. Ready for citation-grounded Q&A.`
        );
        return;
      }
      const uploadedFile = await storage.createFile(BUCKETS.pdfUploads, ID.unique(), file);
      const docRecord = await databases.createDocument(DB_ID, COLLECTIONS.documents, ID.unique(), {
        project_id: scopeId,
        storage_file_id: uploadedFile.$id,
        filename: file.name,
        status: 'pending',
        chunk_count: 0,
      });

      await triggerPdfProcessing(docRecord.$id, uploadedFile.$id, pdfProcessingProfile, pdfOcrQualityMode);
      setActiveDocument(docRecord.$id);
      setMode('study');
      setPasteNotice(`PDF pasted: ${file.name}. Processing started in Documents.`);
    } catch (err) {
      console.error('Failed to process pasted PDF', err);
      setPasteNotice('Pasted PDF upload failed. Please try again.');
    } finally {
      setIsProcessingPastedPdf(false);
    }
  };

  const handleComposerPaste = (e: React.ClipboardEvent<HTMLTextAreaElement>) => {
    const items = Array.from(e.clipboardData?.items ?? []);
    const fileItem = items.find(item => item.kind === 'file');
    if (!fileItem) return;

    const file = fileItem.getAsFile();
    if (!file) return;

    if (file.type.startsWith('image/')) {
      e.preventDefault();
      if (file.size > MAX_PASTED_IMAGE_BYTES) {
        setPasteNotice('Pasted image is too large (max 5MB).');
        return;
      }

      void (async () => {
        try {
          const dataUrl = await readFileAsDataUrl(file);
          setPastedImages(prev => {
            // Cap at 6 — Anthropic/OpenAI vision both happily handle multi-image
            // but our composer strip starts looking cramped past this point.
            const next = [...prev, { dataUrl, name: file.name || 'pasted-image' }];
            return next.slice(-6);
          });
          setPasteNotice(`Image pasted: ${file.name || 'clipboard image'}.`);
        } catch (err) {
          console.error(err);
          setPasteNotice('Could not read pasted image.');
        }
      })();
      return;
    }

    if (file.type === 'application/pdf') {
      e.preventDefault();
      if (file.size > MAX_PASTED_PDF_BYTES) {
        setPasteNotice('Pasted PDF is too large (max 20MB).');
        return;
      }
      void handlePastedPdf(file);
    }
  };

  /**
   * Send a user prompt and stream the assistant reply.
   *
   * `opts.skipUserBubble` is used by Regenerate: the user message is already
   * in the thread (we kept everything before the failed assistant turn), so
   * we only need to append a fresh assistant bubble and re-run the model
   * against the same text.
   */
  const sendPrompt = async (userText: string, opts: { skipUserBubble?: boolean } = {}) => {
    const text = userText.trim();
    const attachedImages = pastedImages;
    const hasImageAttachment = attachedImages.length > 0;

    if ((!text && !hasImageAttachment) || isLoading) return;

    const isFirstUserPrompt = !messages.some(m => m.role === 'user');
    const imageLabels = attachedImages.map(img => `[Image attached: ${img.name || 'clipboard image'}]`);
    const displayUserContent = hasImageAttachment
      ? [text, ...imageLabels].filter(Boolean).join('\n\n')
      : text;

    const userMsg: Message = {
      id: Date.now().toString(),
      role: 'user',
      content: displayUserContent,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
    };

    if (isFirstUserPrompt && !opts.skipUserBubble) {
      const titleSeed = text || 'Image prompt';
      window.dispatchEvent(new CustomEvent('studymind:chat-title', {
        detail: {
          chatId,
          title: deriveChatTitle(titleSeed),
        }
      }));
    }

    const assistantId = (Date.now() + 1).toString();
    const assistantMsg: Message = {
      id: assistantId,
      role: 'assistant',
      content: '',
      model: '...',
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      isStreaming: true,
    };

    shouldAutoScrollRef.current = true;
    setMessages(prev => opts.skipUserBubble
      ? [...prev, assistantMsg]
      : [...prev, userMsg, assistantMsg],
    );
    setIsLoading(true);
    stopRequestedRef.current = false;

    try {
      const documentIds = mode === 'study'
        ? (selectedDocIdsForScope.length > 0
          ? selectedDocIdsForScope
          : (activeDocumentId ? [activeDocumentId] : undefined))
        : undefined;

      const reader = sendMessage({
        chatId,
        userMessage: text,
        mode,
        projectId: activeProjectId ?? contextScopeId,
        documentId: activeDocumentId ?? undefined,
        documentIds,
        activePageIndex: activeDocumentId ? viewerPageIndex : undefined,
        model: selectedModel || undefined,
        // Pass the FIRST image as the legacy `imageDataUrl` for any path
        // still reading it; pass the full list for the new multi-image content
        // array. Backend dedups across both.
        imageDataUrl: attachedImages[0]?.dataUrl,
        imageDataUrls: attachedImages.map(i => i.dataUrl),
        responseProfile: mode === 'study' ? studyResponseProfile : 'auto',
        agent: agentMode,
        autoExtractMemories,
        sourceOnly,
        privacyMode,
        workerMode,
      });
      activeReaderRef.current = reader;

      if (hasImageAttachment) {
        setPastedImages([]);
        setPasteNotice(null);
      }

      // Helper: mutate the in-flight assistant message immutably.
      const patchAssistant = (patch: (m: Message) => Message) => {
        setMessages(prev => prev.map(m => (m.id === assistantId ? patch(m) : m)));
      };

      for await (const event of readStream(reader)) {
        if (event.type === 'status') {
          setAssistantStatus(event.status === 'tool_running' ? 'responding' : event.status);
        } else if (event.type === 'evidence') {
          patchAssistant(m => ({ ...m, citations: event.citations }));
        } else if (event.type === 'chunk') {
          if (stopRequestedRef.current) continue;
          if (assistantStatus !== 'responding') setAssistantStatus('responding');
          patchAssistant(m => ({ ...m, content: m.content + event.content }));
        } else if (event.type === 'skill_activated') {
          patchAssistant(m => ({
            ...m,
            activeSkill: {
              slug: event.slug,
              name: event.name,
              description: event.description,
            },
          }));
          toast.message(`Skill: ${event.name}`, { description: event.description });
        } else if (event.type === 'tool_call') {
          const next: ToolCallState = {
            id: event.id,
            name: event.name,
            args: event.args,
            status: 'running',
          };
          patchAssistant(m => {
            const existing = m.toolCalls ?? [];
            // Replace if same id already exists (defensive), else append.
            const without = existing.filter(c => c.id !== next.id);
            return { ...m, toolCalls: [...without, next] };
          });
        } else if (event.type === 'tool_result') {
          patchAssistant(m => ({
            ...m,
            toolCalls: (m.toolCalls ?? []).map(c =>
              c.id === event.id
                ? {
                    ...c,
                    status: event.ok ? 'ok' : 'error',
                    display: event.display,
                    preview: event.preview,
                    ms: event.ms,
                  }
                : c
            ),
          }));
        } else if (event.type === 'memory_saved') {
          patchAssistant(m => {
            const without = (m.memoriesSaved ?? []).filter(x => x.id !== event.id);
            return {
              ...m,
              memoriesSaved: [...without, {
                id: event.id,
                content: event.content,
                was_update: event.was_update,
              }],
            };
          });
          toast.success(
            event.was_update ? 'Memory updated' : 'Memory saved',
            { description: event.content.slice(0, 120) },
          );
        } else if (event.type === 'chat_title_updated') {
          // Backend (free-model gemma-4-31b) generated a real title for the
          // chat after the first turn. Forward to the existing `studymind:
          // chat-title` window event — Sidebar.tsx already listens for it
          // and updates both Appwrite and its local state. Zero duplication.
          window.dispatchEvent(new CustomEvent('studymind:chat-title', {
            detail: { chatId: event.chat_id, title: event.title },
          }));
        } else if (event.type === 'artifact') {
          patchAssistant(m => {
            const without = (m.artifacts ?? []).filter(a => a.id !== event.id);
            return {
              ...m,
              artifacts: [...without, {
                id: event.id,
                kind: event.kind,
                title: event.title,
                version: event.version,
              }],
            };
          });
          // Pop the side panel open + focus the just-created artifact.
          openArtifactPanel(event.id);
          toast.success(`Created ${event.kind.toUpperCase()}: ${event.title}`, {
            description: 'Open the artifact panel to preview or download.',
          });
        } else if (event.type === 'done') {
          const stopped = stopRequestedRef.current;
          setAssistantStatus('idle');
          if (event.usage) setLastUsage(event.usage);
          patchAssistant(m => ({
            ...m,
            model: stopped ? 'Stopped' : event.model,
            content: stopped ? (m.content || 'Response stopped.') : m.content,
            isStreaming: false,
          }));
        } else if (event.type === 'error') {
          const stopped = stopRequestedRef.current;
          setAssistantStatus('idle');
          patchAssistant(m => ({
            ...m,
            model: stopped ? 'Stopped' : m.model,
            content: stopped ? (m.content || 'Response stopped.') : `⚠️ ${event.message}`,
            isStreaming: false,
          }));
        }
      }

      if (stopRequestedRef.current) {
        setMessages(prev => prev.map(m =>
          m.id === assistantId
            ? { ...m, model: 'Stopped', content: m.content || 'Response stopped.', isStreaming: false }
            : m
        ));
      }
    } catch (err) {
      const stopped = stopRequestedRef.current;
      setAssistantStatus('idle');
      setMessages(prev => prev.map(m =>
        m.id === assistantId
          ? {
            ...m,
            model: stopped ? 'Stopped' : m.model,
            content: stopped ? (m.content || 'Response stopped.') : '⚠️ Connection error. Is the backend running?',
            isStreaming: false,
          }
          : m
      ));
    } finally {
      activeReaderRef.current = null;
      stopRequestedRef.current = false;
      setAssistantStatus('idle');
      setIsLoading(false);
    }
  };

  const handleSend = async () => {
    const userText = inputMessage;
    const hasImageAttachment = pastedImages.length > 0;
    if ((!userText.trim() && !hasImageAttachment) || isLoading) return;

    setInputMessage('');
    await sendPrompt(userText);
  };

  useEffect(() => {
    const initialPrompt = pendingInitialPromptRef.current;
    if (!initialPrompt || isLoading) return;

    pendingInitialPromptRef.current = null;
    void sendPrompt(initialPrompt);
  }, [chatId, isLoading]);

  const handleStopStreaming = () => {
    if (!isLoading || !activeReaderRef.current) return;
    stopRequestedRef.current = true;
    setAssistantStatus('idle');
    void activeReaderRef.current.cancel().catch(() => {});
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  const handleCopyResponse = async (messageId: string, content: string) => {
    try {
      if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(content);
      } else {
        const textarea = document.createElement('textarea');
        textarea.value = content;
        textarea.style.position = 'fixed';
        textarea.style.opacity = '0';
        document.body.appendChild(textarea);
        textarea.focus();
        textarea.select();
        document.execCommand('copy');
        document.body.removeChild(textarea);
      }

      setCopiedMessageId(messageId);
      window.setTimeout(() => {
        setCopiedMessageId(prev => (prev === messageId ? null : prev));
      }, 1500);
    } catch {
      // Ignore clipboard failures silently.
    }
  };

  /**
   * Enter edit mode for a user message. Pre-fills the textarea with the
   * current message content. Locked while another turn is streaming.
   */
  const handleStartEdit = (messageId: string, content: string) => {
    if (isLoading) return;
    setEditingMessageId(messageId);
    setEditingDraft(content);
  };

  const handleCancelEdit = () => {
    setEditingMessageId(null);
    setEditingDraft('');
  };

  /**
   * Submit an edit: drop the original user message and EVERYTHING that came
   * after it (the obsolete assistant reply + any follow-up turns), then
   * sendPrompt with the new text — which re-appends a fresh user bubble +
   * assistant bubble. ChatGPT-style "edit and regenerate from here".
   *
   * Known limitation: the original messages still exist in Appwrite history,
   * so on full chat reload the user sees both the original and the edited
   * versions. Acceptable first pass — tracked in memory for backend cleanup
   * later (would need a DELETE /chat/{id}/messages?since=<ts> endpoint).
   */
  const handleSubmitEdit = (messageId: string) => {
    if (isLoading) return;
    const newText = editingDraft.trim();
    if (!newText) return;
    const idx = messages.findIndex(m => m.id === messageId);
    if (idx < 0) return;
    setEditingMessageId(null);
    setEditingDraft('');
    // Drop the original user message + everything after.
    setMessages(prev => prev.slice(0, idx));
    void sendPrompt(newText);
  };

  /**
   * Regenerate an assistant reply. Find the user message immediately
   * preceding this assistant message, drop both from the in-memory thread,
   * and re-send the same prompt. ChatGPT-style behavior; useful especially
   * after an error so the user doesn't have to re-type.
   */
  const handleRegenerate = (assistantMessageId: string) => {
    if (isLoading) return;
    const idx = messages.findIndex(m => m.id === assistantMessageId);
    if (idx <= 0) return;
    // Walk backwards to find the most recent user message.
    let userIdx = idx - 1;
    while (userIdx >= 0 && messages[userIdx].role !== 'user') userIdx -= 1;
    if (userIdx < 0) return;
    const prevUserText = messages[userIdx].content;
    if (!prevUserText.trim()) return;
    // Drop just the failed/old assistant turn; keep everything before it so
    // the model still has full context. The user bubble stays — sendPrompt
    // appends a fresh assistant message after a new user-equivalent message
    // (we DON'T re-append the user message itself; this matches ChatGPT's
    // regenerate UX where the original user turn stays put).
    setMessages(prev => prev.slice(0, idx));
    void sendPrompt(prevUserText, { skipUserBubble: true });
  };

  // Per-message renderer extracted so Virtuoso can reuse it without re-binding.
  const renderMessage = useCallback((msg: Message) => (
    <div className={cn(
      'flex w-full gap-2 sm:gap-4 px-3 sm:px-6 md:px-12 lg:px-20 xl:px-28 pb-6 sm:pb-8',
      msg.role === 'user' ? 'justify-end' : 'justify-start',
      // Subtle entry animation — slide up from the composer, fade in. Disabled
      // for users who prefer reduced motion (browser respects this).
      'motion-safe:animate-in motion-safe:fade-in motion-safe:slide-in-from-bottom-2 motion-safe:duration-200',
    )}
    >
      {msg.role === 'assistant' && (
        <div className={cn(
          'w-8 h-8 sm:w-9 sm:h-9 rounded-2xl bg-zinc-900 flex items-center justify-center shrink-0 mt-1 shadow-sm transition-all duration-500',
          msg.isStreaming && !msg.content ? 'border border-emerald-500/30 shadow-[0_0_15px_rgba(16,185,129,0.15)]' : 'border border-white/5'
        )}>
          <BrainCircuit className={cn(
            'w-[18px] h-[18px] text-emerald-400 transition-all duration-500',
            msg.isStreaming && !msg.content ? 'animate-pulse drop-shadow-[0_0_5px_rgba(16,185,129,0.8)]' : ''
          )} strokeWidth={1.5} />
        </div>
      )}

      <div className={cn(
        'flex flex-col gap-2 w-full',
        msg.role === 'user'
          ? 'group/user items-end max-w-[92%] sm:max-w-[85%] md:max-w-[75%]'
          : 'items-start max-w-[98%] sm:max-w-[94%] md:max-w-[90%] lg:max-w-[86%]'
      )}>
        {/* Active skill pill */}
        {msg.role === 'assistant' && msg.activeSkill && (
          <div className="inline-flex items-center gap-1.5 px-2 py-1 rounded-md bg-amber-500/10 border border-amber-400/20 text-amber-300 text-[11px]">
            <Sparkles className="w-3 h-3" />
            Skill: {msg.activeSkill.name}
          </div>
        )}

        {/* Memory pill — single chip that expands to show all memories saved
            this turn. Mirrors ChatGPT's "Memory updated" affordance. */}
        {msg.role === 'assistant' && msg.memoriesSaved && msg.memoriesSaved.length > 0 && (
          <MemoryChip memories={msg.memoriesSaved} />
        )}

        {/* Tool-call cards (one per call) */}
        {msg.role === 'assistant' && msg.toolCalls && msg.toolCalls.length > 0 && (
          <div className="w-full">
            {msg.toolCalls.map(call => (
              <ToolCallCard key={call.id} call={call} />
            ))}
          </div>
        )}

        {/* When this user message is being edited, swap the static bubble
            for an inline editor (textarea + Cancel/Send). On submit we drop
            everything from this point forward and replay with the new text. */}
        {msg.role === 'user' && editingMessageId === msg.id ? (
          <div className="w-full bg-zinc-900/80 border border-emerald-500/30 rounded-[18px] sm:rounded-[20px] shadow-sm p-2">
            <textarea
              value={editingDraft}
              onChange={e => setEditingDraft(e.target.value)}
              onKeyDown={e => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  handleSubmitEdit(msg.id);
                } else if (e.key === 'Escape') {
                  e.preventDefault();
                  handleCancelEdit();
                }
              }}
              autoFocus
              rows={Math.min(8, Math.max(2, editingDraft.split('\n').length))}
              className="w-full bg-transparent text-zinc-100 text-[14px] sm:text-[15px] leading-relaxed resize-none focus:outline-none px-3 py-2 placeholder:text-zinc-500"
              placeholder="Edit your message..."
            />
            <div className="flex items-center justify-end gap-2 mt-1 px-1">
              <span className="text-[10px] text-zinc-500 mr-auto pl-2">
                Enter to send · Esc to cancel
              </span>
              <button
                type="button"
                onClick={handleCancelEdit}
                className="px-2.5 py-1 rounded-md text-[11px] text-zinc-400 hover:text-zinc-200 hover:bg-white/5 transition-colors"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={() => handleSubmitEdit(msg.id)}
                disabled={!editingDraft.trim() || isLoading}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-[11px] bg-emerald-600/20 border border-emerald-500/30 text-emerald-200 hover:bg-emerald-600/30 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
              >
                <SendHorizontal className="w-3 h-3" />
                Send
              </button>
            </div>
          </div>
        ) : (
          <div className={cn(
            'px-4 sm:px-5 py-3.5 sm:py-4 rounded-[18px] sm:rounded-[20px] shadow-sm',
            msg.role === 'user'
              ? 'bg-zinc-800 text-zinc-100 rounded-tr-sm border border-white/5 whitespace-pre-wrap text-[14px] sm:text-[15px] leading-relaxed'
              : 'bg-transparent text-zinc-200/95 text-[15px] sm:text-[16px] leading-[1.85] [overflow-wrap:anywhere]'
          )}>
            {msg.content
              ? (msg.role === 'assistant'
                ? (
                  <AssistantMarkdown
                    content={msg.content}
                    isStreaming={msg.isStreaming}
                    onCitationClick={(docId, pageIndex) => {
                      const matched = (msg.citations ?? []).find(
                        c => c.document_id === docId && c.page_index === pageIndex
                      );
                      openDocViewer({
                        docId,
                        pageIndex,
                        pageLabel: matched?.page_label,
                        normBbox: matched?.norm_bbox,
                        label: matched?.caption || matched?.filename,
                      });
                    }}
                  />
                )
                : msg.content)
              : (msg.isStreaming
                  ? <span className="inline-block w-1.5 h-4 bg-emerald-400/80 align-middle rounded-[1px] animate-[pulse_1s_ease-in-out_infinite] shadow-[0_0_8px_rgba(16,185,129,0.5)]"></span>
                  : '')}
          </div>
        )}

        {/* Source Evidence & Citations strip */}
        {msg.role === 'assistant' && msg.citations && msg.citations.length > 0 && (
          <div className="w-full space-y-1.5 mt-1" data-testid="citation-evidence-strip">
            <div className="text-[10px] uppercase tracking-wider font-medium text-zinc-500">
              Source Evidence &amp; Citations
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              {msg.citations.map((c, idx) => {
                const isFigure = c.kind === 'figure_caption' || !!c.crop_url;
                const printedDiffers = !!c.page_label && c.page_label !== String(c.page_index);
                return (
                  <button
                    key={`${c.document_id}-${c.page_index}-${idx}`}
                    type="button"
                    data-testid={`citation-card-${c.page_index}`}
                    onClick={() => openDocViewer({
                      docId: c.document_id,
                      pageIndex: c.page_index,
                      pageLabel: c.page_label,
                      normBbox: c.norm_bbox,
                      label: c.caption || c.filename,
                    })}
                    className={cn(
                      'text-left rounded-xl border p-2.5 transition-all flex gap-2.5 items-start hover:bg-white/[0.06]',
                      isFigure
                        ? 'bg-emerald-500/[0.06] border-emerald-500/25'
                        : 'bg-white/[0.025] border-white/10',
                    )}
                  >
                    {c.crop_url && (
                      <img
                        src={`${API_BASE}${c.crop_url}`}
                        alt={c.caption || 'Original source figure'}
                        className="w-16 h-16 object-contain rounded-lg border border-white/10 bg-white shrink-0"
                      />
                    )}
                    <div className="min-w-0 flex-1 space-y-1">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span
                          className={cn(
                            'text-[9px] font-semibold uppercase tracking-wide px-1.5 py-0.5 rounded',
                            isFigure
                              ? 'bg-emerald-500/20 text-emerald-300'
                              : 'bg-zinc-700/70 text-zinc-300',
                          )}
                        >
                          {isFigure ? '📄 Original Lecture Figure' : '📖 Source Passage'}
                        </span>
                        <span className="text-[10px] font-mono text-zinc-300">
                          PDF p.{c.page_index}
                          {printedDiffers ? ` · Printed p.${c.page_label}` : ''}
                        </span>
                        {c.is_uncertain && (
                          <span className="text-[9px] px-1 py-0.5 rounded bg-amber-500/20 text-amber-300">
                            Uncertain OCR
                          </span>
                        )}
                      </div>
                      <div className="text-[11px] font-medium text-zinc-200 truncate">
                        {c.filename}{c.version_num && c.version_num > 1 ? ` (v${c.version_num})` : ''}
                      </div>
                      {(c.caption || c.excerpt) && (
                        <div className="text-[11px] text-zinc-400 line-clamp-2 leading-snug">
                          {c.caption || c.excerpt}
                        </div>
                      )}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {/* Artifact pills */}
        {msg.role === 'assistant' && msg.artifacts && msg.artifacts.length > 0 && (
          <div className="flex flex-wrap gap-2 mt-1">
            {msg.artifacts.map(a => {
              const isStudySketch = a.kind === 'html' || /^study\s*sketch/i.test(a.title);
              return (
                <button
                  key={a.id}
                  onClick={() => openArtifactPanel(a.id)}
                  data-testid="artifact-pill-btn"
                  className={cn(
                    'inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-[12px] transition-colors',
                    isStudySketch
                      ? 'bg-amber-500/10 border-amber-500/25 text-amber-200 hover:bg-amber-500/20'
                      : 'bg-emerald-500/10 border-emerald-500/20 text-emerald-300 hover:bg-emerald-500/20',
                  )}
                  title={`Open ${a.title}`}
                >
                  <FileText className="w-3.5 h-3.5" />
                  {isStudySketch && (
                    <span className="text-[9px] px-1.5 py-0.5 rounded bg-amber-500/25 text-amber-200 uppercase font-semibold tracking-wide">
                      ✏️ Assistant Study Sketch
                    </span>
                  )}
                  {a.title}
                  <span className="text-[10px] text-zinc-400 uppercase font-mono ml-1">{a.kind}</span>
                </button>
              );
            })}
          </div>
        )}

        {msg.role === 'user' && editingMessageId !== msg.id && (
          <div className="w-full flex items-center justify-end gap-1.5 mt-0.5">
            <button
              onClick={() => handleStartEdit(msg.id, msg.content)}
              disabled={isLoading}
              className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] text-zinc-500 hover:text-zinc-200 hover:bg-white/5 disabled:opacity-30 disabled:cursor-not-allowed transition-all opacity-0 group-hover/user:opacity-100 focus-visible:opacity-100 focus-visible:ring-1 focus-visible:ring-emerald-500/60"
              title="Edit and re-send"
              aria-label="Edit message"
            >
              <Pencil className="w-3 h-3" />
            </button>
            <button
              onClick={() => handleCopyResponse(msg.id, msg.content)}
              className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] text-zinc-500 hover:text-zinc-200 hover:bg-white/5 transition-all opacity-0 group-hover/user:opacity-100"
              title={copiedMessageId === msg.id ? 'Copied' : 'Copy your message'}
              aria-label="Copy your message"
            >
              {copiedMessageId === msg.id
                ? <Check className="w-3 h-3 text-emerald-400" />
                : <Copy className="w-3 h-3" />
              }
            </button>
            <span className="text-[10px] text-zinc-600 font-mono">{msg.timestamp}</span>
          </div>
        )}

        {/* Prominent retry CTA when an assistant turn ended in error — the
            inline ⚠️ text is hard to act on. Big circular button reads as
            "click me to recover". Mirrors ChatGPT's red retry pill. */}
        {msg.role === 'assistant' && !msg.isStreaming && msg.content.startsWith('⚠️') && (
          <div className="w-full flex justify-start mt-2">
            <button
              onClick={() => handleRegenerate(msg.id)}
              disabled={isLoading}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-red-500/15 border border-red-500/30 text-red-200 text-[12px] font-medium hover:bg-red-500/25 disabled:opacity-50 disabled:cursor-not-allowed transition-colors focus-visible:ring-2 focus-visible:ring-red-400/60"
            >
              <RotateCw className="w-3.5 h-3.5" />
              Retry
            </button>
          </div>
        )}

        {msg.role === 'assistant' && !msg.isStreaming && !!msg.content && (
          <div className="w-full flex justify-end items-center gap-1 mt-1">
            <button
              onClick={() => handleRegenerate(msg.id)}
              disabled={isLoading}
              className="p-1.5 rounded-full text-zinc-500 hover:text-emerald-300 hover:bg-white/5 disabled:opacity-30 disabled:cursor-not-allowed transition-all focus-visible:ring-2 focus-visible:ring-emerald-500/60"
              title="Regenerate this response"
              aria-label="Regenerate"
            >
              <RotateCw className="w-3.5 h-3.5" />
            </button>
            <button
              onClick={() => handleCopyResponse(msg.id, msg.content)}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-[11px] text-zinc-500 hover:text-zinc-200 hover:bg-white/5 transition-all"
              title={copiedMessageId === msg.id ? 'Copied' : 'Copy response'}
              aria-label="Copy response"
            >
              {copiedMessageId === msg.id
                ? <Check className="w-3.5 h-3.5 text-emerald-400" />
                : <Copy className="w-3.5 h-3.5" />
              }
              <span>{copiedMessageId === msg.id ? 'Copied' : 'Copy'}</span>
            </button>
          </div>
        )}
      </div>

      {msg.role === 'user' && (
        <div className="w-8 h-8 sm:w-9 sm:h-9 rounded-2xl bg-indigo-500/20 border border-indigo-500/10 flex items-center justify-center shrink-0 mt-1 shadow-sm">
          <span className="text-xs font-medium text-indigo-400">{userInitial}</span>
        </div>
      )}
    </div>
  // eslint-disable-next-line react-hooks/exhaustive-deps
  ), [copiedMessageId, openArtifactPanel, openDocViewer, isLoading, editingMessageId, editingDraft]);

  const isClaudeStyleEmpty = !isLoading && messages.length === 0;

  const renderComposer = (isCentered: boolean) => (
    <div className={cn(
      isCentered
        ? 'w-full'
        : 'shrink-0 px-3 sm:px-6 pb-3 sm:pb-6 bg-gradient-to-t from-[#1b1b1a] via-[#1b1b1a] to-transparent z-10 pt-3 sm:pt-7'
    )}>
      <div className={cn('max-w-4xl mx-auto relative group', isCentered && 'px-0')}>
        <div className="absolute -inset-1 bg-gradient-to-r from-amber-500/8 to-zinc-100/5 rounded-[24px] sm:rounded-[32px] blur-md sm:blur-lg opacity-30 group-hover:opacity-55 transition-opacity duration-500 pointer-events-none" />

        <div className="relative bg-[#2a2a27]/75 border border-white/15 focus-within:border-white/25 focus-within:ring-1 focus-within:ring-white/20 rounded-[20px] sm:rounded-[28px] p-2 sm:p-2.5 transition-all shadow-2xl flex flex-col gap-2 backdrop-blur-md">
          <div className="flex items-center justify-between gap-2 px-2 sm:px-3 pt-1">
            {/* LEFT zone: primary mode selector (segmented). Agent + Response
                profile move into the Tune popover. Doc-count is shown by the
                top context strip; not duplicated here. */}
            <div className="flex items-center gap-2 min-w-0">
              <ModeToggle
                modes={modes}
                activeMode={mode}
                onChange={(id) => setMode(id as Mode)}
              />
              <ComposerTuneButton
                agentMode={agentMode}
                setAgentMode={setAgentMode}
                showResponseProfile={mode === 'study'}
                studyResponseProfile={studyResponseProfile}
                setStudyResponseProfile={setStudyResponseProfile}
                selectedModelId={selectedModel}
                setSelectedModelId={setSelectedModel}
                sourceOnly={sourceOnly}
                setSourceOnly={setSourceOnly}
                privacyMode={privacyMode}
                setPrivacyMode={setPrivacyMode}
                workerMode={workerMode}
                setWorkerMode={setWorkerMode}
              />
            </div>
            <div className="relative" ref={modelMenuRef}>
              <button
                id="model-picker-btn"
                onClick={() => setModelMenuOpen(v => !v)}
                className="inline-flex items-center justify-between min-w-[128px] sm:min-w-[150px] gap-2 px-3 py-1.5 rounded-xl bg-white/8 hover:bg-white/12 border border-white/10 text-xs font-medium text-zinc-300 transition-all focus:outline-none focus:ring-2 focus:ring-white/25"
              >
                <span className="truncate max-w-[110px] sm:max-w-[140px]">
                  {models.find(m => m.id === selectedModel)?.label ?? groupedModelData?.groups.flatMap(g => g.models).find(m => m.id === selectedModel)?.label ?? 'Select model'}
                </span>
                <ChevronDown className={cn('w-3.5 h-3.5 transition-transform', modelMenuOpen && 'rotate-180')} strokeWidth={2} />
              </button>

              {modelMenuOpen && (
                <div className="absolute bottom-full mb-3 right-0 w-[min(92vw,340px)] rounded-2xl border border-white/10 bg-[#121211] shadow-2xl z-30 overflow-hidden transform origin-bottom animate-in zoom-in-95 duration-200">
                  {/* Tab bar */}
                  {groupedModelData ? (
                    <>
                      <div className="flex border-b border-white/8">
                        {groupedModelData.groups.map(g => (
                          <button
                            key={g.group}
                            type="button"
                            onClick={() => { setActiveGroupTab(g.group as 'free' | 'cheap_paid' | 'premium'); setModelSearch(''); }}
                            className={cn(
                              'flex-1 py-2 text-[11px] font-medium transition-colors',
                              activeGroupTab === g.group
                                ? 'text-white border-b-2 border-emerald-400 bg-white/5'
                                : 'text-zinc-500 hover:text-zinc-300'
                            )}
                          >
                            {g.label}
                          </button>
                        ))}
                      </div>
                      <div className="max-h-[260px] overflow-y-auto custom-scrollbar p-2 space-y-1">
                        {(groupedModelData.groups.find(g => g.group === activeGroupTab)?.models ?? []).map((model: GroupedModel) => (
                          <button
                            key={model.id}
                            onClick={() => { setSelectedModel(model.id); setModelMenuOpen(false); }}
                            className={cn(
                              'w-full flex items-center justify-between px-3 py-2.5 rounded-xl text-sm text-left transition-all',
                              selectedModel === model.id ? 'bg-white/10 text-white font-medium' : 'text-zinc-300 hover:bg-white/5 hover:text-white'
                            )}
                          >
                            <div className="flex flex-col min-w-0">
                              <span className="truncate">{model.label}</span>
                              <span className={cn('text-[10px] mt-0.5 font-mono', model.cost_hint ? 'text-sky-400/80' : 'text-emerald-500/80')}>
                                {model.cost_per_turn_est}
                                {model.is_default && <span className="ml-1 text-zinc-500">(default)</span>}
                              </span>
                            </div>
                            {selectedModel === model.id && <Check className="w-4 h-4 text-emerald-400 shrink-0" strokeWidth={2} />}
                          </button>
                        ))}
                      </div>
                    </>
                  ) : (
                    /* Fallback flat list when grouped endpoint not yet loaded */
                    <>
                      <div className="p-3 border-b border-white/5 bg-white/5">
                        <div className="relative">
                          <Search className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-zinc-500" strokeWidth={2} />
                          <input
                            value={modelSearch}
                            onChange={(e) => setModelSearch(e.target.value)}
                            placeholder="Search models"
                            className="w-full bg-black/35 border border-white/10 rounded-xl pl-9 pr-3 py-2 text-sm text-white placeholder-zinc-500 focus:outline-none focus:ring-1 focus:ring-white/25 transition-all"
                          />
                        </div>
                      </div>
                      <div className="max-h-[280px] overflow-y-auto custom-scrollbar p-2 space-y-2">
                        {models.filter(m => !modelSearch || m.label.toLowerCase().includes(modelSearch.toLowerCase())).map(model => (
                          <button
                            key={model.id}
                            onClick={() => { setSelectedModel(model.id); setModelMenuOpen(false); }}
                            className={cn(
                              'w-full flex items-center justify-between px-3 py-2.5 rounded-xl text-sm text-left transition-all',
                              selectedModel === model.id ? 'bg-white/10 text-white font-medium' : 'text-zinc-300 hover:bg-white/5 hover:text-white'
                            )}
                          >
                            <span className="truncate">{model.label}</span>
                            {selectedModel === model.id && <Check className="w-4 h-4 text-emerald-400 shrink-0" strokeWidth={2} />}
                          </button>
                        ))}
                      </div>
                    </>
                  )}
                </div>
              )}
            </div>
          </div>

          {/* Soft-block banner — surfaces when the user crosses an OpenRouter
              or hard-ceiling budget. We've already auto-switched to a free
              model (see the effect above), this banner explains why and lets
              the user pick a paid model for ONE turn if they need to. */}
          {isOverBudget && !softBlockBannerDismissed && (
            <div className={cn(
              'mx-2 sm:mx-3 mb-1 px-3 py-2 rounded-lg border text-[12px] flex items-start gap-2',
              billing?.over_hard_ceiling
                ? 'bg-red-500/10 border-red-500/30 text-red-200'
                : 'bg-amber-500/10 border-amber-500/30 text-amber-200',
            )}>
              <span className="text-base shrink-0">{billing?.over_hard_ceiling ? '🛑' : '⚠'}</span>
              <div className="flex-1 min-w-0 leading-snug">
                {billing?.over_hard_ceiling
                  ? `Hard ceiling reached (${billing?.grand_total_bdt} BDT). Paid models blocked until next month or budget increase.`
                  : `Monthly budget hit (${billing?.grand_total_bdt} / ${billing?.grand_budget_bdt} BDT). Default switched to free models. Pick a paid model from the picker to spend on a single turn.`}
              </div>
              <button
                onClick={() => setSoftBlockBannerDismissed(true)}
                className="p-0.5 rounded hover:bg-white/10 text-current opacity-70 hover:opacity-100 shrink-0"
                title="Dismiss"
              >
                <X className="w-3.5 h-3.5" strokeWidth={2} />
              </button>
            </div>
          )}

          <AttachmentsBar
            selectedDocs={selectedDocsMeta}
            onRemoveDoc={(id) => toggleStudyDocumentForScope(contextScopeId, id)}
            pastedImages={pastedImages}
            onRemoveImage={(idx) => setPastedImages(prev => prev.filter((_, i) => i !== idx))}
            onClearAllImages={() => setPastedImages([])}
            isProcessingPastedPdf={isProcessingPastedPdf}
            pasteNotice={pasteNotice}
            onDismissNotice={() => { setPasteNotice(null); setIsProcessingPastedPdf(false); }}
          />

          <div className="flex items-end gap-2 sm:gap-3 px-2 sm:px-3 pb-1">
            <div className="flex flex-row gap-1 pb-1">
              <AttachComposerButton
                scopeId={contextScopeId}
                selectedDocIds={selectedDocIdsForScope}
                onToggleDoc={(id) => toggleStudyDocumentForScope(contextScopeId, id)}
                onOpenLibrary={() => onOpenPanel('pdf')}
                onPickFile={() => composerFileInputRef.current?.click()}
                isUploading={isComposerUploading}
                uploadProgress={composerUploadProgress ? {
                  completed: composerUploadProgress.completed,
                  total: composerUploadProgress.total,
                } : null}
              />
              <input
                ref={composerFileInputRef}
                type="file"
                accept=".pdf,.png,.jpg,.jpeg,.webp"
                multiple
                className="hidden"
                onChange={(e) => {
                  const files = e.target.files;
                  if (files && files.length > 0) void handleComposerFilesPicked(files);
                  e.target.value = '';
                }}
              />
              <button
                onClick={() => setMode('research')}
                className={cn(
                  'p-2 hover:bg-white/10 rounded-xl transition-colors',
                  mode === 'research'
                    ? 'text-emerald-400 bg-emerald-500/10'
                    : 'text-zinc-400 hover:text-emerald-400'
                )}
                title="Switch to Research mode"
              >
                <Search className="w-5 h-5" strokeWidth={1.5} />
              </button>
            </div>

            <textarea
              value={inputMessage}
              onChange={(e) => setInputMessage(e.target.value)}
              onKeyDown={handleKeyDown}
              onPaste={handleComposerPaste}
              placeholder={isLoading ? 'AI is responding...' : 'Message Second Brain... (Ctrl+V image/PDF)'}
              disabled={isLoading}
              className="flex-1 max-h-44 sm:max-h-48 min-h-[44px] bg-transparent text-zinc-200 placeholder:text-zinc-500 resize-none py-2.5 sm:py-3 px-2 focus:outline-none disabled:opacity-50 text-[14px] sm:text-[15px] leading-relaxed custom-scrollbar"
              rows={1}
            />

            <div className="flex items-center gap-2 pb-1 pr-1 shrink-0">
              {isLoading ? (
                <button
                  onClick={handleStopStreaming}
                  className="p-3 bg-zinc-800 hover:bg-zinc-700 text-zinc-300 rounded-xl transition-all shadow-sm border border-white/5"
                  title="Stop response"
                >
                  <Square className="w-5 h-5 fill-current" />
                </button>
              ) : (
                <button
                  onClick={handleSend}
                  disabled={(!inputMessage.trim() && pastedImages.length === 0) || isLoading}
                  className={cn(
                    'p-3 rounded-xl flex items-center justify-center transition-all shadow-[0_2px_10px_rgba(16,185,129,0.2)] border border-emerald-500/20 active:scale-95',
                    (inputMessage.trim() || pastedImages.length > 0) && !isLoading
                      ? 'bg-emerald-600 text-white hover:bg-emerald-500'
                      : 'bg-white/5 text-zinc-600 border-transparent shadow-none'
                  )}
                >
                  <SendHorizontal className={cn('w-5 h-5 transition-transform', (inputMessage.trim() || pastedImages.length > 0) && !isLoading ? 'translate-x-0.5' : '')} strokeWidth={2} />
                </button>
              )}
            </div>
          </div>
        </div>
        {!isCentered && (
          <div className="text-center mt-3">
            <span className="text-[10px] text-zinc-600 font-medium tracking-wide uppercase">Second Brain can make mistakes. Verify important information.</span>
          </div>
        )}
      </div>
    </div>
  );

  return (
    <div className="flex flex-col h-full min-h-0 bg-[#1b1b1a] text-zinc-100 flex-1 min-w-0 relative overflow-hidden">
      <div className="absolute inset-0 pointer-events-none">
        <div className="absolute top-[18%] left-[18%] w-[340px] h-[340px] rounded-full bg-amber-500/5 blur-[130px]" />
        <div className="absolute bottom-[16%] right-[16%] w-[320px] h-[320px] rounded-full bg-zinc-100/5 blur-[140px]" />
      </div>

      {/* Top Header — context strip pattern: mode/agent/model/docs/memory/status
          all readable in one row. Mode INPUT lives in the composer now, this is
          just the at-a-glance read of "what's running". */}
      <header className="h-12 sm:h-[52px] border-b border-white/10 flex items-center gap-2 px-3 sm:px-5 shrink-0 bg-[#1b1b1a]/85 backdrop-blur-xl z-20 shadow-sm sticky top-0">
        {!isSidebarOpen && (
          <button
            onClick={toggleSidebar}
            className="p-1.5 -ml-1 text-zinc-400 hover:text-white hover:bg-white/10 rounded-lg transition-colors shrink-0 focus-visible:ring-2 focus-visible:ring-emerald-500/60"
            title="Open Sidebar"
            aria-label="Open sidebar"
          >
            <PanelLeft className="w-4 h-4" strokeWidth={1.75} />
          </button>
        )}
        <TopContextStrip
          activeDocumentIds={selectedDocIdsForScope}
          selectedModel={selectedModel}
          selectedModelLabel={selectedModelMeta?.label}
          onOpenModelPicker={() => setModelMenuOpen(true)}
          onOpenDocs={() => onOpenPanel('pdf')}
          onOpenSettings={() => window.dispatchEvent(new CustomEvent('studymind:open-settings'))}
          assistantStatus={assistantStatus}
          isLoading={isLoading}
          lastUsage={lastUsage}
        />
      </header>

      {isClaudeStyleEmpty ? (
        <div className="flex-1 min-h-0 overflow-y-auto custom-scrollbar px-4 sm:px-8">
          <div className="min-h-full flex items-center justify-center py-10">
            <div className="w-full max-w-4xl">
              <div className="text-center mb-8">
                <h2 className="text-4xl sm:text-5xl font-medium tracking-tight text-zinc-200">What can I help with?</h2>
              </div>
              {renderComposer(true)}
            </div>
          </div>
        </div>
      ) : (
        <>
          {/* Messages Area — virtualized via react-virtuoso. Keeps DOM small even on
              500-message conversations and gives us smooth follow-output during streaming. */}
          <div className="flex-1 min-h-0">
            <Virtuoso
              ref={virtuosoRef}
              data={messages}
              computeItemKey={(_, msg) => msg.id}
              itemContent={(_, msg) => renderMessage(msg)}
              followOutput={(isAtBottom) =>
                shouldAutoScrollRef.current && isAtBottom ? 'smooth' : false
              }
              atBottomStateChange={(atBottom) => {
                shouldAutoScrollRef.current = atBottom;
              }}
              atBottomThreshold={120}
              increaseViewportBy={{ top: 200, bottom: 600 }}
              className="custom-scrollbar"
              style={{ height: '100%' }}
            />
          </div>

          {renderComposer(false)}
        </>
      )}
    </div>
  );
}
