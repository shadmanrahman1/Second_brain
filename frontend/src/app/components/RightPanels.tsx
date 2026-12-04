import React, { useState, useRef, useEffect } from 'react';
import {
  X, Search, UploadCloud, FileText, CheckCircle2, AlertCircle,
  ExternalLink, Loader2, KeyRound, Palette, Settings, RefreshCw, Trash2,
  CheckSquare, Square, Brain, Plus, Database, Sparkles, DollarSign,
  AlertTriangle, TrendingUp,
} from 'lucide-react';
import { useLocation } from 'react-router-dom';
import { cn, Card, SectionTitle, Badge } from './UI';
import { appwriteConfigured, databases, storage, ID, Query, DB_ID, COLLECTIONS, BUCKETS } from '../../imports/appwrite';
import { useChatStore, PDFProcessingProfile } from '../store';
import { OcrQualityPicker } from './OcrQualityPicker';
import {
  triggerPdfProcessing, runResearch, pingBackend, deletePdfDocument,
  reprocessPdfDocument,
  listMemories, createMemory, deleteMemory, MemoryRecord,
  uploadLocalDocument, listLocalDocuments, getLocalDocumentDetail, LocalDocumentRecord,
  listProjectMemories, createProjectMemory, supersedeProjectMemory, deleteProjectMemory,
  ProjectMemoryRecord, ProjectMemoryKind, ProjectMemoryStatus, exportProjectUrl,
  getBillingSummary, getBillingBudget, updateBillingBudget,
  getBillingByModel, getBillingByConversation,
  BillingSummary, BillingByModelEntry, BillingByConversationEntry,
} from '../../imports/api';

// ── Types ─────────────────────────────────────────────────────────────────────

interface DocRecord {
  $id: string;
  filename: string;
  status: 'pending' | 'processing' | 'ready' | 'error';
  chunk_count?: number;
  storage_file_id: string;
  error_message?: string;
  processing_profile?: PDFProcessingProfile;
  page_count?: number;
  version_num?: number;
  figure_count?: number;
  $updatedAt?: string;
}

function mapLocalDoc(d: LocalDocumentRecord): DocRecord {
  return {
    $id: d.id,
    filename: d.filename,
    status: d.status,
    chunk_count: d.chunk_count,
    storage_file_id: 'local',
    error_message: d.error_message,
    processing_profile: d.processing_profile,
    page_count: d.page_count,
    version_num: d.version_num,
    figure_count: d.figure_count,
  };
}

interface SourceItem {
  title: string;
  url: string;
  excerpt: string;
  citation_index: number;
}

const PDF_PROFILE_OPTIONS: { value: 'auto' | 'text' | 'scanned' | 'handwritten' | 'visual'; label: string; hint: string }[] = [
  {
    value: 'auto',
    label: 'Auto (Balanced)',
    hint: 'Uses backend defaults and only applies expensive processing when configured.',
  },
  {
    value: 'text',
    label: 'Normal Text PDF (Lowest Cost)',
    hint: 'Disables OCR and figure indexing for digital text-heavy PDFs.',
  },
  {
    value: 'scanned',
    label: 'Scanned PDF',
    hint: 'Prioritizes OCR with a capped page budget for scanned pages.',
  },
  {
    value: 'handwritten',
    label: 'Handwritten Notes',
    hint: 'Uses a stronger OCR path for handwriting-like documents.',
  },
  {
    value: 'visual',
    label: 'Visual / Diagram Heavy',
    hint: 'Enables OCR plus figure indexing with strict caps.',
  },
];

// ── PDF Panel ─────────────────────────────────────────────────────────────────

// Lifted from 20 MB to 100 MB in lockstep with the composer. Backend has no
// hard cap besides Appwrite Storage (5 GB/file). Large handwritten/scanned
// PDFs are sliced into per-page Azure DI submissions inside azure_ocr.py.
const MAX_LIBRARY_PDF_BYTES = 100 * 1024 * 1024;
const LIBRARY_UPLOAD_CONCURRENCY = 3;

export function PDFPanel({ onClose }: { onClose: () => void }) {
  const [docs, setDocs] = useState<DocRecord[]>([]);
  const [docsLoaded, setDocsLoaded] = useState(false);
  // Upload queue progress: { completed, total }. Null when idle. Mirrors the
  // composer's bounded-concurrency uploader so library batches behave the same.
  const [uploadProgress, setUploadProgress] = useState<{ completed: number; total: number } | null>(null);
  const uploading = !!uploadProgress && uploadProgress.completed < uploadProgress.total;
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [error, setError] = useState('');
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const location = useLocation();
  const [dedupNotice, setDedupNotice] = useState<string | null>(null);
  const {
    isLocalMode,
    privacyMode,
    openDocViewer,
    activeProjectId,
    activeDocumentId,
    pdfProcessingProfile,
    setPdfProcessingProfile,
    pdfOcrQualityMode,
    setPdfOcrQualityMode,
    setActiveDocument,
    studyDocumentIdsByScope,
    setStudyDocumentIdsForScope,
    toggleStudyDocumentForScope,
  } = useChatStore();
  const currentChatId = location.pathname.split('/').pop() || 'local';
  const scopeId = activeProjectId || `chat:${currentChatId}`;
  const selectedDocIds = studyDocumentIdsByScope[scopeId] ?? [];
  const readyDocIds = docs.filter((d) => d.status === 'ready').map((d) => d.$id);

  // Load existing docs for the current scope (project if selected, otherwise current chat)
  useEffect(() => {
    setDocsLoaded(false);
    if (isLocalMode) {
      listLocalDocuments(scopeId)
        .then(rows => {
          setDocs(rows.map(mapLocalDoc));
          setDocsLoaded(true);
        })
        .catch(() => {
          setDocs([]);
          setDocsLoaded(true);
        });
      return;
    }
    databases.listDocuments(DB_ID, COLLECTIONS.documents, [
      Query.equal('project_id', scopeId),
      Query.orderDesc('$createdAt'),
      Query.limit(20),
    ]).then(res => {
      setDocs(res.documents as unknown as DocRecord[]);
      setDocsLoaded(true);
    }).catch(() => {
      setDocs([]);
      setDocsLoaded(true);
    });
  }, [scopeId, isLocalMode]);

  // Poll processing docs every 3 seconds
  useEffect(() => {
    const processing = docs.filter(d => d.status === 'processing' || d.status === 'pending');
    if (processing.length === 0) return;

    const interval = setInterval(async () => {
      const updates = await Promise.all(
        processing.map(d =>
          isLocalMode
            ? getLocalDocumentDetail(d.$id).then(mapLocalDoc).catch(() => d)
            : databases.getDocument(DB_ID, COLLECTIONS.documents, d.$id)
                .then(r => r as unknown as DocRecord)
                .catch(() => d)
        )
      );
      setDocs(prev => prev.map(d => updates.find(u => u.$id === d.$id) ?? d));
    }, 3000);

    return () => clearInterval(interval);
  }, [docs, isLocalMode]);

  // Keep an active document selected automatically for the current scope.
  useEffect(() => {
    if (!docsLoaded) return;

    if (docs.length === 0) {
      if (activeDocumentId) setActiveDocument(null);
      return;
    }

    const activeInScope = docs.find(d => d.$id === activeDocumentId);
    if (activeInScope && activeInScope.status !== 'error') return;

    const preferred = docs.find(d => d.status === 'ready') ?? docs.find(d => d.status !== 'error');
    if (preferred && preferred.$id !== activeDocumentId) {
      setActiveDocument(preferred.$id);
    }
  }, [docsLoaded, docs, activeDocumentId, setActiveDocument]);

  // Initialize/prune study context selection for this scope.
  useEffect(() => {
    if (!docsLoaded) return;

    const readySet = new Set(readyDocIds);
    const hasSelectionForScope = Object.prototype.hasOwnProperty.call(
      studyDocumentIdsByScope,
      scopeId
    );

    if (!hasSelectionForScope) {
      if (readyDocIds.length > 0) {
        setStudyDocumentIdsForScope(scopeId, readyDocIds);
      }
      return;
    }

    const pruned = selectedDocIds.filter((id) => readySet.has(id));
    if (pruned.length !== selectedDocIds.length) {
      setStudyDocumentIdsForScope(scopeId, pruned);
    }
  }, [
    docsLoaded,
    readyDocIds,
    selectedDocIds,
    scopeId,
    studyDocumentIdsByScope,
    setStudyDocumentIdsForScope,
  ]);

  const uploadOne = async (file: File): Promise<string | null> => {
    const lower = file.name.toLowerCase();
    const isPdf = lower.endsWith('.pdf');
    const isImage = /\.(png|jpe?g|webp)$/.test(lower);
    if (!isPdf && !(isLocalMode && isImage)) {
      return `${file.name}: ${isLocalMode ? 'not a PDF or image' : 'not a PDF'}`;
    }
    if (file.size > MAX_LIBRARY_PDF_BYTES) {
      return `${file.name}: over 100 MB`;
    }
    try {
      if (isLocalMode) {
        const res = await uploadLocalDocument({
          file,
          projectId: scopeId,
          processingProfile: pdfProcessingProfile,
          qualityMode: pdfOcrQualityMode,
          privacyMode,
        });
        const mapped = mapLocalDoc(res.document);
        setDocs(prev => [mapped, ...prev.filter(d => d.$id !== mapped.$id)]);
        setActiveDocument(mapped.$id);
        if (mapped.status === 'ready' && !selectedDocIds.includes(mapped.$id)) {
          toggleStudyDocumentForScope(scopeId, mapped.$id);
        }
        if (res.deduplicated) {
          setDedupNotice(`${file.name} already indexed (reused v${res.document.version_num}).`);
        } else {
          setDedupNotice(null);
        }
        return null;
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
      setDocs(prev => [{ ...docRecord, status: 'processing' } as unknown as DocRecord, ...prev]);
      setActiveDocument(docRecord.$id);
      return null;
    } catch (e) {
      if (isLocalMode) {
        return `${file.name}: ${e instanceof Error ? e.message : 'upload failed'}`;
      }
      // If backend trigger fails, clean up the orphan row + file so it doesn't
      // sit in the list permanently as an error.
      try {
        const latest = await databases.listDocuments(DB_ID, COLLECTIONS.documents, [
          Query.equal('project_id', scopeId),
          Query.equal('filename', file.name),
          Query.orderDesc('$createdAt'),
          Query.limit(1),
        ]);
        const created = latest.documents?.[0] as unknown as DocRecord | undefined;
        if (created) {
          await databases.deleteDocument(DB_ID, COLLECTIONS.documents, created.$id);
        }
      } catch {
        // best-effort cleanup only
      }
      return `${file.name}: ${e instanceof Error ? e.message : 'upload failed'}`;
    }
  };

  const handleFiles = async (files: FileList | File[]) => {
    const list = Array.from(files);
    if (list.length === 0) return;
    setError('');
    setUploadProgress({ completed: 0, total: list.length });

    const queue = [...list];
    const errors: string[] = [];
    const worker = async () => {
      while (true) {
        const file = queue.shift();
        if (!file) return;
        const err = await uploadOne(file);
        if (err) errors.push(err);
        setUploadProgress(p => p && { ...p, completed: p.completed + 1 });
      }
    };
    await Promise.all(
      Array.from({ length: Math.min(LIBRARY_UPLOAD_CONCURRENCY, list.length) }, worker)
    );

    if (errors.length > 0) {
      setError(errors.slice(0, 2).join(' · ') + (errors.length > 2 ? ` (+${errors.length - 2} more)` : ''));
    }
    window.setTimeout(() => setUploadProgress(null), 800);
  };

  // Back-compat single-file wrapper (drag-drop, single click).
  const handleFile = async (file: File) => handleFiles([file]);

  const handleReprocessDoc = async (doc: DocRecord, profile: PDFProcessingProfile) => {
    // Optimistically flip status so the spinner appears immediately. Polling
    // (the effect above) will reconcile from Appwrite as the background job
    // moves through processing → ready / error.
    setDocs(prev => prev.map(d => d.$id === doc.$id
      ? { ...d, status: 'processing', processing_profile: profile, error_message: undefined }
      : d));
    try {
      await reprocessPdfDocument(doc.$id, profile);
    } catch (e) {
      const msg = e instanceof Error ? e.message : 'Re-process failed';
      setError(msg);
      // Revert status — the Appwrite row stays as it was if the backend never
      // got the request.
      setDocs(prev => prev.map(d => d.$id === doc.$id
        ? { ...d, status: doc.status, processing_profile: doc.processing_profile }
        : d));
    }
  };

  const handleDeleteDoc = async (doc: DocRecord) => {
    if (deletingId) return;
    setDeletingId(doc.$id);
    try {
      await deletePdfDocument(doc.$id, doc.storage_file_id);
      setDocs(prev => prev.filter(d => d.$id !== doc.$id));
      if (activeDocumentId === doc.$id) setActiveDocument(null);
      setStudyDocumentIdsForScope(
        scopeId,
        selectedDocIds.filter((id) => id !== doc.$id)
      );
    } catch (e) {
      const msg = e instanceof Error ? e.message : 'Delete failed';
      // Always try local Appwrite fallback deletion (backend route mismatch, 404, or runtime errors).
      try {
        await databases.deleteDocument(DB_ID, COLLECTIONS.documents, doc.$id);
        setDocs(prev => prev.filter(d => d.$id !== doc.$id));
        if (activeDocumentId === doc.$id) setActiveDocument(null);
        setStudyDocumentIdsForScope(
          scopeId,
          selectedDocIds.filter((id) => id !== doc.$id)
        );
        return;
      } catch {
        // continue to surface original API error below
      }
      setError(msg);
    } finally {
      setDeletingId(null);
    }
  };

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    const files = e.dataTransfer.files;
    if (files && files.length > 0) void handleFiles(files);
  };

  const statusIcon = (status: DocRecord['status']) => {
    if (status === 'ready')      return <CheckCircle2 className="w-3 h-3 text-emerald-500" />;
    if (status === 'error')      return <AlertCircle  className="w-3 h-3 text-red-400" />;
    if (status === 'processing' || status === 'pending')
                                 return <Loader2 className="w-3 h-3 animate-spin text-amber-400" />;
    return null;
  };

  const statusColor = (status: DocRecord['status']) => {
    if (status === 'ready')      return 'text-emerald-400';
    if (status === 'error')      return 'text-red-400';
    return 'text-amber-400';
  };

  const handleSelectAllReady = () => {
    setStudyDocumentIdsForScope(scopeId, readyDocIds);
  };

  const handleClearSelection = () => {
    setStudyDocumentIdsForScope(scopeId, []);
  };

  const selectedPdfProfileHint =
    PDF_PROFILE_OPTIONS.find((option) => option.value === pdfProcessingProfile)?.hint
    ?? PDF_PROFILE_OPTIONS[0].hint;

  return (
    <div className="fixed right-0 top-0 z-40 h-[100dvh] w-full max-w-[360px] flex flex-col bg-[#121211] border-l border-white/10 text-zinc-300 md:relative md:top-auto md:right-auto md:z-auto md:h-full md:w-80 md:max-w-none">
      <div className="p-4 flex items-center justify-between border-b border-white/10">
        <h2 className="text-sm font-semibold text-zinc-100 flex items-center gap-2">
          <FileText className="w-4 h-4 text-emerald-500" /> Document Library
          <span
            className="text-[9px] font-mono uppercase tracking-wide text-emerald-400/80 px-1 py-0.5 rounded bg-emerald-500/10 border border-emerald-500/20"
            title="OCR via Azure Document Intelligence · Vectors in Qdrant"
          >
            Azure DI
          </span>
        </h2>
        <button onClick={onClose} className="p-1 hover:bg-white/5 rounded-md text-zinc-400 transition-colors">
          <X className="w-4 h-4" />
        </button>
      </div>

      <div className="flex-1 overflow-y-auto p-4 space-y-6">
        {/* Upload Zone */}
        <div>
          <SectionTitle>Upload PDF</SectionTitle>
          <p className="text-[11px] text-zinc-500 mb-2">Scoped to current chat by default.</p>
          <div className="mb-3">
            <label className="block text-[11px] text-zinc-400 mb-1">PDF Type</label>
            <select
              value={pdfProcessingProfile}
              onChange={(e) => setPdfProcessingProfile(e.target.value as 'auto' | 'text' | 'scanned' | 'handwritten' | 'visual')}
              className="w-full bg-[#1c1c1a] border border-white/10 rounded-lg px-2.5 py-2 text-[12px] text-zinc-300 focus:outline-none focus:ring-1 focus:ring-emerald-500/40"
            >
              {PDF_PROFILE_OPTIONS.map((option) => (
                <option key={option.value} value={option.value}>
                  {option.label}
                </option>
              ))}
            </select>
            <p className="text-[10px] text-zinc-500 mt-1.5">{selectedPdfProfileHint}</p>
          </div>
          {/* OCR Quality Mode picker */}
          <div className="mb-3 flex items-center justify-between">
            <label className="block text-[11px] text-zinc-400">OCR Quality</label>
            <OcrQualityPicker value={pdfOcrQualityMode} onChange={setPdfOcrQualityMode} compact />
          </div>
          <div
            className={cn(
              "mt-2 border-2 border-dashed rounded-xl p-6 flex flex-col items-center justify-center text-center cursor-pointer transition-all group",
              isDragging ? "border-emerald-500/70 bg-emerald-500/5" : "border-white/10 hover:bg-white/5 hover:border-emerald-500/40"
            )}
            onClick={() => fileInputRef.current?.click()}
            onDragOver={e => { e.preventDefault(); setIsDragging(true); }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={onDrop}
          >
            <div className={cn("w-10 h-10 rounded-full flex items-center justify-center mb-3 transition-colors",
              isDragging ? "bg-emerald-500/20 text-emerald-400" : "bg-[#2a2a27]/70 group-hover:bg-emerald-500/10 group-hover:text-emerald-400"
            )}>
              {uploading ? <Loader2 className="w-5 h-5 animate-spin" /> : <UploadCloud className="w-5 h-5" />}
            </div>
            <p className="text-sm font-medium text-zinc-300 group-hover:text-emerald-400">
              {uploading && uploadProgress
                ? `Uploading ${uploadProgress.completed}/${uploadProgress.total}…`
                : 'Drag & drop PDFs here'}
            </p>
            <p className="text-xs text-zinc-500 mt-1">multi-file · max 100 MB · per-page OCR for large docs</p>
          </div>
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.png,.jpg,.jpeg,.webp"
            multiple
            data-testid="pdf-panel-file-input"
            className="hidden"
            onChange={e => {
              const files = e.target.files;
              if (files && files.length > 0) void handleFiles(files);
              e.target.value = '';
            }}
          />
          {dedupNotice && (
            <p className="text-xs text-emerald-300 mt-2 flex items-center gap-1" data-testid="dedup-notice">
              <CheckCircle2 className="w-3 h-3 shrink-0" />
              {dedupNotice}
            </p>
          )}
          {error && <p className="text-xs text-red-400 mt-2 flex items-center gap-1"><AlertCircle className="w-3 h-3" />{error}</p>}
        </div>

        {/* Document List */}
        <div>
          <div className="flex justify-between items-center mb-1">
            <SectionTitle className="m-0">In this scope</SectionTitle>
            <div className="text-[10px] px-1.5 py-0.5 rounded-full bg-[#2a2a27]/80 text-zinc-400 border border-white/10 flex flex-shrink-0">
              <span className="font-medium mr-1">{selectedDocIds.length}</span> attached
            </div>
          </div>
          <p className="text-[11px] text-zinc-500 mb-3">Check the docs you want in the next reply. Use "Re-process with…" to switch a doc to a stronger OCR profile (e.g. Handwritten).</p>

          <div className="flex items-center gap-2 mb-4">
            <button
              onClick={handleSelectAllReady}
              disabled={readyDocIds.length === 0 || readyDocIds.length === selectedDocIds.length}
              className="flex-1 py-1.5 text-[11px] rounded bg-[#2a2a27]/45 border border-white/10 text-zinc-300 hover:bg-[#2a2a27]/80 hover:text-zinc-100 disabled:opacity-40 transition-all font-medium"
            >
              Select All
            </button>
            <button
              onClick={handleClearSelection}
              disabled={selectedDocIds.length === 0}
              className="flex-1 py-1.5 text-[11px] rounded bg-[#2a2a27]/45 border border-white/10 text-zinc-400 hover:bg-[#2a2a27]/80 hover:text-zinc-200 disabled:opacity-40 transition-all font-medium"
            >
              Clear
            </button>
          </div>

          {docs.length === 0 && (
            <div className="mt-4 p-6 border border-dashed border-white/10 rounded-xl text-center">
              <p className="text-xs text-zinc-600">No documents yet. Upload a PDF to get started.</p>
            </div>
          )}

          <div className="space-y-2.5">
            {docs.map(doc => {
              const isReady = doc.status === 'ready';
              const isIncluded = selectedDocIds.includes(doc.$id);

              return (
              <Card
                key={doc.$id}
                className={cn(
                  "p-3 rounded-xl cursor-pointer transition-all border group relative overflow-hidden",
                  isIncluded ? "bg-emerald-500/5 border-emerald-500/20" : "bg-[#1f1f1d]/55 border-white/10 hover:bg-[#2a2a27]/70",
                  activeDocumentId === doc.$id && !isIncluded && "border-white/20 ring-1 ring-white/10"
                )}
                onClick={() => isReady && setActiveDocument(doc.$id)}
              >
                {/* Subtle indicator bar for included docs */}
                {isIncluded && (
                  <div className="absolute left-0 top-0 bottom-0 w-1 bg-emerald-500/60" />
                )}

                <div className="flex items-start gap-3">
                  <FileText className={cn(
                    "w-6 h-6 shrink-0 mt-0.5 transition-colors",
                    isIncluded ? "text-emerald-400" : isReady ? "text-blue-400" : "text-zinc-600"
                  )} />
                  <div className="flex-1 min-w-0">
                    <p className={cn(
                      "text-[13px] font-medium truncate transition-colors",
                      isIncluded ? "text-emerald-50" : "text-zinc-200 group-hover:text-zinc-100"
                    )}>
                      {doc.filename}
                    </p>
                    <p className={cn(
                      "text-[11px] flex items-center gap-1.5 mt-0.5 flex-wrap",
                      isIncluded ? "text-emerald-400/80" : statusColor(doc.status)
                    )}>
                      {statusIcon(doc.status)}
                      <span>{isReady ? `Ready · ${doc.chunk_count ?? 0} chunks` : doc.status}</span>
                      {doc.version_num && doc.version_num > 1 && (
                        <span className="text-[9px] uppercase font-mono px-1 py-px rounded bg-sky-500/15 border border-sky-500/30 text-sky-300">
                          v{doc.version_num}
                        </span>
                      )}
                      {doc.processing_profile && (
                        <span
                          className="text-[9px] uppercase font-mono px-1 py-px rounded bg-white/[0.04] border border-white/10 text-zinc-400"
                          title={`OCR profile: ${doc.processing_profile}`}
                        >
                          {doc.processing_profile}
                        </span>
                      )}
                    </p>
                    {doc.status === 'error' && doc.error_message && (
                      <p className="text-[10px] text-red-400/90 mt-1 line-clamp-2 bg-red-400/10 p-1.5 rounded">{doc.error_message}</p>
                    )}
                  </div>

                  <div className="flex items-center gap-1 shrink-0">
                    {isReady && isLocalMode && (
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          openDocViewer({ docId: doc.$id, pageIndex: 1, label: doc.filename });
                        }}
                        data-testid={`open-viewer-${doc.$id}`}
                        className="p-1.5 rounded-md text-zinc-400 hover:text-emerald-300 hover:bg-emerald-500/10 transition-colors"
                        title="Open in Document Viewer"
                      >
                        <ExternalLink className="w-3.5 h-3.5" />
                      </button>
                    )}
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        if (isReady) toggleStudyDocumentForScope(scopeId, doc.$id);
                      }}
                      className={cn(
                        "p-1.5 rounded-md flex items-center justify-center transition-all",
                        !isReady ? "opacity-30 cursor-not-allowed" : "cursor-pointer",
                        isIncluded
                          ? "bg-emerald-500/20 text-emerald-400 hover:bg-emerald-500/30"
                            : "text-zinc-500 hover:bg-white/5 hover:text-zinc-300"
                      )}
                      title={isReady ? (isIncluded ? 'Remove from this chat' : 'Use in this chat') : 'Processing...'}
                      disabled={!isReady}
                    >
                      {isIncluded ? <CheckSquare className="w-4 h-4" /> : <Square className="w-4 h-4" />}
                    </button>

                    <ReprocessSelect
                      currentProfile={doc.processing_profile ?? 'auto'}
                      disabled={!isReady && doc.status !== 'error'}
                      busy={doc.status === 'processing'}
                      onPick={(profile) => handleReprocessDoc(doc, profile)}
                    />

                    <button
                      onClick={(e) => { e.stopPropagation(); handleDeleteDoc(doc); }}
                      disabled={deletingId === doc.$id}
                      className="p-1.5 rounded-md text-zinc-500 hover:text-red-400 hover:bg-red-400/10 disabled:opacity-50 transition-colors"
                      title="Delete document"
                    >
                      {deletingId === doc.$id ? <Loader2 className="w-4 h-4 animate-spin text-red-400" /> : <Trash2 className="w-4 h-4" />}
                    </button>
                  </div>
                </div>
              </Card>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
}

/**
 * Inline "Re-process with…" dropdown for the Document Library cards. Pops a
 * small profile picker so users can flip a doc from text-mode OCR to the
 * Handwritten recipe (prebuilt-read + ocrHighResolution) without re-uploading.
 * Busy and disabled states match the parent card's status so processing rows
 * don't accept duplicate clicks.
 */
function ReprocessSelect({
  currentProfile,
  disabled,
  busy,
  onPick,
}: {
  currentProfile: PDFProcessingProfile;
  disabled: boolean;
  busy: boolean;
  onPick: (profile: PDFProcessingProfile) => void;
}) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const onDoc = (e: MouseEvent) => {
      if (!ref.current) return;
      if (!ref.current.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener('mousedown', onDoc);
    return () => document.removeEventListener('mousedown', onDoc);
  }, [open]);

  return (
    <div className="relative" ref={ref} onClick={(e) => e.stopPropagation()}>
      <button
        type="button"
        onClick={() => !disabled && !busy && setOpen(v => !v)}
        disabled={disabled || busy}
        className={cn(
          'p-1.5 rounded-md transition-colors',
          busy
            ? 'text-amber-400 bg-amber-500/10'
            : disabled
              ? 'text-zinc-700 cursor-not-allowed'
              : 'text-zinc-500 hover:text-zinc-200 hover:bg-white/5',
        )}
        title={busy ? 'Re-processing…' : 'Re-process with…'}
      >
        {busy ? <Loader2 className="w-4 h-4 animate-spin" /> : <RefreshCw className="w-4 h-4" />}
      </button>
      {open && (
        <div className="absolute right-0 top-full mt-1 z-30 w-[180px] rounded-md border border-white/10 bg-[#161616] shadow-2xl p-1 animate-in fade-in zoom-in-95 duration-100">
          <div className="px-2 py-1 text-[10px] uppercase tracking-wide text-zinc-500">
            Re-process with
          </div>
          {PDF_PROFILE_OPTIONS.map(opt => (
            <button
              key={opt.value}
              type="button"
              onClick={() => { setOpen(false); onPick(opt.value); }}
              className={cn(
                'w-full text-left px-2 py-1.5 rounded text-[11px] transition-colors',
                opt.value === currentProfile
                  ? 'bg-emerald-500/10 text-emerald-200'
                  : 'text-zinc-300 hover:bg-white/5',
              )}
              title={opt.hint}
            >
              {opt.label}
              {opt.value === currentProfile && <span className="ml-1 text-emerald-400">·</span>}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

// ── Research Panel ────────────────────────────────────────────────────────────

export function ResearchPanel({ onClose }: { onClose: () => void }) {
  const [query, setQuery] = useState('');
  const [isSearching, setIsSearching] = useState(false);
  const [answer, setAnswer] = useState('');
  const [sources, setSources] = useState<SourceItem[]>([]);
  const [error, setError] = useState('');
  const { activeChatId } = useChatStore();

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim() || isSearching) return;
    setIsSearching(true);
    setError('');
    setAnswer('');
    setSources([]);

    try {
      const result = await runResearch(query.trim(), activeChatId ?? 'default');
      setAnswer(result.answer ?? '');
      setSources(result.sources ?? []);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Research failed. Is the backend running?');
    } finally {
      setIsSearching(false);
    }
  };

  return (
    <div className="fixed right-0 top-0 z-40 h-[100dvh] w-full max-w-[360px] flex flex-col bg-[#121211] border-l border-white/10 text-zinc-300 md:relative md:top-auto md:right-auto md:z-auto md:h-full md:w-80 md:max-w-none">
      <div className="p-4 flex items-center justify-between border-b border-white/10">
        <h2 className="text-sm font-semibold text-zinc-100 flex items-center gap-2">
          <Search className="w-4 h-4 text-emerald-400" /> Web Research
        </h2>
        <button onClick={onClose} className="p-1 hover:bg-white/5 rounded-md text-zinc-400 transition-colors">
          <X className="w-4 h-4" />
        </button>
      </div>

      <form onSubmit={handleSearch} className="p-4 border-b border-white/10">
        <div className="relative">
          <Search className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-zinc-500" />
          <input
            type="text"
            value={query}
            onChange={e => setQuery(e.target.value)}
            placeholder="Search the web..."
            className="w-full bg-[#1f1f1d] border border-white/10 rounded-lg pl-9 pr-10 py-2 text-sm text-zinc-200 placeholder:text-zinc-600 focus:outline-none focus:border-emerald-500/40 focus:ring-1 focus:ring-emerald-500/40 transition-all"
          />
          <button
            type="submit"
            disabled={!query.trim() || isSearching}
            className="absolute right-2 top-1/2 -translate-y-1/2 p-1 text-zinc-500 hover:text-emerald-400 disabled:opacity-40 transition-colors"
          >
            {isSearching ? <Loader2 className="w-4 h-4 animate-spin" /> : <RefreshCw className="w-4 h-4" />}
          </button>
        </div>
        {error && <p className="text-xs text-red-400 mt-2 flex items-center gap-1"><AlertCircle className="w-3 h-3" />{error}</p>}
      </form>

      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {/* AI Answer */}
        {answer && (
          <div>
            <SectionTitle>AI Synthesis</SectionTitle>
            <div className="mt-2 p-3 bg-emerald-500/5 border border-emerald-500/20 rounded-lg text-xs text-zinc-300 leading-relaxed whitespace-pre-wrap">
              {answer}
            </div>
          </div>
        )}

        {/* Sources */}
        {sources.length > 0 && (
          <div>
            <SectionTitle>Sources ({sources.length})</SectionTitle>
            <div className="space-y-3 mt-2">
              {sources.map(src => (
                <Card
                  key={src.citation_index}
                  className="p-3 bg-[#1f1f1d]/55 hover:bg-[#2a2a27]/70 transition-colors group cursor-pointer"
                  onClick={() => src.url && window.open(src.url, '_blank')}
                >
                  <div className="flex items-start justify-between gap-2 mb-2">
                    <h4 className="text-sm font-medium text-emerald-400 group-hover:text-emerald-300 leading-snug">
                      {src.title}
                    </h4>
                    <ExternalLink className="w-3.5 h-3.5 text-zinc-600 group-hover:text-emerald-400 shrink-0 mt-0.5" />
                  </div>
                  <p className="text-xs text-zinc-400 line-clamp-3 mb-3">{src.excerpt}</p>
                  <div className="flex items-center gap-2">
                    <Badge variant="green">[{src.citation_index}]</Badge>
                    <span className="text-[10px] text-zinc-500 truncate font-mono">
                      {src.url ? new URL(src.url).hostname : ''}
                    </span>
                  </div>
                </Card>
              ))}
            </div>
          </div>
        )}

        {/* Empty state */}
        {!isSearching && !answer && sources.length === 0 && !error && (
          <p className="text-xs text-zinc-600 text-center mt-8">
            Enter a query to search and synthesize from live web sources using Tavily + DeepSeek R1.
          </p>
        )}
      </div>
    </div>
  );
}

// ── Settings Panel ────────────────────────────────────────────────────────────

/**
 * Cost & usage dashboard section. Pulls a single /billing/summary for the
 * current month, renders three stacked cards (OpenRouter, Azure, Free) plus
 * a budget editor. Refreshes every 30s while the panel is open so the
 * "spend so far" number isn't stale by the time the user finishes a long
 * chat session.
 */
function CostSection() {
  const [summary, setSummary] = useState<BillingSummary | null>(null);
  const [byModel, setByModel] = useState<BillingByModelEntry[]>([]);
  const [byConv, setByConv] = useState<BillingByConversationEntry[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [editing, setEditing] = useState(false);
  const [budgetOrDraft, setBudgetOrDraft] = useState('');
  const [budgetAzDraft, setBudgetAzDraft] = useState('');
  const [savingBudget, setSavingBudget] = useState(false);
  const [showBreakdown, setShowBreakdown] = useState(false);

  const refresh = async () => {
    try {
      const [s, m, c] = await Promise.all([
        getBillingSummary(),
        getBillingByModel().catch(() => [] as BillingByModelEntry[]),
        getBillingByConversation().catch(() => [] as BillingByConversationEntry[]),
      ]);
      setSummary(s);
      setByModel(m);
      setByConv(c);
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not load cost data');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void refresh();
    const id = window.setInterval(refresh, 30_000);
    return () => window.clearInterval(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const startEdit = () => {
    if (!summary) return;
    setBudgetOrDraft(String(summary.openrouter.budget_bdt));
    setBudgetAzDraft(String(summary.azure.budget_bdt));
    setEditing(true);
  };

  const saveBudget = async () => {
    setSavingBudget(true);
    try {
      await updateBillingBudget({
        budget_bdt_openrouter: Number(budgetOrDraft) || 0,
        budget_bdt_azure: Number(budgetAzDraft) || 0,
      });
      setEditing(false);
      await refresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Budget update failed');
    } finally {
      setSavingBudget(false);
    }
  };

  return (
    <div>
      <div className="flex items-center justify-between mb-2">
        <SectionTitle className="flex items-center gap-2">
          <DollarSign className="w-4 h-4 text-emerald-400" /> Cost & Usage
        </SectionTitle>
        <button
          onClick={refresh}
          className="p-1 rounded-md text-zinc-500 hover:text-zinc-200 hover:bg-white/5 transition-colors"
          title="Refresh"
        >
          <RefreshCw className={cn('w-3.5 h-3.5', loading && 'animate-spin')} />
        </button>
      </div>

      {error && (
        <div className="text-[11px] text-red-400 bg-red-500/10 border border-red-500/20 rounded px-2 py-1 mb-2">
          {error}
        </div>
      )}

      {loading && !summary && (
        <p className="text-[11px] text-zinc-500 italic">Loading…</p>
      )}

      {summary && (
        <>
          {/* Soft-block banner — only fires when a budget is hit */}
          {(summary.over_budget_openrouter || summary.over_budget_azure || summary.over_hard_ceiling) && (
            <div className={cn(
              'flex items-start gap-2 rounded-md px-2 py-2 mb-3 text-[11px] leading-snug',
              summary.over_hard_ceiling
                ? 'bg-red-500/15 border border-red-500/30 text-red-100'
                : 'bg-amber-500/10 border border-amber-500/30 text-amber-100',
            )}>
              <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
              <div>
                {summary.over_hard_ceiling
                  ? `Hard ceiling reached (${summary.grand_total_bdt} BDT). Even paid models with confirmation are blocked.`
                  : summary.over_budget_openrouter && summary.over_budget_azure
                  ? 'Both budgets hit. Picker defaults to free models; pick a paid model to spend one turn at a time.'
                  : summary.over_budget_openrouter
                  ? 'OpenRouter budget hit. Free models still work; pick a paid model to confirm a turn.'
                  : 'Azure budget hit. Embeddings still flow; large OCR runs will ask to confirm.'}
              </div>
            </div>
          )}

          {/* Overview card */}
          <div className="rounded-md border border-white/10 bg-[#1a1a18] p-2.5 mb-3 text-[11px] space-y-2">
            <div className="flex items-center justify-between text-zinc-400">
              <span>{summary.month}</span>
              <span className="font-mono">Day {summary.day_of_month}/{summary.days_in_month}</span>
            </div>
            <BudgetBar
              label="OpenRouter"
              spent={summary.openrouter.spent_bdt}
              budget={summary.openrouter.budget_bdt}
              accent="emerald"
            />
            <BudgetBar
              label="Azure"
              spent={summary.azure.total_spent_bdt}
              budget={summary.azure.budget_bdt}
              accent="sky"
            />
            <div className="border-t border-white/5 pt-2 flex items-center justify-between">
              <span className="text-zinc-200 font-medium">Total</span>
              <span className="font-mono text-zinc-100">
                {summary.grand_total_bdt} / {summary.grand_budget_bdt} BDT
                <span className="text-zinc-500 ml-1">({summary.grand_percent_used}%)</span>
              </span>
            </div>
            <div className="flex items-center justify-between text-[10px] text-zinc-500">
              <span className="flex items-center gap-1">
                <TrendingUp className="w-3 h-3" />
                Projected end-of-month: {summary.grand_projected_month_end_bdt} BDT
              </span>
            </div>
          </div>

          {/* Azure DI free-tier meter — sneaky-useful for OCR-heavy weeks */}
          <div className="rounded-md border border-white/10 bg-[#1a1a18] p-2.5 mb-3 text-[11px] space-y-1.5">
            <div className="flex items-center justify-between text-zinc-300">
              <span>Azure DI free pages</span>
              <span className="font-mono">
                {summary.azure.docint_free_pages_used} / {summary.azure.docint_free_pages_total}
              </span>
            </div>
            <div className="h-1.5 rounded-full bg-white/5 overflow-hidden">
              <div
                className={cn(
                  'h-full transition-all',
                  summary.azure.docint_free_pages_used >= summary.azure.docint_free_pages_total
                    ? 'bg-red-400/70'
                    : summary.azure.docint_free_pages_used / summary.azure.docint_free_pages_total > 0.8
                    ? 'bg-amber-400/70'
                    : 'bg-emerald-400/70',
                )}
                style={{
                  width: `${Math.min(100, 100 * summary.azure.docint_free_pages_used / Math.max(1, summary.azure.docint_free_pages_total))}%`,
                }}
              />
            </div>
            <p className="text-[10px] text-zinc-500">
              {Math.max(0, summary.azure.docint_free_pages_total - summary.azure.docint_free_pages_used)} pages left this month before OCR starts billing.
            </p>
          </div>

          {/* Breakdown toggle */}
          <button
            type="button"
            onClick={() => setShowBreakdown(v => !v)}
            className="w-full text-left text-[10px] text-zinc-500 hover:text-zinc-300 mb-1.5 flex items-center justify-between"
          >
            <span>{showBreakdown ? '▼' : '▶'} Breakdown</span>
            <span className="text-[10px]">
              {summary.openrouter.free_calls} free · {summary.openrouter.paid_calls} paid
            </span>
          </button>

          {showBreakdown && (
            <div className="space-y-2 mb-3">
              {byModel.length > 0 && (
                <div className="rounded-md border border-white/10 bg-[#1a1a18] p-2 text-[11px]">
                  <div className="text-[10px] uppercase tracking-wide text-zinc-500 mb-1">By model</div>
                  <ul className="space-y-0.5">
                    {byModel.slice(0, 6).map(m => (
                      <li key={`${m.provider}:${m.model_or_service}`} className="flex items-center justify-between gap-2">
                        <span className="text-zinc-300 truncate" title={m.model_or_service}>
                          {m.model_or_service.split('/').pop()}
                        </span>
                        <span className="font-mono text-zinc-400 shrink-0">
                          {m.spent_bdt} BDT · {m.calls}
                        </span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {byConv.length > 0 && (
                <div className="rounded-md border border-white/10 bg-[#1a1a18] p-2 text-[11px]">
                  <div className="text-[10px] uppercase tracking-wide text-zinc-500 mb-1">Top chats by cost</div>
                  <ul className="space-y-0.5">
                    {byConv.slice(0, 5).map(c => (
                      <li key={c.conversation_id} className="flex items-center justify-between gap-2">
                        <span className="text-zinc-300 truncate font-mono" title={c.conversation_id}>
                          {c.conversation_id.slice(0, 12)}…
                        </span>
                        <span className="font-mono text-zinc-400 shrink-0">
                          {c.spent_bdt} BDT
                        </span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          )}

          {/* Budget editor */}
          <div className="rounded-md border border-white/10 bg-[#1a1a18] p-2.5 text-[11px]">
            <div className="flex items-center justify-between mb-1.5">
              <span className="text-zinc-300 font-medium">Monthly budgets (BDT)</span>
              {!editing ? (
                <button
                  onClick={startEdit}
                  className="text-[10px] text-emerald-300 hover:text-emerald-200"
                >
                  Edit
                </button>
              ) : (
                <button
                  onClick={() => setEditing(false)}
                  className="text-[10px] text-zinc-500 hover:text-zinc-300"
                  disabled={savingBudget}
                >
                  Cancel
                </button>
              )}
            </div>
            {editing ? (
              <div className="space-y-1.5">
                <label className="flex items-center justify-between gap-2">
                  <span className="text-zinc-400">OpenRouter</span>
                  <input
                    type="number"
                    min={0}
                    value={budgetOrDraft}
                    onChange={e => setBudgetOrDraft(e.target.value)}
                    className="w-20 bg-[#0f0f0e] border border-white/10 rounded px-1.5 py-0.5 text-right text-zinc-100 focus:outline-none focus:border-emerald-400/40"
                  />
                </label>
                <label className="flex items-center justify-between gap-2">
                  <span className="text-zinc-400">Azure</span>
                  <input
                    type="number"
                    min={0}
                    value={budgetAzDraft}
                    onChange={e => setBudgetAzDraft(e.target.value)}
                    className="w-20 bg-[#0f0f0e] border border-white/10 rounded px-1.5 py-0.5 text-right text-zinc-100 focus:outline-none focus:border-sky-400/40"
                  />
                </label>
                <button
                  onClick={saveBudget}
                  disabled={savingBudget}
                  className="w-full mt-1 py-1 rounded bg-emerald-500/20 border border-emerald-500/30 text-emerald-200 text-[11px] hover:bg-emerald-500/30 disabled:opacity-50"
                >
                  {savingBudget ? 'Saving…' : 'Save'}
                </button>
              </div>
            ) : (
              <div className="space-y-0.5 text-zinc-400">
                <div className="flex justify-between"><span>OpenRouter</span><span className="font-mono">{summary.openrouter.budget_bdt}</span></div>
                <div className="flex justify-between"><span>Azure</span><span className="font-mono">{summary.azure.budget_bdt}</span></div>
                <div className="flex justify-between border-t border-white/5 pt-0.5 mt-1 text-zinc-300"><span>Total</span><span className="font-mono">{summary.grand_budget_bdt}</span></div>
              </div>
            )}
          </div>

          {(summary.free_services.tavily_calls > 0 || summary.free_services.brave_calls > 0) && (
            <p className="text-[10px] text-zinc-500 mt-2 leading-snug">
              Free services this month: Tavily {summary.free_services.tavily_calls}/1000 · Brave {summary.free_services.brave_calls}
            </p>
          )}
        </>
      )}
    </div>
  );
}

function BudgetBar({
  label, spent, budget, accent,
}: {
  label: string;
  spent: number;
  budget: number;
  accent: 'emerald' | 'sky';
}) {
  const pct = budget > 0 ? Math.min(100, (spent / budget) * 100) : 0;
  const over = budget > 0 && spent >= budget;
  const fillColor =
    over ? 'bg-red-400/70' :
    pct > 80 ? 'bg-amber-400/70' :
    accent === 'emerald' ? 'bg-emerald-400/70' : 'bg-sky-400/70';
  return (
    <div className="space-y-0.5">
      <div className="flex items-center justify-between">
        <span className="text-zinc-300">{label}</span>
        <span className="font-mono text-zinc-400">
          {spent} / {budget} BDT
          <span className="text-zinc-600 ml-1">({budget > 0 ? Math.round((spent / budget) * 100) : 0}%)</span>
        </span>
      </div>
      <div className="h-1.5 rounded-full bg-white/5 overflow-hidden">
        <div className={cn('h-full transition-all', fillColor)} style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}

/**
 * Memories section — lists everything `remember_fact` has saved for the
 * current user, with manual add and per-row delete. Used inside SettingsPanel.
 */
function MemoriesSection() {
  const [memories, setMemories] = useState<MemoryRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [adding, setAdding] = useState(false);
  const [draft, setDraft] = useState('');
  const { autoExtractMemories, setAutoExtractMemories } = useChatStore();

  const refresh = async () => {
    setLoading(true);
    setError(null);
    try {
      const items = await listMemories();
      setMemories(items);
    } catch (e) {
      // Map common failure shapes to friendlier wording so the panel doesn't
      // surface raw HTTP details like "Not Found" (which historically meant
      // the backend hadn't reloaded the router yet — confusing for users).
      const raw = e instanceof Error ? e.message : String(e);
      let friendly = 'Failed to load memories. Try Refresh.';
      if (/401|sign in|jwt/i.test(raw)) {
        friendly = 'Session expired — please sign out and back in.';
      } else if (/404|not found/i.test(raw)) {
        friendly = 'Memory service is offline. Try restarting the backend.';
      } else if (raw && raw.length < 120) {
        friendly = raw;
      }
      setError(friendly);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void refresh();
  }, []);

  const handleAdd = async () => {
    const content = draft.trim();
    if (!content) return;
    setAdding(true);
    try {
      const created = await createMemory(content);
      setMemories(prev => [created, ...prev.filter(m => m.id !== created.id)]);
      setDraft('');
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Add failed');
    } finally {
      setAdding(false);
    }
  };

  const handleDelete = async (id: string) => {
    // Optimistic — drop locally first, then reconcile on error.
    const snapshot = memories;
    setMemories(prev => prev.filter(m => m.id !== id));
    try {
      await deleteMemory(id);
    } catch (e) {
      setMemories(snapshot);
      setError(e instanceof Error ? e.message : 'Delete failed');
    }
  };

  return (
    <div>
      <div className="flex items-center justify-between mb-2">
        <SectionTitle className="flex items-center gap-2">
          <Brain className="w-4 h-4 text-violet-300" /> Memories
        </SectionTitle>
        <button
          onClick={refresh}
          className="p-1 rounded-md text-zinc-500 hover:text-zinc-200 hover:bg-white/5 transition-colors"
          title="Refresh"
        >
          <RefreshCw className={cn('w-3.5 h-3.5', loading && 'animate-spin')} />
        </button>
      </div>

      <p className="text-[11px] text-zinc-500 mb-3 leading-relaxed">
        Facts the assistant has saved about you. These are injected into every chat so the model remembers across sessions.
      </p>

      {/* Auto-extract toggle — when on, every chat turn runs a cheap-model
          pass that silently saves new user facts (ChatGPT behavior). */}
      <div className="flex items-start justify-between gap-3 bg-[#1a1a18] border border-white/5 rounded-md px-2.5 py-2 mb-3">
        <div className="min-w-0">
          <div className="text-[12px] font-medium text-zinc-100 leading-tight">
            Auto-update memory
          </div>
          <div className="text-[10px] text-zinc-500 leading-snug mt-0.5">
            Silently extract memorable facts from each chat turn. Adds ~1s after each reply.
          </div>
        </div>
        <button
          type="button"
          role="switch"
          aria-checked={autoExtractMemories}
          onClick={() => setAutoExtractMemories(!autoExtractMemories)}
          className={cn(
            'relative w-9 h-5 rounded-full transition-colors shrink-0 mt-0.5',
            autoExtractMemories ? 'bg-violet-500/80' : 'bg-zinc-700',
          )}
          title={autoExtractMemories ? 'Auto-extract ON' : 'Auto-extract OFF'}
        >
          <span
            className={cn(
              'absolute top-0.5 w-4 h-4 rounded-full bg-white transition-all',
              autoExtractMemories ? 'left-[18px]' : 'left-0.5',
            )}
          />
        </button>
      </div>

      {/* Add row */}
      <div className="flex items-center gap-2 mb-3">
        <input
          value={draft}
          onChange={e => setDraft(e.target.value)}
          onKeyDown={e => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault();
              void handleAdd();
            }
          }}
          placeholder="Add a memory..."
          disabled={adding}
          className="flex-1 bg-[#1f1f1d] border border-white/10 rounded-md px-2.5 py-1.5 text-[12px] text-zinc-100 placeholder-zinc-600 focus:outline-none focus:border-violet-400/40"
        />
        <button
          onClick={handleAdd}
          disabled={adding || !draft.trim()}
          className="p-1.5 rounded-md bg-violet-500/15 border border-violet-400/20 text-violet-200 hover:bg-violet-500/25 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
          title="Add"
        >
          {adding ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Plus className="w-3.5 h-3.5" />}
        </button>
      </div>

      {error && (
        <div className="text-[11px] text-red-400 bg-red-500/10 border border-red-500/20 rounded px-2 py-1 mb-2">
          {error}
        </div>
      )}

      {!loading && memories.length === 0 && (
        <p className="text-[11px] text-zinc-500 italic">
          No memories yet. Tell the assistant something like "remember that I prefer Python for examples" and it'll save it here.
        </p>
      )}

      <ul className="space-y-1.5">
        {memories.map(m => (
          <li
            key={m.id}
            className="group flex items-start gap-2 bg-[#1a1a18] border border-white/5 rounded-md px-2.5 py-2 text-[12px]"
          >
            <Brain className="w-3 h-3 text-violet-400/60 mt-0.5 shrink-0" />
            <div className="flex-1 min-w-0">
              <div className="text-zinc-200 leading-snug break-words">{m.content}</div>
              {m.tags && (
                <div className="text-[10px] text-zinc-500 font-mono mt-1">{m.tags}</div>
              )}
            </div>
            <button
              onClick={() => handleDelete(m.id)}
              className="opacity-0 group-hover:opacity-100 transition-opacity p-1 rounded text-zinc-500 hover:text-red-400 hover:bg-white/5"
              title="Forget this memory"
            >
              <Trash2 className="w-3 h-3" />
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}


function ProjectMemorySection() {
  const { activeProjectId, openDocViewer } = useChatStore();
  const projectId = activeProjectId || 'default-local-project';
  const [viewMode, setViewMode] = useState<'current' | 'history' | 'as_of'>('current');
  const [asOfDate, setAsOfDate] = useState<string>(() => new Date().toISOString().slice(0, 10));
  const [records, setRecords] = useState<ProjectMemoryRecord[]>([]);
  const [loading, setLoading] = useState(false);
  const [kind, setKind] = useState<ProjectMemoryKind>('decision');
  const [status, setStatus] = useState<ProjectMemoryStatus>('provisional');
  const [title, setTitle] = useState('');
  const [content, setContent] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editTitle, setEditTitle] = useState('');
  const [editContent, setEditContent] = useState('');
  const [editStatus, setEditStatus] = useState<ProjectMemoryStatus>('accepted');
  const [errMsg, setErrMsg] = useState<string | null>(null);

  const loadMemories = async () => {
    setLoading(true);
    setErrMsg(null);
    try {
      const asOfIso = viewMode === 'as_of' && asOfDate ? `${asOfDate}T23:59:59Z` : undefined;
      const rows = await listProjectMemories({
        projectId,
        mode: viewMode,
        asOf: asOfIso,
      });
      setRecords(rows);
    } catch (e) {
      setErrMsg(e instanceof Error ? e.message : 'Failed to load project memory');
      setRecords([]);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadMemories();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId, viewMode, asOfDate]);

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!title.trim() || !content.trim() || submitting) return;
    setSubmitting(true);
    setErrMsg(null);
    try {
      await createProjectMemory({
        project_id: projectId,
        kind,
        status,
        title: title.trim(),
        content: content.trim(),
      });
      setTitle('');
      setContent('');
      await loadMemories();
    } catch (err) {
      setErrMsg(err instanceof Error ? err.message : 'Create failed');
    } finally {
      setSubmitting(false);
    }
  };

  const startSupersede = (rec: ProjectMemoryRecord) => {
    setEditingId(rec.id);
    setEditTitle(rec.title);
    setEditContent(rec.content);
    setEditStatus('accepted');
  };

  const handleSaveSupersede = async (rec: ProjectMemoryRecord) => {
    if (!editTitle.trim() || !editContent.trim() || submitting) return;
    setSubmitting(true);
    setErrMsg(null);
    try {
      await supersedeProjectMemory(rec.id, {
        project_id: projectId,
        kind: rec.kind,
        status: editStatus,
        title: editTitle.trim(),
        content: editContent.trim(),
        source_ref: rec.source_ref,
      });
      setEditingId(null);
      await loadMemories();
    } catch (err) {
      setErrMsg(err instanceof Error ? err.message : 'Supersede failed');
    } finally {
      setSubmitting(false);
    }
  };

  const handleDelete = async (rec: ProjectMemoryRecord) => {
    try {
      await deleteProjectMemory(rec.id, projectId);
      setRecords(prev => prev.filter(r => r.id !== rec.id));
    } catch (err) {
      setErrMsg(err instanceof Error ? err.message : 'Delete failed');
    }
  };

  return (
    <div data-testid="project-memory-section">
      <div className="flex items-center justify-between gap-2">
        <SectionTitle className="flex items-center gap-2 m-0">
          <Brain className="w-4 h-4 text-emerald-400" /> Project Memory
        </SectionTitle>
        <a
          href={exportProjectUrl(projectId)}
          target="_blank"
          rel="noreferrer"
          className="text-[10px] text-zinc-400 hover:text-emerald-300 underline"
        >
          Export JSON
        </a>
      </div>
      <p className="text-[10px] text-zinc-500 mt-1">
        Decisions, preferences &amp; facts scoped to <code className="text-zinc-300">{projectId}</code> with lineage.
      </p>

      {/* Current / History / As-of filter */}
      <div className="flex items-center gap-1 mt-2" data-testid="pm-mode-tabs">
        {(['current', 'history', 'as_of'] as const).map(m => (
          <button
            key={m}
            type="button"
            onClick={() => setViewMode(m)}
            className={cn(
              'px-2 py-1 rounded text-[10px] font-medium border transition-colors',
              viewMode === m
                ? 'bg-emerald-500/15 border-emerald-500/30 text-emerald-200'
                : 'bg-[#1f1f1d] border-white/10 text-zinc-400 hover:text-zinc-200'
            )}
          >
            {m === 'current' ? 'Current' : m === 'history' ? 'History' : 'As-of'}
          </button>
        ))}
        {viewMode === 'as_of' && (
          <input
            type="date"
            value={asOfDate}
            onChange={(e) => setAsOfDate(e.target.value)}
            data-testid="pm-asof-input"
            className="ml-auto bg-[#1f1f1d] border border-white/10 rounded px-1.5 py-0.5 text-[10px] text-zinc-200"
          />
        )}
      </div>

      {/* Add form */}
      <form onSubmit={handleCreate} data-testid="pm-create-form" className="mt-2.5 space-y-1.5 bg-[#1a1a18] border border-white/10 rounded-lg p-2.5">
        <div className="flex gap-1.5">
          <select
            value={kind}
            onChange={(e) => setKind(e.target.value as ProjectMemoryKind)}
            className="flex-1 bg-[#121211] border border-white/10 rounded px-1.5 py-1 text-[11px] text-zinc-200"
          >
            <option value="decision">decision</option>
            <option value="preference">preference</option>
            <option value="fact">fact</option>
            <option value="open_question">open_question</option>
          </select>
          <select
            value={status}
            onChange={(e) => setStatus(e.target.value as ProjectMemoryStatus)}
            className="flex-1 bg-[#121211] border border-white/10 rounded px-1.5 py-1 text-[11px] text-zinc-200"
          >
            <option value="provisional">provisional</option>
            <option value="accepted">accepted</option>
            <option value="open">open</option>
          </select>
        </div>
        <input
          value={title}
          onChange={(e) => setTitle(e.target.value)}
          placeholder="Title (e.g. Sensor sampling window)"
          data-testid="pm-title-input"
          className="w-full bg-[#121211] border border-white/10 rounded px-2 py-1 text-xs text-zinc-200 placeholder-zinc-500"
        />
        <textarea
          value={content}
          onChange={(e) => setContent(e.target.value)}
          rows={2}
          placeholder="Decision or preference details…"
          data-testid="pm-content-input"
          className="w-full bg-[#121211] border border-white/10 rounded px-2 py-1 text-xs text-zinc-200 placeholder-zinc-500 resize-none"
        />
        <button
          type="submit"
          disabled={submitting || !title.trim() || !content.trim()}
          data-testid="pm-submit-btn"
          className="w-full py-1.5 rounded bg-emerald-500/20 border border-emerald-500/30 text-emerald-200 text-[11px] font-medium hover:bg-emerald-500/30 disabled:opacity-40 transition-colors"
        >
          {submitting ? 'Saving…' : 'Add Project Memory'}
        </button>
      </form>

      {errMsg && <p className="text-[11px] text-red-400 mt-1.5">{errMsg}</p>}

      {/* List */}
      <div className="mt-2.5 space-y-2">
        {loading && <div className="text-[11px] text-zinc-500">Loading lineage…</div>}
        {!loading && records.length === 0 && (
          <div className="text-[11px] text-zinc-500 py-2">No project memories in this view.</div>
        )}
        {records.map(rec => {
          const docId = typeof rec.source_ref?.document_id === 'string' ? rec.source_ref.document_id : null;
          const pageIdx = typeof rec.source_ref?.page_index === 'number' ? rec.source_ref.page_index : 1;
          return (
            <div key={rec.id} className="rounded-lg bg-[#1f1f1d] border border-white/10 p-2.5 text-xs space-y-1.5">
              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center gap-1">
                    <span className="text-[9px] uppercase font-mono px-1 py-0.5 rounded bg-white/5 text-zinc-300">
                      {rec.kind}
                    </span>
                    <span className={cn(
                      'text-[9px] uppercase font-mono px-1 py-0.5 rounded',
                      rec.status === 'accepted' ? 'bg-emerald-500/20 text-emerald-300' :
                      rec.status === 'provisional' ? 'bg-amber-500/20 text-amber-300' :
                      rec.status === 'superseded' ? 'bg-zinc-700 text-zinc-400 line-through' :
                      'bg-zinc-700 text-zinc-300'
                    )}>
                      {rec.status}
                    </span>
                  </div>
                  <div className="font-medium text-zinc-100 mt-1">{rec.title}</div>
                </div>
                <button
                  type="button"
                  onClick={() => handleDelete(rec)}
                  className="p-1 text-zinc-500 hover:text-red-400 transition-colors"
                  title="Delete memory"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
              <p className="text-[11px] text-zinc-300 leading-snug">{rec.content}</p>
              <div className="flex flex-wrap items-center justify-between gap-1 text-[10px] text-zinc-500">
                <span>Effective: {rec.effective_at.slice(0, 10)}</span>
                {rec.supersedes_id && <span>Supersedes: {rec.supersedes_id.slice(0, 8)}</span>}
              </div>
              {docId && (
                <button
                  type="button"
                  onClick={() => openDocViewer({ docId, pageIndex: pageIdx })}
                  className="text-[10px] text-emerald-400 hover:underline"
                >
                  Open cited page (PDF p.{pageIdx})
                </button>
              )}
              {rec.status !== 'superseded' && editingId !== rec.id && (
                <button
                  type="button"
                  data-testid={`pm-supersede-btn-${rec.id}`}
                  onClick={() => startSupersede(rec)}
                  className="text-[10px] text-sky-300 hover:text-sky-200 underline"
                >
                  Supersede / Correct
                </button>
              )}
              {editingId === rec.id && (
                <div className="mt-1.5 pt-2 border-t border-white/10 space-y-1.5">
                  <input
                    value={editTitle}
                    onChange={(e) => setEditTitle(e.target.value)}
                    className="w-full bg-[#121211] border border-white/10 rounded px-2 py-1 text-[11px] text-zinc-200"
                  />
                  <textarea
                    value={editContent}
                    onChange={(e) => setEditContent(e.target.value)}
                    rows={2}
                    className="w-full bg-[#121211] border border-white/10 rounded px-2 py-1 text-[11px] text-zinc-200 resize-none"
                  />
                  <div className="flex items-center gap-1.5">
                    <select
                      value={editStatus}
                      onChange={(e) => setEditStatus(e.target.value as ProjectMemoryStatus)}
                      className="bg-[#121211] border border-white/10 rounded px-1.5 py-1 text-[10px] text-zinc-200"
                    >
                      <option value="accepted">accepted</option>
                      <option value="provisional">provisional</option>
                      <option value="resolved">resolved</option>
                    </select>
                    <button
                      type="button"
                      data-testid="pm-supersede-save"
                      onClick={() => void handleSaveSupersede(rec)}
                      className="px-2 py-1 rounded bg-sky-500/20 border border-sky-500/30 text-sky-200 text-[10px] font-medium"
                    >
                      Save Correction
                    </button>
                    <button
                      type="button"
                      onClick={() => setEditingId(null)}
                      className="px-2 py-1 rounded text-zinc-400 text-[10px]"
                    >
                      Cancel
                    </button>
                  </div>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}

export function SettingsPanel({ onClose }: { onClose: () => void }) {
  const [backendOk, setBackendOk] = useState<boolean | null>(null);
  const { user } = useChatStore();

  useEffect(() => {
    pingBackend().then(ok => setBackendOk(ok));
  }, []);

  return (
    <div className="fixed right-0 top-0 z-40 h-[100dvh] w-full max-w-[360px] flex flex-col bg-[#121211] border-l border-white/10 text-zinc-300 md:relative md:top-auto md:right-auto md:z-auto md:h-full md:w-80 md:max-w-none">
      <div className="p-4 flex items-center justify-between border-b border-white/10">
        <h2 className="text-sm font-semibold text-zinc-100 flex items-center gap-2">
          <Settings className="w-4 h-4 text-zinc-400" /> Settings
        </h2>
        <button onClick={onClose} className="p-1 hover:bg-white/5 rounded-md text-zinc-400 transition-colors">
          <X className="w-4 h-4" />
        </button>
      </div>

      <div className="flex-1 overflow-y-auto p-4 space-y-6">
        {/* Account */}
        <div>
          <SectionTitle className="flex items-center gap-2">
            <KeyRound className="w-4 h-4" /> Account
          </SectionTitle>
          <div className="mt-2 space-y-2 text-xs">
            <div className="flex justify-between text-zinc-400">
              <span>Email</span>
              <span className="text-zinc-300 font-mono truncate max-w-[160px]">{user?.email}</span>
            </div>
            <div className="flex justify-between text-zinc-400">
              <span>User ID</span>
              <span className="text-zinc-500 font-mono truncate max-w-[160px]">{user?.$id?.slice(0, 12)}...</span>
            </div>
          </div>
        </div>

        <div className="w-full h-px bg-white/10" />

        {/* Backend Status */}
        <div>
          <SectionTitle>Backend Status</SectionTitle>
          <div className="mt-2 space-y-2">
            <div className="flex items-center justify-between text-xs bg-[#1f1f1d] rounded-lg px-3 py-2 border border-white/10">
              <span className="text-zinc-400">FastAPI</span>
              <span className={cn("flex items-center gap-1 font-mono",
                backendOk === null ? "text-zinc-500" : backendOk ? "text-emerald-400" : "text-red-400"
              )}>
                <span className={cn("w-2 h-2 rounded-full", backendOk === null ? "bg-zinc-600 animate-pulse" : backendOk ? "bg-emerald-500" : "bg-red-500")} />
                {backendOk === null ? 'Checking...' : backendOk ? 'Running (:8000)' : 'Offline'}
              </span>
            </div>
            <div className="flex items-center justify-between text-xs bg-[#1f1f1d] rounded-lg px-3 py-2 border border-white/10">
              <span className="text-zinc-400">Appwrite</span>
              <span className="font-mono text-zinc-400">
                {appwriteConfigured ? 'Configured' : 'Disabled'}
              </span>
            </div>
          </div>
        </div>

        <div className="w-full h-px bg-white/10" />

        {/* Storage and document processing */}
        <div>
          <SectionTitle className="flex items-center gap-2">
            <Database className="w-4 h-4 text-emerald-400" /> Storage & Pipelines
          </SectionTitle>
          <div className="mt-2 space-y-2 text-xs">
            <div className="flex items-center justify-between bg-[#1f1f1d] rounded-lg px-3 py-2 border border-white/10">
              <span className="text-zinc-400 flex items-center gap-1.5">
                <Sparkles className="w-3 h-3 text-emerald-400" /> OCR
              </span>
              <span className="font-mono text-emerald-400 text-[11px]">Azure Document Intelligence</span>
            </div>
            <div className="flex items-center justify-between bg-[#1f1f1d] rounded-lg px-3 py-2 border border-white/10">
              <span className="text-zinc-400">Embeddings</span>
              <span className="font-mono text-emerald-400 text-[11px]">Azure · 3072d</span>
            </div>
            <div className="flex items-center justify-between bg-[#1f1f1d] rounded-lg px-3 py-2 border border-white/10">
              <span className="text-zinc-400">Vector store</span>
              <span className="font-mono text-emerald-400 text-[11px]">Qdrant (embedded)</span>
            </div>
            <p className="text-[10px] text-zinc-500 leading-snug px-1 pt-1">
              Handwritten / scanned PDFs use <code className="text-zinc-300">prebuilt-read</code> with <code className="text-zinc-300">ocrHighResolution</code> for higher recall. Re-process from the Document Library to switch a doc's OCR profile.
            </p>
          </div>
        </div>

        <div className="w-full h-px bg-white/10" />

        {/* Cost & usage dashboard — Phase E. Single load, refreshes every 30s.
            Covers OpenRouter LLM spend + Azure embed/OCR + budget editor. */}
        <CostSection />

        <div className="w-full h-px bg-white/10" />

        {/* Project-scoped durable memory */}
        <ProjectMemorySection />

        <div className="w-full h-px bg-white/10" />

        {/* Cross-session memories */}
        <MemoriesSection />

        <div className="w-full h-px bg-white/10" />

        {/* Appearance */}
        <div>
          <SectionTitle className="flex items-center gap-2">
            <Palette className="w-4 h-4" /> Appearance
          </SectionTitle>
          <div className="space-y-3 mt-3">
            <div className="flex items-center justify-between">
              <span className="text-sm text-zinc-300">Theme</span>
              <div className="flex bg-[#1f1f1d] border border-white/10 rounded-lg p-1">
                <button className="px-3 py-1 text-xs font-medium rounded-md bg-[#2a2a27] text-zinc-100 shadow-sm">Dark</button>
                <button className="px-3 py-1 text-xs font-medium rounded-md text-zinc-400 hover:text-zinc-200">Light</button>
              </div>
            </div>
          </div>
        </div>

        <div className="w-full h-px bg-white/10" />

        <div>
          <SectionTitle>Open source</SectionTitle>
          <p className="mt-2 text-xs text-zinc-400">
            Second Brain is available under the GNU AGPL v3.0 only, without warranty.
          </p>
          <a
            href="https://github.com/shadmanrahman1/Second_brain"
            target="_blank"
            rel="noreferrer"
            className="mt-2 inline-block text-xs text-emerald-400 underline underline-offset-4 hover:text-emerald-300"
          >
            Source code and license
          </a>
        </div>
      </div>
    </div>
  );
}
