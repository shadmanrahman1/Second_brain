import React, { useEffect, useMemo, useState } from 'react';
import {
  X, ChevronLeft, ChevronRight, ZoomIn, ZoomOut, FileText, AlertTriangle, BookOpen,
} from 'lucide-react';
import { useChatStore } from '../store';
import {
  documentPageImageUrl,
  getLocalDocumentDetail,
  listLocalDocuments,
  LocalDocumentDetail,
  LocalDocumentRecord,
} from '../../imports/api';
import { cn } from './UI';

export function DocumentViewerPanel() {
  const {
    isDocViewerOpen,
    viewerDocId,
    viewerPageIndex,
    viewerHighlightNormBbox,
    viewerHighlightLabel,
    activeProjectId,
    activeChatId,
    closeDocViewer,
    openDocViewer,
    setViewerPage,
  } = useChatStore();

  const [docs, setDocs] = useState<LocalDocumentRecord[]>([]);
  const [detail, setDetail] = useState<LocalDocumentDetail | null>(null);
  const [zoomed, setZoomed] = useState(false);
  const [loading, setLoading] = useState(false);

  const scopeId = activeProjectId || (activeChatId ? `chat:${activeChatId}` : undefined);

  useEffect(() => {
    if (!isDocViewerOpen) return;
    listLocalDocuments(scopeId)
      .then((list) => {
        if (list.length > 0) {
          setDocs(list);
        } else {
          listLocalDocuments().then(setDocs).catch(() => {});
        }
      })
      .catch(() => {});
  }, [isDocViewerOpen, scopeId]);

  useEffect(() => {
    if (!isDocViewerOpen || !viewerDocId) {
      setDetail(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    getLocalDocumentDetail(viewerDocId)
      .then((d) => {
        if (!cancelled) setDetail(d);
      })
      .catch(() => {
        if (!cancelled) setDetail(null);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [isDocViewerOpen, viewerDocId]);

  const currentPage = useMemo(() => {
    if (!detail?.pages) return null;
    return detail.pages.find((p) => p.page_index === viewerPageIndex) ?? null;
  }, [detail, viewerPageIndex]);

  if (!isDocViewerOpen) return null;

  const pageCount = detail?.page_count || 1;
  const printedLabel = currentPage?.page_label || String(viewerPageIndex);
  const hasLabelOffset = printedLabel !== String(viewerPageIndex);
  const hasHighlight =
    Array.isArray(viewerHighlightNormBbox) &&
    viewerHighlightNormBbox.length === 4 &&
    viewerHighlightNormBbox[2] > 0 &&
    viewerHighlightNormBbox[3] > 0;

  return (
    <aside
      data-testid="document-viewer-panel"
      className="fixed inset-y-0 right-0 z-50 w-full max-w-[480px] md:relative md:inset-auto md:z-auto md:max-w-none md:w-full h-full bg-[#121211] border-l border-white/10 text-zinc-200 flex flex-col min-w-0"
    >
      {/* Header */}
      <header className="px-3.5 py-2.5 border-b border-white/10 flex items-center justify-between gap-2 bg-[#161614] shrink-0">
        <div className="flex items-center gap-2 min-w-0">
          <FileText className="w-4 h-4 text-emerald-400 shrink-0" />
          <span className="text-xs font-semibold text-zinc-100 truncate">
            {detail?.filename || 'Document Viewer'}
          </span>
          {detail && (
            <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-emerald-500/15 border border-emerald-500/30 text-emerald-300 shrink-0">
              v{detail.version_num}
            </span>
          )}
        </div>
        <div className="flex items-center gap-1 shrink-0">
          <button
            type="button"
            onClick={() => setZoomed((z) => !z)}
            className="p-1.5 rounded-md text-zinc-400 hover:text-white hover:bg-white/10 transition-colors"
            title={zoomed ? 'Fit width' : 'Zoom 130%'}
          >
            {zoomed ? <ZoomOut className="w-3.5 h-3.5" /> : <ZoomIn className="w-3.5 h-3.5" />}
          </button>
          <button
            type="button"
            onClick={closeDocViewer}
            className="p-1.5 rounded-md text-zinc-400 hover:text-white hover:bg-white/10 transition-colors"
            title="Close Document Viewer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      </header>

      {/* Controls: Doc selector, TOC jump, Page navigation */}
      <div className="px-3 py-2 border-b border-white/10 space-y-2 bg-[#141413] shrink-0">
        {docs.length > 0 && (
          <div className="flex items-center gap-2">
            <select
              value={viewerDocId || ''}
              onChange={(e) => {
                const nextId = e.target.value;
                if (nextId) openDocViewer({ docId: nextId, pageIndex: 1 });
              }}
              className="flex-1 min-w-0 bg-[#1e1e1c] border border-white/10 rounded-md px-2 py-1 text-[11px] text-zinc-200 focus:outline-none"
            >
              {docs.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.filename} (v{d.version_num})
                </option>
              ))}
            </select>

            {detail?.toc && detail.toc.length > 0 && (
              <select
                value=""
                onChange={(e) => {
                  const pno = Number(e.target.value);
                  if (pno >= 1) setViewerPage(pno);
                }}
                className="max-w-[160px] bg-[#1e1e1c] border border-white/10 rounded-md px-2 py-1 text-[11px] text-zinc-300 focus:outline-none"
                title="Jump to chapter / heading"
              >
                <option value="">Jump to section…</option>
                {detail.toc.map((t, i) => (
                  <option key={`${t.page_index}-${i}`} value={t.page_index}>
                    {`${'· '.repeat(Math.max(0, t.level - 1))}${t.title} (p.${t.page_label || t.page_index})`}
                  </option>
                ))}
              </select>
            )}
          </div>
        )}

        <div className="flex items-center justify-between gap-2 text-[11px]">
          <div className="flex items-center gap-1">
            <button
              type="button"
              disabled={viewerPageIndex <= 1}
              onClick={() => setViewerPage(Math.max(1, viewerPageIndex - 1))}
              className="p-1 rounded bg-white/[0.04] border border-white/10 text-zinc-300 hover:bg-white/10 disabled:opacity-35"
              title="Previous page"
            >
              <ChevronLeft className="w-3.5 h-3.5" />
            </button>
            <span className="px-2 font-mono text-zinc-200" data-testid="viewer-page-indicator">
              PDF p.{viewerPageIndex} / {pageCount}
            </span>
            <button
              type="button"
              disabled={viewerPageIndex >= pageCount}
              onClick={() => setViewerPage(Math.min(pageCount, viewerPageIndex + 1))}
              className="p-1 rounded bg-white/[0.04] border border-white/10 text-zinc-300 hover:bg-white/10 disabled:opacity-35"
              title="Next page"
            >
              <ChevronRight className="w-3.5 h-3.5" />
            </button>
          </div>

          <div className="flex items-center gap-1.5 min-w-0">
            {hasLabelOffset && (
              <span
                className="px-1.5 py-0.5 rounded bg-sky-500/15 border border-sky-400/30 text-sky-200 font-mono text-[10px] shrink-0"
                data-testid="viewer-printed-label"
              >
                Printed p.{printedLabel}
              </span>
            )}
            {currentPage?.heading_path && (
              <span className="text-[10px] text-zinc-400 truncate max-w-[170px]" title={currentPage.heading_path}>
                <BookOpen className="w-3 h-3 inline mr-1 text-zinc-500" />
                {currentPage.heading_path}
              </span>
            )}
          </div>
        </div>
      </div>

      {/* Uncertainty warning banner */}
      {Boolean(currentPage?.is_uncertain) && (
        <div className="px-3 py-2 bg-amber-500/15 border-b border-amber-500/30 text-amber-200 text-[11px] flex items-center gap-2 shrink-0">
          <AlertTriangle className="w-3.5 h-3.5 shrink-0 text-amber-300" />
          <span>Low-confidence OCR / handwriting on this page — verify directly from original pixels below.</span>
        </div>
      )}

      {/* Original page render + bounding box highlight */}
      <div className="flex-1 overflow-auto p-3 bg-[#0c0c0b] custom-scrollbar">
        {!viewerDocId ? (
          <div className="h-full flex flex-col items-center justify-center text-center text-zinc-500 text-xs px-6">
            <FileText className="w-8 h-8 mb-2 opacity-40" />
            <p>Select a document or click any citation link to view the exact original page and highlighted region.</p>
          </div>
        ) : loading && !detail ? (
          <div className="text-xs text-zinc-500 p-4">Loading page…</div>
        ) : (
          <div className={cn('relative mx-auto bg-white rounded-lg overflow-hidden shadow-xl border border-white/15', zoomed ? 'w-[130%]' : 'w-full')}>
            <img
              src={documentPageImageUrl(viewerDocId, viewerPageIndex, zoomed ? 200 : 150)}
              alt={`${detail?.filename || 'Document'} page ${viewerPageIndex}`}
              className="w-full h-auto block select-none"
            />
            {hasHighlight && viewerHighlightNormBbox && (
              <div
                data-testid="viewer-region-highlight"
                style={{
                  left: `${viewerHighlightNormBbox[0] * 100}%`,
                  top: `${viewerHighlightNormBbox[1] * 100}%`,
                  width: `${viewerHighlightNormBbox[2] * 100}%`,
                  height: `${viewerHighlightNormBbox[3] * 100}%`,
                }}
                className="absolute border-2 border-emerald-400 bg-emerald-400/15 rounded shadow-[0_0_0_2px_rgba(16,185,129,0.25)] pointer-events-none"
              >
                <span className="absolute -top-5 left-0 px-1.5 py-0.5 rounded bg-emerald-600 text-white text-[9px] font-semibold whitespace-nowrap shadow">
                  {viewerHighlightLabel || 'Cited Source Region'}
                </span>
              </div>
            )}
          </div>
        )}
      </div>
    </aside>
  );
}
