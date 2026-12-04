import { useEffect, useMemo, useState } from 'react';
import { Download, X, FileText, FileSpreadsheet, Presentation, FileCode, FileType, FileJson, Braces, ChevronLeft, ChevronRight, Eye, Code as CodeIcon } from 'lucide-react';
import {
  ArtifactRecord,
  artifactDownloadUrl,
  getArtifact,
  listChatArtifacts,
} from '../../imports/api';
import { AssistantMarkdown } from './AssistantMarkdown';
import { CodeViewer } from './CodeViewer';
import { cn } from './UI';

interface Props {
  chatId: string;
  isOpen: boolean;
  initialArtifactId?: string | null;
  onClose: () => void;
}

const KIND_ICON: Record<string, React.ComponentType<{ className?: string }>> = {
  markdown: FileText,
  code: FileCode,
  html: FileCode,
  docx: FileType,
  pptx: Presentation,
  xlsx: FileSpreadsheet,
  pdf: FileType,
  json: FileJson,
  csv: FileSpreadsheet,
  yaml: Braces,
  xml: Braces,
  txt: FileText,
};

const KIND_LABEL: Record<string, string> = {
  markdown: 'Markdown',
  code: 'Code',
  html: 'HTML',
  docx: 'Word',
  pptx: 'PowerPoint',
  xlsx: 'Excel',
  pdf: 'PDF',
  json: 'JSON',
  csv: 'CSV',
  yaml: 'YAML',
  xml: 'XML',
  txt: 'Text',
};

/**
 * Side panel that lists all artifacts produced in the current chat and
 * renders a preview of the selected one. Inspired by Claude's artifact panel:
 * text artifacts render inline, office artifacts show a preview + download
 * button.
 */
export function ArtifactPanel({ chatId, isOpen, initialArtifactId, onClose }: Props) {
  const [artifacts, setArtifacts] = useState<ArtifactRecord[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(initialArtifactId ?? null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!isOpen || !chatId) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    listChatArtifacts(chatId)
      .then(items => {
        if (cancelled) return;
        setArtifacts(items);
        if (!selectedId && items.length > 0) {
          setSelectedId(items[0].id);
        }
      })
      .catch(err => {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : 'Failed to load artifacts');
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [chatId, isOpen]);

  useEffect(() => {
    if (initialArtifactId) setSelectedId(initialArtifactId);
  }, [initialArtifactId]);

  // Refresh a single artifact when selected — covers the case where the
  // chat stream just emitted an `artifact` event we haven't fetched yet.
  useEffect(() => {
    if (!selectedId || !isOpen) return;
    const already = artifacts.find(a => a.id === selectedId);
    if (already) return;
    getArtifact(selectedId)
      .then(record => setArtifacts(prev => [record, ...prev.filter(a => a.id !== record.id)]))
      .catch(() => {});
  }, [selectedId, isOpen, artifacts]);

  const selected = useMemo(
    () => artifacts.find(a => a.id === selectedId) ?? null,
    [artifacts, selectedId],
  );

  if (!isOpen) return null;

  return (
    <aside className="h-full w-full max-w-[520px] border-l border-white/10 bg-[#161616] text-zinc-100 flex flex-col shrink-0">
      <header className="h-14 border-b border-white/10 flex items-center justify-between px-4">
        <div className="flex items-center gap-2 min-w-0">
          <FileText className="w-4 h-4 text-emerald-400 shrink-0" />
          <span className="text-sm font-medium truncate">Artifacts</span>
          <span className="text-[11px] text-zinc-500 font-mono">{artifacts.length}</span>
        </div>
        <button
          onClick={onClose}
          className="p-1.5 rounded-md text-zinc-400 hover:text-white hover:bg-white/10 transition-colors"
          title="Close panel"
        >
          <X className="w-4 h-4" />
        </button>
      </header>

      <div className="flex-1 min-h-0 flex">
        {/* Artifact list */}
        <nav className="w-44 shrink-0 border-r border-white/10 overflow-y-auto custom-scrollbar">
          {loading && (
            <div className="p-3 text-[12px] text-zinc-500">Loading...</div>
          )}
          {error && (
            <div className="p-3 text-[12px] text-red-400">{error}</div>
          )}
          {!loading && !error && artifacts.length === 0 && (
            <div className="p-3 text-[12px] text-zinc-500">
              No artifacts yet. Ask the assistant to create one — e.g. "make a 5-slide deck on photosynthesis".
            </div>
          )}
          <ul className="py-1">
            {artifacts.map(a => {
              const Icon = KIND_ICON[a.kind] ?? FileText;
              return (
                <li key={a.id}>
                  <button
                    onClick={() => setSelectedId(a.id)}
                    className={cn(
                      'w-full text-left px-3 py-2 flex items-center gap-2 transition-colors',
                      selectedId === a.id
                        ? 'bg-emerald-500/10 border-l-2 border-emerald-400'
                        : 'border-l-2 border-transparent hover:bg-white/5',
                    )}
                  >
                    <Icon className="w-3.5 h-3.5 text-zinc-400 shrink-0" />
                    <div className="min-w-0">
                      <div className="text-[12px] font-medium text-zinc-100 truncate">{a.title}</div>
                      <div className="text-[10px] text-zinc-500 font-mono">
                        {KIND_LABEL[a.kind] ?? a.kind} · v{a.version}
                      </div>
                    </div>
                  </button>
                </li>
              );
            })}
          </ul>
        </nav>

        {/* Detail */}
        <section className="flex-1 min-w-0 flex flex-col">
          {selected ? (
            <>
              <div className="h-12 border-b border-white/10 flex items-center justify-between px-4 shrink-0">
                <div className="min-w-0">
                  <div className="text-[13px] font-medium truncate">{selected.title}</div>
                  <div className="text-[10px] text-zinc-500 font-mono">
                    {KIND_LABEL[selected.kind] ?? selected.kind} · v{selected.version}
                  </div>
                </div>
                <a
                  href={artifactDownloadUrl(selected.id)}
                  download
                  className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-[12px] bg-emerald-600/15 text-emerald-300 hover:bg-emerald-500/25 transition-colors border border-emerald-500/20"
                  title="Download"
                >
                  <Download className="w-3.5 h-3.5" />
                  Download
                </a>
              </div>
              <div className="flex-1 min-h-0 overflow-y-auto custom-scrollbar p-5">
                {renderPreview(selected)}
              </div>
            </>
          ) : (
            <div className="m-auto text-center text-zinc-500 text-[13px] p-6">
              <ChevronLeft className="w-4 h-4 inline-block opacity-50" />
              Select an artifact from the list
              <ChevronRight className="w-4 h-4 inline-block opacity-50" />
            </div>
          )}
        </section>
      </div>
    </aside>
  );
}

/** Inline Preview/Code tab strip — Claude-style. */
function PreviewTabs({ value, onChange }: { value: 'preview' | 'code'; onChange: (v: 'preview' | 'code') => void }) {
  return (
    <div className="flex items-center gap-1 mb-3 p-0.5 bg-white/[0.03] border border-white/10 rounded-lg w-fit">
      {([
        { id: 'preview', label: 'Preview', icon: Eye },
        { id: 'code', label: 'Source', icon: CodeIcon },
      ] as const).map(({ id, label, icon: Icon }) => (
        <button
          key={id}
          type="button"
          onClick={() => onChange(id)}
          className={cn(
            'inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-[11px] transition-colors',
            value === id
              ? 'bg-white/10 text-white'
              : 'text-zinc-400 hover:text-zinc-200',
          )}
        >
          <Icon className="w-3 h-3" />
          {label}
        </button>
      ))}
    </div>
  );
}

function MarkdownPreview({ a }: { a: ArtifactRecord }) {
  const [tab, setTab] = useState<'preview' | 'code'>('preview');
  const body = String((a.spec as { body?: string; markdown?: string }).body ?? (a.spec as { markdown?: string }).markdown ?? '');
  return (
    <>
      <PreviewTabs value={tab} onChange={setTab} />
      {tab === 'preview' ? (
        <div className="prose prose-invert max-w-none">
          <AssistantMarkdown content={body} />
        </div>
      ) : (
        <CodeViewer code={body} language="markdown" title={a.title} />
      )}
    </>
  );
}

function HtmlPreview({ a }: { a: ArtifactRecord }) {
  const [tab, setTab] = useState<'preview' | 'code'>('preview');
  const body = String((a.spec as { body?: string; html?: string }).body ?? (a.spec as { html?: string }).html ?? '');
  return (
    <>
      <PreviewTabs value={tab} onChange={setTab} />
      {tab === 'preview' ? (
        <iframe
          title={a.title}
          srcDoc={body}
          sandbox="allow-same-origin"
          className="w-full h-full min-h-[400px] bg-white rounded-lg border border-white/10"
        />
      ) : (
        <CodeViewer code={body} language="html" title={a.title} />
      )}
    </>
  );
}

function renderPreview(a: ArtifactRecord): React.ReactNode {
  if (a.kind === 'markdown') {
    return <MarkdownPreview a={a} />;
  }
  if (a.kind === 'code') {
    const body = String((a.spec as { body?: string; code?: string }).body ?? (a.spec as { code?: string }).code ?? '');
    const language = String((a.spec as { language?: string }).language ?? '').trim() || 'text';
    return <CodeViewer code={body} language={language} title={a.title} />;
  }
  if (a.kind === 'html') {
    return <HtmlPreview a={a} />;
  }
  if (a.kind === 'pptx') {
    const slides: Array<{ title?: string; bullets?: string[]; notes?: string }> =
      ((a.spec as { slides?: Array<{ title?: string; bullets?: string[]; notes?: string }> }).slides) ?? [];
    return (
      <div className="space-y-3">
        {slides.map((s, i) => (
          <div key={i} className="rounded-lg border border-white/10 bg-zinc-900/40 p-4">
            <div className="text-[11px] text-zinc-500 font-mono mb-2">Slide {i + 1}</div>
            <div className="text-[14px] font-medium text-zinc-100 mb-2">{s.title || '(no title)'}</div>
            {s.bullets && s.bullets.length > 0 && (
              <ul className="text-[13px] text-zinc-300 list-disc pl-5 space-y-1">
                {s.bullets.map((b, bi) => <li key={bi}>{b}</li>)}
              </ul>
            )}
            {s.notes && (
              <div className="text-[11px] text-zinc-500 italic mt-2 pt-2 border-t border-white/5">
                Notes: {s.notes}
              </div>
            )}
          </div>
        ))}
      </div>
    );
  }
  if (a.kind === 'xlsx') {
    const sheets: Array<{ name?: string; rows?: unknown[][] }> =
      ((a.spec as { sheets?: Array<{ name?: string; rows?: unknown[][] }> }).sheets) ?? [];
    return (
      <div className="space-y-4">
        {sheets.map((s, i) => (
          <div key={i}>
            <div className="text-[12px] font-medium text-zinc-300 mb-2">{s.name || `Sheet ${i + 1}`}</div>
            <div className="overflow-auto rounded-lg border border-white/10">
              <table className="text-[12px] w-full">
                <tbody>
                  {(s.rows ?? []).slice(0, 50).map((row, ri) => (
                    <tr key={ri} className="even:bg-white/[0.02]">
                      {(row ?? []).map((cell, ci) => (
                        <td key={ci} className="px-3 py-1.5 border-r border-white/5 text-zinc-300">
                          {String(cell ?? '')}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {(s.rows ?? []).length > 50 && (
              <div className="text-[10px] text-zinc-500 mt-1">Showing first 50 rows.</div>
            )}
          </div>
        ))}
      </div>
    );
  }
  if (a.kind === 'docx') {
    const sections: Array<{ heading?: string; paragraphs?: string[] }> =
      ((a.spec as { sections?: Array<{ heading?: string; paragraphs?: string[] }> }).sections) ?? [];
    return (
      <div className="space-y-4">
        {sections.map((s, i) => (
          <div key={i}>
            {s.heading && <h3 className="text-[15px] font-semibold text-zinc-100 mb-1">{s.heading}</h3>}
            {(s.paragraphs ?? []).map((p, pi) => (
              <p key={pi} className="text-[13px] text-zinc-300 leading-relaxed mb-2">{p}</p>
            ))}
          </div>
        ))}
        {sections.length === 0 && (
          <p className="text-[13px] text-zinc-400">{a.preview}</p>
        )}
      </div>
    );
  }
  if (a.kind === 'pdf') {
    return (
      <embed
        src={artifactDownloadUrl(a.id)}
        type="application/pdf"
        className="w-full h-full min-h-[500px] rounded-lg border border-white/10"
      />
    );
  }
  if (a.kind === 'json' || a.kind === 'yaml' || a.kind === 'xml' || a.kind === 'csv' || a.kind === 'txt') {
    // Pretty-print JSON via spec.data; serialize CSV via spec.headers+rows
    // when the model supplied structured fields; everything else uses spec.body.
    let body = '';
    if (a.kind === 'json' && 'data' in a.spec) {
      try {
        body = JSON.stringify(a.spec.data, null, 2);
      } catch {
        body = String((a.spec as { body?: unknown }).body ?? '');
      }
    } else if (a.kind === 'yaml' && 'data' in a.spec) {
      try {
        body = JSON.stringify(a.spec.data, null, 2);
      } catch {
        body = String((a.spec as { body?: unknown }).body ?? '');
      }
    } else if (a.kind === 'csv' && Array.isArray((a.spec as { rows?: unknown[] }).rows)) {
      const headers = ((a.spec as { headers?: unknown[] }).headers ?? []) as unknown[];
      const rows = ((a.spec as { rows?: unknown[][] }).rows ?? []) as unknown[][];
      const allRows: unknown[][] = headers.length ? [headers, ...rows] : rows;
      body = allRows
        .map(r => r.map(c => (c == null ? '' : String(c))).join(','))
        .join('\n');
    } else {
      body = String((a.spec as { body?: unknown }).body ?? a.preview);
    }
    return <CodeViewer code={body} language={a.kind} title={a.title} />;
  }
  return <p className="text-zinc-400 text-[13px]">{a.preview}</p>;
}
