import { useEffect, useMemo, useState } from 'react';
import {
  Search, GraduationCap, Library, BrainCircuit, Wrench, Brain, FileText,
  ChevronDown, Loader2, Activity, DollarSign,
} from 'lucide-react';
import { useChatStore, Mode } from '../store';
import { listMemories, getBillingSummary, BillingSummary } from '../../imports/api';
import { cn } from './UI';
import { platformModLabel } from '../hooks/useKeyboardShortcuts';

/**
 * Top context strip — replaces the single isolated status badge in the chat
 * header with a compact left-to-right read of what's currently in effect:
 *
 *   [Mode pill]  ·  Model: claude-sonnet-4.5  ·  2 docs  ·  3 memories  ·  ● Ready
 *
 * Each segment is clickable: clicking "Model" opens the picker, clicking
 * "memories" opens settings, etc. This is the 2026 "context strip" pattern —
 * the goal is for the user to never wonder "wait, what's running right now?".
 */

type AssistantStatus = 'idle' | 'thinking' | 'responding';

interface Props {
  /** Active document IDs in scope (already deduped in caller). */
  activeDocumentIds: string[];
  /** Resolved model id (e.g. "claude-sonnet-4-5"). */
  selectedModel?: string;
  selectedModelLabel?: string;
  /** Open the model picker dropdown. */
  onOpenModelPicker?: () => void;
  /** Open the documents/PDF panel. */
  onOpenDocs?: () => void;
  /** Open the settings panel (where memories live). */
  onOpenSettings?: () => void;
  assistantStatus: AssistantStatus;
  isLoading: boolean;
  /** Token usage from the last `done` event, if available. */
  lastUsage?: { in: number; out: number };
}

const MODE_META: Record<Mode, { label: string; icon: React.ComponentType<{ className?: string }>; accent: string }> = {
  study: { label: 'Study', icon: GraduationCap, accent: 'text-emerald-300' },
  question_bank: { label: 'Q&A', icon: Library, accent: 'text-amber-300' },
  research: { label: 'Research', icon: Search, accent: 'text-sky-300' },
};

export function TopContextStrip({
  activeDocumentIds,
  selectedModel,
  selectedModelLabel,
  onOpenModelPicker,
  onOpenDocs,
  onOpenSettings,
  assistantStatus,
  isLoading,
  lastUsage,
}: Props) {
  const {
    mode,
    agentMode,
    user,
    sourceOnly,
    privacyMode,
    workerMode,
    isDocViewerOpen,
    viewerDocId,
    viewerPageIndex,
    openDocViewer,
    closeDocViewer,
  } = useChatStore();
  const modeMeta = MODE_META[mode];
  const ModeIcon = modeMeta.icon;

  // Live memory count for the badge. Updates when the settings panel saves
  // one (we listen for the open-settings broadcast as a coarse signal that
  // memories may have changed; cheap enough to refetch).
  const [memoryCount, setMemoryCount] = useState<number | null>(null);
  useEffect(() => {
    if (!user?.$id) return;
    let cancelled = false;
    const fetch = () => {
      listMemories()
        .then(items => { if (!cancelled) setMemoryCount(items.length); })
        .catch(() => {});
    };
    fetch();
    window.addEventListener('studymind:open-settings', fetch);
    const interval = window.setInterval(fetch, 30_000); // background refresh
    return () => {
      cancelled = true;
      window.removeEventListener('studymind:open-settings', fetch);
      window.clearInterval(interval);
    };
  }, [user?.$id]);

  // Cost pill — single billing/summary fetch every 60s. Cheap (one row scan
  // of cost_events) and lets the user see month-to-date spend without
  // opening Settings. Click → broadcast open-settings so the panel surfaces.
  const [billing, setBilling] = useState<BillingSummary | null>(null);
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
    return () => {
      cancelled = true;
      window.clearInterval(interval);
    };
  }, [user?.$id]);

  const billingPillTone = useMemo(() => {
    if (!billing) return 'neutral';
    if (billing.over_hard_ceiling) return 'red';
    if (billing.over_budget_openrouter || billing.over_budget_azure) return 'amber';
    if (billing.grand_percent_used >= 80) return 'amber';
    return 'neutral';
  }, [billing]);

  const shortModelLabel = useMemo(() => {
    const label = selectedModelLabel || selectedModel || 'Auto';
    return label.length > 28 ? label.slice(0, 26) + '…' : label;
  }, [selectedModel, selectedModelLabel]);

  /** Derive cost-tier badge purely from the model id — no API call needed. */
  const costTierBadge = useMemo(() => {
    const id = selectedModel || '';
    if (!id || id === 'Auto') return null;
    if (id.endsWith(':free')) return { icon: '🆓', title: 'Free model — no cost', className: 'text-emerald-400' };
    if (id.startsWith('moonshotai/') || id.startsWith('minimax/')) return { icon: '💎', title: 'Cheap paid model (~0.3–0.9 BDT/turn)', className: 'text-sky-400' };
    return { icon: '🔥', title: 'Premium model (~4–5 BDT/turn)', className: 'text-amber-400' };
  }, [selectedModel]);

  const statusText =
    assistantStatus === 'thinking' ? 'Thinking…' :
    assistantStatus === 'responding' ? 'Streaming…' :
    isLoading ? 'Working…' : 'Ready';

  const statusActive = assistantStatus !== 'idle' || isLoading;

  return (
    <div className="flex items-center gap-1.5 sm:gap-2 text-[12px] min-w-0 flex-1 overflow-hidden">
      {/* Mode pill — passive read (the segmented control in the composer is
          the input). Tinted by mode to give the whole header a personality. */}
      <span
        className={cn(
          'inline-flex items-center gap-1.5 px-2 py-1 rounded-md border bg-white/[0.03] shrink-0',
          'border-white/10',
        )}
      >
        <ModeIcon className={cn('w-3.5 h-3.5', modeMeta.accent)} strokeWidth={1.75} />
        <span className="text-zinc-200 font-medium">{modeMeta.label}</span>
      </span>

      <Separator />

      {/* Agent toggle indicator — read-only in the strip; toggle lives in
          composer + Cmd+J + palette. Greys out when off. */}
      <span
        className={cn(
          'hidden sm:inline-flex items-center gap-1.5 px-2 py-1 rounded-md text-[11px] shrink-0',
          agentMode
            ? 'text-emerald-300 bg-emerald-500/10 border border-emerald-500/20'
            : 'text-zinc-500 bg-white/[0.02] border border-white/10',
        )}
        title={`Agent mode ${agentMode ? 'ON' : 'OFF'} (${platformModLabel}+J to toggle)`}
      >
        <Wrench className="w-3 h-3" strokeWidth={2} />
        {agentMode ? 'Agent' : 'Agent off'}
      </span>

      {/* Model — clickable, opens the picker */}
      <button
        type="button"
        onClick={onOpenModelPicker}
        className="hidden md:inline-flex items-center gap-1 px-2 py-1 rounded-md text-zinc-300 hover:bg-white/5 transition-colors min-w-0 shrink"
        title="Change model"
      >
        <BrainCircuit className="w-3.5 h-3.5 text-emerald-300/80 shrink-0" strokeWidth={1.75} />
        <span className="font-mono text-[11px] truncate">{shortModelLabel}</span>
        {costTierBadge && (
          <span
            className={`text-[10px] shrink-0 ${costTierBadge.className}`}
            title={costTierBadge.title}
          >
            {costTierBadge.icon}
          </span>
        )}
        <ChevronDown className="w-3 h-3 text-zinc-500 shrink-0" />
      </button>

      {/* Docs in scope — only visible when there is at least one */}
      {activeDocumentIds.length > 0 && (
        <>
          <Separator />
          <button
            type="button"
            onClick={onOpenDocs}
            className="hidden sm:inline-flex items-center gap-1.5 px-2 py-1 rounded-md text-emerald-300 bg-emerald-500/10 border border-emerald-500/20 hover:bg-emerald-500/15 transition-colors shrink-0"
            title="Open documents panel"
          >
            <FileText className="w-3 h-3" />
            {activeDocumentIds.length} {activeDocumentIds.length === 1 ? 'doc' : 'docs'}
          </button>
        </>
      )}

      {/* Memories — only visible when there's at least one */}
      {memoryCount !== null && memoryCount > 0 && (
        <>
          <Separator className="hidden lg:inline" />
          <button
            type="button"
            onClick={onOpenSettings}
            className="hidden lg:inline-flex items-center gap-1.5 px-2 py-1 rounded-md text-violet-300 bg-violet-500/10 border border-violet-400/20 hover:bg-violet-500/15 transition-colors shrink-0"
            title={`${memoryCount} memories injected each turn — open to manage`}
          >
            <Brain className="w-3 h-3" />
            {memoryCount}
          </button>
        </>
      )}

      {/* Cost pill — month-to-date BDT spend. Color shifts amber at 80% of
          combined budget and red at the hard ceiling. Click = open Settings
          where the full dashboard lives. */}
      {billing && billing.grand_total_bdt > 0 && (
        <>
          <Separator className="hidden lg:inline" />
          <button
            type="button"
            onClick={onOpenSettings}
            className={cn(
              'hidden lg:inline-flex items-center gap-1.5 px-2 py-1 rounded-md border transition-colors shrink-0',
              billingPillTone === 'red'
                ? 'text-red-300 bg-red-500/15 border-red-500/30 hover:bg-red-500/20'
                : billingPillTone === 'amber'
                ? 'text-amber-300 bg-amber-500/10 border-amber-500/30 hover:bg-amber-500/15'
                : 'text-emerald-300 bg-emerald-500/10 border-emerald-500/20 hover:bg-emerald-500/15',
            )}
            title={`Month-to-date: ${billing.grand_total_bdt} / ${billing.grand_budget_bdt} BDT (${billing.grand_percent_used}%) — projected end-of-month ${billing.grand_projected_month_end_bdt} BDT`}
          >
            <DollarSign className="w-3 h-3" />
            {billing.grand_total_bdt} BDT
          </button>
        </>
      )}

      {/* Privacy + Source-Only + Worker badges */}
      <span
        className={cn(
          'hidden md:inline-flex items-center gap-1 px-2 py-1 rounded-md text-[10px] border shrink-0',
          privacyMode === 'local_only'
            ? 'text-emerald-300 bg-emerald-500/10 border-emerald-500/25'
            : 'text-sky-300 bg-sky-500/10 border-sky-500/25',
        )}
        title={`Privacy policy: ${privacyMode}`}
      >
        {privacyMode === 'local_only' ? 'Local-Only' : privacyMode === 'configured_external' ? 'External OK' : 'Local Default'}
      </span>

      {sourceOnly && (
        <span
          className="inline-flex items-center gap-1 px-2 py-1 rounded-md text-[10px] border text-amber-200 bg-amber-500/15 border-amber-500/30 shrink-0"
          title="Source-only study mode: web tools disabled"
        >
          Source-Only
        </span>
      )}

      {workerMode === 'opencode' && (
        <span className="hidden lg:inline-flex items-center gap-1 px-2 py-1 rounded-md text-[10px] border text-violet-200 bg-violet-500/15 border-violet-500/30 shrink-0">
          OpenCode
        </span>
      )}

      {/* Viewer toggle */}
      {activeDocumentIds.length > 0 && (
        <button
          type="button"
          onClick={() => {
            if (isDocViewerOpen) closeDocViewer();
            else openDocViewer({ docId: viewerDocId || activeDocumentIds[0], pageIndex: viewerPageIndex || 1 });
          }}
          className={cn(
            'hidden sm:inline-flex items-center gap-1 px-2 py-1 rounded-md text-[10px] border transition-colors shrink-0',
            isDocViewerOpen
              ? 'text-emerald-200 bg-emerald-500/20 border-emerald-500/35'
              : 'text-zinc-300 bg-white/[0.03] border-white/10 hover:bg-white/10',
          )}
          title="Toggle adjacent Document Viewer"
        >
          {isDocViewerOpen ? `Viewer p.${viewerPageIndex}` : 'Open Viewer'}
        </button>
      )}

      {/* Spacer pushes the live status to the right edge. */}
      <span className="flex-1" />

      {/* Token usage from the previous turn (purely informational) */}
      {lastUsage && (lastUsage.in > 0 || lastUsage.out > 0) && (
        <span className="hidden lg:inline-flex items-center gap-1 text-[10px] font-mono text-zinc-500 mr-1 shrink-0">
          ↑{lastUsage.in.toLocaleString()} ↓{lastUsage.out.toLocaleString()}
        </span>
      )}

      {/* Live status — animated dot + text. Sits at the right edge so the eye
          tracks left→right ending on what's happening RIGHT NOW. */}
      <span
        className={cn(
          'inline-flex items-center gap-1.5 px-2 py-1 rounded-md text-[11px] shrink-0',
          statusActive
            ? 'bg-emerald-500/10 border border-emerald-500/20 text-emerald-300'
            : 'bg-white/[0.03] border border-white/10 text-zinc-400',
        )}
      >
        {statusActive ? (
          <Loader2 className="w-3 h-3 animate-spin" strokeWidth={2.5} />
        ) : (
          <Activity className="w-3 h-3" strokeWidth={2.5} />
        )}
        {statusText}
      </span>
    </div>
  );
}

function Separator({ className }: { className?: string }) {
  return <span className={cn('hidden sm:inline w-px h-3 bg-white/10', className)} />;
}
