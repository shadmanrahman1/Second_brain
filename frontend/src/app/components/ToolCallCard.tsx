import { useState } from 'react';
import { ChevronDown, ChevronRight, Loader2, Check, AlertTriangle } from 'lucide-react';
import { cn } from './UI';

export interface ToolCallState {
  id: string;
  name: string;
  args: Record<string, unknown>;
  status: 'running' | 'ok' | 'error';
  display?: string;
  preview?: string;
  ms?: number;
}

/**
 * Claude-style collapsible card that renders one tool call cycle:
 *   "🔍 Searched the web · 1.2s · 5 results  ▾"
 * Expanding reveals the args and a short text preview of the result.
 */
export function ToolCallCard({ call }: { call: ToolCallState }) {
  const [open, setOpen] = useState(false);
  const Icon = call.status === 'running' ? Loader2 : call.status === 'ok' ? Check : AlertTriangle;
  const iconClass =
    call.status === 'running'
      ? 'text-emerald-400 animate-spin'
      : call.status === 'ok'
        ? 'text-emerald-400'
        : 'text-red-400';

  return (
    <div className="my-2 rounded-lg border border-white/10 bg-zinc-900/40 text-[12px]">
      <button
        type="button"
        onClick={() => setOpen(o => !o)}
        className="w-full px-3 py-2 flex items-center gap-2 text-left"
      >
        {open ? <ChevronDown className="w-3.5 h-3.5 text-zinc-500" /> : <ChevronRight className="w-3.5 h-3.5 text-zinc-500" />}
        <Icon className={cn('w-3.5 h-3.5', iconClass)} />
        <span className="text-zinc-300">
          {call.display ?? `${call.name}(...)`}
        </span>
        {typeof call.ms === 'number' && (
          <span className="ml-auto text-[10px] text-zinc-500 font-mono">{call.ms}ms</span>
        )}
      </button>
      {open && (
        <div className="px-3 pb-3 space-y-2">
          <div>
            <div className="text-[10px] uppercase tracking-wide text-zinc-500 mb-1">Arguments</div>
            <pre className="text-[11px] leading-snug bg-zinc-950 border border-white/5 rounded p-2 overflow-x-auto text-zinc-300">
              {JSON.stringify(call.args, null, 2)}
            </pre>
          </div>
          {call.preview && (
            <div>
              <div className="text-[10px] uppercase tracking-wide text-zinc-500 mb-1">Result preview</div>
              <pre className="text-[11px] leading-snug bg-zinc-950 border border-white/5 rounded p-2 overflow-x-auto text-zinc-300 whitespace-pre-wrap">
                {call.preview}
              </pre>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
