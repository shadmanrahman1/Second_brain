import { useEffect, useMemo } from 'react';

/**
 * Cross-platform keyboard shortcut hook.
 *
 * Specs (e.g. ['cmd+k', 'ctrl+k']) are matched case-insensitively. `cmd` on
 * macOS maps to the Meta key; on Windows/Linux it maps to Ctrl, so a single
 * `['cmd+k']` binding works everywhere. Use `['ctrl+k']` explicitly if you
 * want Ctrl on macOS too.
 *
 * Handlers run unless the active element is a typing surface (input, textarea,
 * contenteditable) — except shortcuts marked `allowInInputs: true` (the Esc
 * key is the obvious one; closing things should work from anywhere).
 */

export type Shortcut = {
  keys: string[];
  handler: (e: KeyboardEvent) => void;
  allowInInputs?: boolean;
  description?: string; // for the in-app cheatsheet
};

const isMac =
  typeof navigator !== 'undefined' &&
  (navigator.platform.toLowerCase().includes('mac') ||
    navigator.userAgent.toLowerCase().includes('mac'));

function matchesKey(spec: string, e: KeyboardEvent): boolean {
  // Normalize: "Cmd+Shift+K" → ["cmd","shift","k"]
  const parts = spec
    .toLowerCase()
    .split('+')
    .map(p => p.trim())
    .filter(Boolean);

  const needsCtrl = parts.includes('ctrl');
  const needsMeta = parts.includes('meta');
  const needsCmd = parts.includes('cmd'); // cross-platform alias
  const needsShift = parts.includes('shift');
  const needsAlt = parts.includes('alt') || parts.includes('option');
  const target = parts.find(
    p => !['ctrl', 'meta', 'cmd', 'shift', 'alt', 'option'].includes(p),
  );
  if (!target) return false;

  const cmdActive = isMac ? e.metaKey : e.ctrlKey;

  // `cmd` allows either the platform-correct modifier
  if (needsCmd && !cmdActive) return false;
  if (!needsCmd && needsCtrl && !e.ctrlKey) return false;
  if (!needsCmd && needsMeta && !e.metaKey) return false;
  // If the spec does NOT request cmd/ctrl/meta, reject when any are held.
  // (Otherwise `k` would fire on Cmd+K too, conflicting with command palette.)
  if (!needsCmd && !needsCtrl && !needsMeta && (e.metaKey || e.ctrlKey)) return false;

  if (needsShift !== e.shiftKey) return false;
  if (needsAlt !== e.altKey) return false;

  const key = e.key.toLowerCase();
  // Map a few synonyms.
  const aliases: Record<string, string[]> = {
    esc: ['escape'],
    enter: ['enter', 'return'],
    space: [' '],
    slash: ['/'],
  };
  const candidates = aliases[target] ?? [target];
  return candidates.includes(key);
}

function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName.toLowerCase();
  if (tag === 'input' || tag === 'textarea' || tag === 'select') return true;
  if (target.isContentEditable) return true;
  return false;
}

export function useKeyboardShortcuts(shortcuts: Shortcut[]): void {
  // Memoize a stable copy so the effect doesn't re-bind on every render
  // when callers pass an inline array.
  const stable = useMemo(() => shortcuts, [JSON.stringify(shortcuts.map(s => s.keys))]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      for (const s of stable) {
        const matched = s.keys.some(k => matchesKey(k, e));
        if (!matched) continue;
        if (!s.allowInInputs && isTypingTarget(e.target)) continue;
        e.preventDefault();
        s.handler(e);
        return; // first match wins
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [stable, shortcuts]); // shortcuts dep keeps handlers fresh

  // Note: handlers' identity changes per-render, but their *behavior* stays
  // correct because each render re-runs the effect's cleanup→bind cycle.
}

export const platformModLabel = isMac ? '⌘' : 'Ctrl';
