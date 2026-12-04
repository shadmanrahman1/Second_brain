/**
 * OcrQualityPicker — small inline dropdown for selecting VLM rescue cascade mode.
 *
 * Used in:
 *   - RightPanels.tsx (Document Library upload zone)
 *   - ChatWindow.tsx  (paperclip popover, below "Upload PDFs" row)
 *
 * Props:
 *   value    — current OCRQualityMode
 *   onChange — called when user picks a different mode
 *   compact  — if true, shows icon + short label only (for the popover)
 */

import React from 'react';
// Two levels up — this file is at src/app/components/, api.ts is at src/imports/.
// (esbuild silently strips type-only imports, but tsc + any future runtime use
// of OCRQualityMode would break with the wrong path. Match the codebase pattern.)
import type { OCRQualityMode } from '../../imports/api';

interface OcrQualityPickerProps {
  value: OCRQualityMode;
  onChange: (mode: OCRQualityMode) => void;
  compact?: boolean;
}

interface ModeOption {
  value: OCRQualityMode;
  icon: string;
  label: string;
  description: string;
}

const OPTIONS: ModeOption[] = [
  {
    value: 'free_only',
    icon: '🆓',
    label: 'Free only',
    description: 'Azure + Gemma 4 — always free',
  },
  {
    value: 'standard',
    icon: '🚀',
    label: 'Standard',
    description: 'Adds Gemini Flash Lite for hard pages (~free)',
  },
  {
    value: 'frontier',
    icon: '✨',
    label: 'Frontier',
    description: 'Adds GPT-5-mini for best quality (tiny cost)',
  },
];

export function OcrQualityPicker({ value, onChange, compact = false }: OcrQualityPickerProps) {
  const selected = OPTIONS.find(o => o.value === value) ?? OPTIONS[1];

  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
      {!compact && (
        <span style={{ fontSize: 12, color: 'var(--text-secondary, #888)', whiteSpace: 'nowrap' }}>
          Quality:
        </span>
      )}
      <div style={{ position: 'relative' }}>
        <select
          id="ocr-quality-picker"
          value={value}
          onChange={e => onChange(e.target.value as OCRQualityMode)}
          title="OCR rescue quality mode — controls which AI models are used to read handwritten pages"
          style={{
            appearance: 'none',
            WebkitAppearance: 'none',
            background: 'var(--surface-2, rgba(255,255,255,0.06))',
            border: '1px solid var(--border, rgba(255,255,255,0.12))',
            borderRadius: 6,
            color: 'var(--text-primary, #e8e8e8)',
            cursor: 'pointer',
            fontSize: 12,
            fontFamily: 'inherit',
            padding: compact ? '3px 22px 3px 8px' : '4px 24px 4px 8px',
            outline: 'none',
            transition: 'border-color 0.15s',
          }}
          onMouseOver={e => (e.currentTarget.style.borderColor = 'var(--accent, #7c8df8)')}
          onMouseOut={e => (e.currentTarget.style.borderColor = 'var(--border, rgba(255,255,255,0.12))')}
        >
          {OPTIONS.map(opt => (
            <option key={opt.value} value={opt.value}>
              {opt.icon} {opt.label}
            </option>
          ))}
        </select>
        {/* Custom caret */}
        <span style={{
          pointerEvents: 'none',
          position: 'absolute',
          right: 6,
          top: '50%',
          transform: 'translateY(-50%)',
          fontSize: 9,
          color: 'var(--text-secondary, #888)',
        }}>▾</span>
      </div>
      {!compact && (
        <span style={{ fontSize: 11, color: 'var(--text-secondary, #888)', maxWidth: 180 }}>
          {selected.description}
        </span>
      )}
    </div>
  );
}
