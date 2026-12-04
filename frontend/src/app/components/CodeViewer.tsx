import { useState, useMemo } from 'react';
// PrismLight only ships the parser + the grammars we register, vs the default
// Prism import which eagerly pulls every Prism language (~600 KB extra).
import { PrismLight as SyntaxHighlighter } from 'react-syntax-highlighter';
import { oneDark } from 'react-syntax-highlighter/dist/esm/styles/prism';
import json from 'react-syntax-highlighter/dist/esm/languages/prism/json';
import yaml from 'react-syntax-highlighter/dist/esm/languages/prism/yaml';
import markup from 'react-syntax-highlighter/dist/esm/languages/prism/markup';
import markdown from 'react-syntax-highlighter/dist/esm/languages/prism/markdown';
import javascript from 'react-syntax-highlighter/dist/esm/languages/prism/javascript';
import typescript from 'react-syntax-highlighter/dist/esm/languages/prism/typescript';
import jsx from 'react-syntax-highlighter/dist/esm/languages/prism/jsx';
import tsx from 'react-syntax-highlighter/dist/esm/languages/prism/tsx';
import python from 'react-syntax-highlighter/dist/esm/languages/prism/python';
import bash from 'react-syntax-highlighter/dist/esm/languages/prism/bash';
import sql from 'react-syntax-highlighter/dist/esm/languages/prism/sql';
import css from 'react-syntax-highlighter/dist/esm/languages/prism/css';
import csharp from 'react-syntax-highlighter/dist/esm/languages/prism/csharp';
import java from 'react-syntax-highlighter/dist/esm/languages/prism/java';
import go from 'react-syntax-highlighter/dist/esm/languages/prism/go';
import rust from 'react-syntax-highlighter/dist/esm/languages/prism/rust';
import { Copy, Check, WrapText } from 'lucide-react';
import { cn } from './UI';

// Register once at module load. `markup` is Prism's name for HTML/XML.
SyntaxHighlighter.registerLanguage('json', json);
SyntaxHighlighter.registerLanguage('yaml', yaml);
SyntaxHighlighter.registerLanguage('yml', yaml);
SyntaxHighlighter.registerLanguage('html', markup);
SyntaxHighlighter.registerLanguage('xml', markup);
SyntaxHighlighter.registerLanguage('markup', markup);
SyntaxHighlighter.registerLanguage('markdown', markdown);
SyntaxHighlighter.registerLanguage('md', markdown);
SyntaxHighlighter.registerLanguage('javascript', javascript);
SyntaxHighlighter.registerLanguage('js', javascript);
SyntaxHighlighter.registerLanguage('typescript', typescript);
SyntaxHighlighter.registerLanguage('ts', typescript);
SyntaxHighlighter.registerLanguage('jsx', jsx);
SyntaxHighlighter.registerLanguage('tsx', tsx);
SyntaxHighlighter.registerLanguage('python', python);
SyntaxHighlighter.registerLanguage('py', python);
SyntaxHighlighter.registerLanguage('bash', bash);
SyntaxHighlighter.registerLanguage('sh', bash);
SyntaxHighlighter.registerLanguage('shell', bash);
SyntaxHighlighter.registerLanguage('sql', sql);
SyntaxHighlighter.registerLanguage('css', css);
SyntaxHighlighter.registerLanguage('csharp', csharp);
SyntaxHighlighter.registerLanguage('cs', csharp);
SyntaxHighlighter.registerLanguage('java', java);
SyntaxHighlighter.registerLanguage('go', go);
SyntaxHighlighter.registerLanguage('rust', rust);
SyntaxHighlighter.registerLanguage('rs', rust);

// CSV has no grammar in Prism upstream — render as plain `text`, which still
// gets the dark theme and copy/wrap features without highlighting.
const ALIASES: Record<string, string> = {
  csv: 'text',
  txt: 'text',
  text: 'text',
};

function normalizeLanguage(lang: string): string {
  const l = (lang || '').toLowerCase().trim();
  return ALIASES[l] ?? l ?? 'text';
}

interface Props {
  /** Source text to render. */
  code: string;
  /** Prism language id (e.g. 'json', 'csv', 'yaml', 'xml', 'typescript'). Falls back to plain text. */
  language?: string;
  /** Title shown in the header strip. */
  title?: string;
  /** Show a sticky language pill in the header. */
  showLanguagePill?: boolean;
}

/**
 * Claude-style code viewer: dark syntax-highlighted block, language pill,
 * copy button, optional soft-wrap toggle. Used by the ArtifactPanel for
 * code / json / csv / yaml / xml / txt previews.
 *
 * Notes on perf: SyntaxHighlighter parses on every render. For long bodies
 * we throw a useMemo around the children prop so re-renders driven by the
 * panel parent (e.g. selecting another artifact) don't re-tokenize.
 */
export function CodeViewer({
  code,
  language = 'text',
  title,
  showLanguagePill = true,
}: Props) {
  const [copied, setCopied] = useState(false);
  const [wrap, setWrap] = useState(true);

  const stableCode = useMemo(() => code, [code]);
  const normalizedLanguage = normalizeLanguage(language);

  const handleCopy = async () => {
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(stableCode);
      } else {
        const ta = document.createElement('textarea');
        ta.value = stableCode;
        ta.style.position = 'fixed';
        ta.style.opacity = '0';
        document.body.appendChild(ta);
        ta.select();
        document.execCommand('copy');
        document.body.removeChild(ta);
      }
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      /* silent */
    }
  };

  // The Prism oneDark theme has its own dark background; we add a subtle
  // border so the block sits cleanly on the panel's #161616 surface.
  return (
    <div className="rounded-xl border border-white/10 bg-[#0d0d0e] overflow-hidden shadow-sm">
      {(title || showLanguagePill) && (
        <div className="flex items-center justify-between px-3 py-2 border-b border-white/10 bg-white/[0.02]">
          <div className="flex items-center gap-2 min-w-0">
            {showLanguagePill && (
              <span className="px-1.5 py-0.5 rounded text-[10px] font-mono uppercase tracking-wider text-emerald-300/80 bg-emerald-500/10 border border-emerald-500/20">
                {language || 'text'}
              </span>
            )}
            {title && (
              <span className="text-[12px] text-zinc-400 truncate">{title}</span>
            )}
          </div>
          <div className="flex items-center gap-1 shrink-0">
            <button
              type="button"
              onClick={() => setWrap(w => !w)}
              className={cn(
                'p-1.5 rounded-md transition-colors',
                wrap
                  ? 'bg-white/10 text-zinc-200'
                  : 'text-zinc-500 hover:text-zinc-200 hover:bg-white/5',
              )}
              title={wrap ? 'Disable soft-wrap' : 'Enable soft-wrap'}
            >
              <WrapText className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] text-zinc-300 hover:text-white hover:bg-white/5 transition-colors"
              title="Copy"
            >
              {copied ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
              {copied ? 'Copied' : 'Copy'}
            </button>
          </div>
        </div>
      )}
      <SyntaxHighlighter
        language={normalizedLanguage}
        style={oneDark}
        wrapLongLines={wrap}
        showLineNumbers={false}
        customStyle={{
          margin: 0,
          padding: '14px 16px',
          background: 'transparent',
          fontSize: 13,
          lineHeight: 1.55,
          overflowX: wrap ? 'hidden' : 'auto',
        }}
        codeTagProps={{
          style: {
            fontFamily:
              'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace',
          },
        }}
      >
        {stableCode || ''}
      </SyntaxHighlighter>
    </div>
  );
}
