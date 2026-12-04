import React from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import { preprocessLatexForRendering } from '../../imports/preprocessLatex';

interface Props {
  content: string;
  isStreaming?: boolean;
  onCitationClick?: (docId: string, pageIndex: number) => void;
}

function parseCiteUri(href?: string): { docId: string; pageIndex: number } | null {
  if (!href || !href.startsWith('cite://')) return null;
  const rest = href.slice('cite://'.length);
  const parts = rest.split('/');
  if (parts.length < 2) return null;
  const docId = parts[0].trim();
  const pageIndex = Number(parts[1]);
  if (!docId || !Number.isFinite(pageIndex) || pageIndex < 1) return null;
  return { docId, pageIndex };
}

function AssistantMarkdownInner({ content, isStreaming, onCitationClick }: Props) {
  const body = `${preprocessLatexForRendering(content)}${isStreaming ? ' ▍' : ''}`;

  return (
    <ReactMarkdown
      remarkPlugins={[remarkGfm, remarkMath]}
      rehypePlugins={[[rehypeKatex, { strict: false, throwOnError: false }]]}
      className="tracking-[0.002em] [&_.katex-display]:my-3 [&_.katex-display]:overflow-x-auto [&_.katex-display]:overflow-y-hidden [&_.katex-display]:max-w-full"
      components={{
        h1: ({ children }) => (
          <h1 className="text-[1.36rem] sm:text-[1.48rem] font-semibold leading-[1.32] mt-2 mb-4 text-zinc-100">
            {children}
          </h1>
        ),
        h2: ({ children }) => (
          <h2 className="text-[1.2rem] sm:text-[1.28rem] font-semibold leading-[1.36] mt-3 mb-3 text-zinc-100">
            {children}
          </h2>
        ),
        h3: ({ children }) => (
          <h3 className="text-[1.06rem] sm:text-[1.12rem] font-semibold leading-[1.4] mt-3 mb-2 text-zinc-100">
            {children}
          </h3>
        ),
        p: ({ children }) => <p className="mb-3.5 last:mb-0 leading-[1.85]">{children}</p>,
        ul: ({ children }) => <ul className="list-disc pl-6 mb-3.5 space-y-1.5">{children}</ul>,
        ol: ({ children }) => <ol className="list-decimal pl-6 mb-3.5 space-y-1.5">{children}</ol>,
        li: ({ children }) => <li className="leading-[1.8]">{children}</li>,
        blockquote: ({ children }) => (
          <blockquote className="border-l-2 border-zinc-600 pl-4 text-zinc-200/90 my-3 leading-[1.8]">
            {children}
          </blockquote>
        ),
        hr: () => <hr className="border-zinc-700 my-3" />,
        table: ({ children }) => (
          <div className="my-3 overflow-x-auto rounded-xl border border-white/10 bg-zinc-900/35">
            <table className="w-full min-w-[560px] border-collapse text-left text-[14px] sm:text-[14.5px] leading-[1.7]">
              {children}
            </table>
          </div>
        ),
        thead: ({ children }) => <thead className="bg-white/[0.03]">{children}</thead>,
        tbody: ({ children }) => <tbody className="divide-y divide-white/10">{children}</tbody>,
        tr: ({ children }) => <tr className="align-top">{children}</tr>,
        th: ({ children }) => (
          <th className="px-4 py-3 font-semibold text-zinc-100 whitespace-nowrap">{children}</th>
        ),
        td: ({ children }) => <td className="px-4 py-3 text-zinc-200/95">{children}</td>,
        code: ({ className, children }) => {
          const text = String(children ?? '').replace(/\n$/, '');
          const isInlineCode = !className && !text.includes('\n');

          if (isInlineCode) {
            return (
              <code className="px-1.5 py-0.5 rounded bg-zinc-800 text-zinc-100 border border-white/10 text-[0.9em]">
                {text}
              </code>
            );
          }

          return (
            <code className="block p-4 rounded bg-zinc-900 border border-zinc-700 overflow-x-auto text-[14px] leading-7">
              {text}
            </code>
          );
        },
        pre: ({ children }) => <pre className="my-3">{children}</pre>,
        a: ({ href, children }) => {
          const cite = parseCiteUri(href);
          if (cite) {
            return (
              <button
                type="button"
                onClick={() => onCitationClick?.(cite.docId, cite.pageIndex)}
                className="inline-flex items-center gap-1 px-1.5 py-0.5 mx-0.5 rounded bg-emerald-500/15 border border-emerald-500/30 text-emerald-300 hover:bg-emerald-500/25 text-[12px] font-mono align-baseline transition-colors"
                title={`Open cited page ${cite.pageIndex}`}
              >
                {children}
              </button>
            );
          }
          return (
            <a href={href} target="_blank" rel="noreferrer" className="text-emerald-400 underline underline-offset-2">
              {children}
            </a>
          );
        },
      }}
    >
      {body}
    </ReactMarkdown>
  );
}

export const AssistantMarkdown = React.memo(
  AssistantMarkdownInner,
  (prev, next) =>
    prev.content === next.content &&
    prev.isStreaming === next.isStreaming &&
    prev.onCitationClick === next.onCitationClick,
);
