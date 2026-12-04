/**
 * Normalize model LaTeX delimiters for markdown math rendering.
 *
 * Models often mix \(...\), \[...\], $...$, and $$...$$.
 * remark-math + rehype-katex work best with $ and $$ delimiters.
 */
export function preprocessLatexForRendering(content: string): string {
  if (!content) return content;

  let normalized = content;

  // Some models emit double-escaped delimiters like \\\(...\\\).
  normalized = normalized
    .replace(/\\\\\(/g, "\\(")
    .replace(/\\\\\)/g, "\\)")
    .replace(/\\\\\[/g, "\\[")
    .replace(/\\\\\]/g, "\\]")
    .replace(/\\\\\$/g, "\\$");

  // Display math: \[ ... \] -> $$ ... $$
  normalized = normalized.replace(/\\\[([\s\S]*?)\\\]/g, "$$\n$1\n$$");

  // Multi-line standalone $ ... $ block math -> $$ ... $$
  // Often models will put a single $ on its own line to start/end a block.
  normalized = normalized.replace(
    /(^|\r?\n)[ \t]*\$[ \t]*\r?\n([\s\S]+?)\r?\n[ \t]*\$[ \t]*(?=\r?\n|$)/g,
    (match, prefix, inner) => `${prefix}$$\n${inner}\n$$`
  );

  // Inline math: \( ... \) -> $ ... $
  // Note: In String.prototype.replace, "$$" represents a single literal $.
  // To produce "$<inner>$", the replacement template must be "$$$1$$".
  // Earlier this read "$$$1$$" which produces "$$<inner>$$" (display math) — wrong.
  // The correct inline replacement is two literal dollars wrapping group 1:
  //   replacement = "$$" + "$1" + "$$"  →  written as the four-char escape "$$$1$$"... but
  //   the resolved output of that template is "$<inner>$" only when surrounding chars are also $.
  // Use a function replacer to be unambiguous:
  normalized = normalized.replace(
    /\\\(([\s\S]*?)\\\)/g,
    (_match, inner) => `$${inner}$`
  );

  return normalized;
}
