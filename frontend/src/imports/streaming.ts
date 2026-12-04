/**
 * SSE stream reader for the FastAPI streaming endpoints.
 */

export type CitationItem = {
  index: number;
  source_type?: 'document' | 'web' | 'memory';
  document_id: string;
  filename: string;
  version_num?: number;
  page_index: number;
  page_label?: string;
  heading_path?: string;
  kind?: string;
  caption?: string;
  bbox?: number[];
  norm_bbox?: number[];
  crop_url?: string;
  page_image_url?: string;
  is_uncertain?: boolean;
  excerpt?: string;
  url?: string;
};

export type EvidenceEvent = {
  type: 'evidence';
  citations: CitationItem[];
  source_only: boolean;
  privacy_mode: string;
  evidence_sufficient: boolean;
  insufficiency_reason?: string;
  retrieval_ms?: number;
  chapters_covered?: string[];
  input_modality?: string;
};

export type ToolCallEvent = {
  type: 'tool_call';
  id: string;
  name: string;
  args: Record<string, unknown>;
};

export type ToolResultEvent = {
  type: 'tool_result';
  id: string;
  name: string;
  ok: boolean;
  display: string;
  ms: number;
  preview: string;
};

export type ArtifactEvent = {
  type: 'artifact';
  id: string;
  kind:
    | 'markdown'
    | 'code'
    | 'html'
    | 'docx'
    | 'pptx'
    | 'xlsx'
    | 'pdf'
    | 'json'
    | 'csv'
    | 'yaml'
    | 'xml'
    | 'txt';
  title: string;
  download_url: string;
  version: number;
};

export type SkillActivatedEvent = {
  type: 'skill_activated';
  slug: string;
  name: string;
  description: string;
};

export type MemorySavedEvent = {
  type: 'memory_saved';
  id: string;
  content: string;
  was_update: boolean;
};

export type ChatTitleUpdatedEvent = {
  type: 'chat_title_updated';
  chat_id: string;
  title: string;
};

export type StreamEvent =
  | EvidenceEvent
  | { type: 'chunk'; content: string }
  | {
      type: 'done';
      model: string;
      steps?: number;
      usage?: { in: number; out: number };
      input_modality?: string;
      privacy_mode?: string;
      fallback_used?: boolean;
    }
  | { type: 'error'; message: string; ref?: string }
  | { type: 'status'; status: 'thinking' | 'responding' | 'tool_running'; message: string }
  | ToolCallEvent
  | ToolResultEvent
  | ArtifactEvent
  | SkillActivatedEvent
  | MemorySavedEvent
  | ChatTitleUpdatedEvent;

export async function* readStream(
  reader: ReadableStreamDefaultReader<Uint8Array>
): AsyncGenerator<StreamEvent> {
  const decoder = new TextDecoder();
  let buffer = '';

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });

      const parts = buffer.split('\n\n');
      buffer = parts.pop() ?? '';

      for (const part of parts) {
        const line = part.trim();
        if (!line.startsWith('data: ')) continue;

        try {
          const event = JSON.parse(line.slice(6)) as StreamEvent;
          yield event;
        } catch {
          // malformed JSON — skip
        }
      }
    }
  } catch (error) {
    if (
      (error instanceof DOMException && error.name === 'AbortError') ||
      (error instanceof Error && error.name === 'AbortError')
    ) {
      return;
    }
    yield { type: 'error', message: 'Network connection lost. Please retry.' };
  } finally {
    reader.releaseLock();
  }
}
