/**
 * API client for the StudyMind / Second Brain FastAPI backend.
 * Base URL: http://127.0.0.1:8000 (dev) — set VITE_API_URL in prod.
 */

import type { CitationItem } from './streaming';

export const API_BASE = import.meta.env.VITE_API_URL ?? 'http://127.0.0.1:8000';
const BASE = API_BASE;

let _sessionJwt: string | null = null;
let _localUserId: string | null = null;

export function setSessionJwt(jwt: string | null): void {
  _sessionJwt = jwt && jwt.trim() ? jwt.trim() : null;
}
export function getSessionJwt(): string | null {
  return _sessionJwt;
}

export function setLocalUserId(userId: string | null): void {
  _localUserId = userId && userId.trim() ? userId.trim() : null;
}
export function getLocalUserId(): string | null {
  return _localUserId;
}

function authHeaders(extra?: HeadersInit): HeadersInit {
  const headers: Record<string, string> = { ...(extra as Record<string, string>) };
  if (_sessionJwt) headers['X-Appwrite-JWT'] = _sessionJwt;
  if (_localUserId) headers['X-Local-User'] = _localUserId;
  return headers;
}

async function readErrorMessage(res: Response, fallback: string): Promise<string> {
  try {
    const data = await res.json();
    if (typeof data?.detail === 'string' && data.detail.trim()) return data.detail;
    if (typeof data?.message === 'string' && data.message.trim()) return data.message;
  } catch {
    // ignore json parse failure
  }
  return `${fallback}: ${res.status}`;
}

export type Mode = 'study' | 'question_bank' | 'research';
export type PDFProcessingProfile = 'auto' | 'text' | 'scanned' | 'handwritten' | 'visual';
export type OCRQualityMode = 'free_only' | 'standard' | 'frontier' | 'azure_only';
export type StudyResponseProfile = 'auto' | 'quick' | 'deep' | 'exam' | 'visual';
export type PrivacyMode = 'local_only' | 'local_default' | 'configured_external';
export type WorkerMode = 'direct' | 'agent' | 'opencode';

// ── Chat ──────────────────────────────────────────────────────────────────────

export interface ChatMessage {
  role: 'user' | 'assistant';
  content: string;
  model?: string;
  citations?: CitationItem[];
}

export interface ChatModel {
  id: string;
  label: string;
  provider: string;
  supports_chat: boolean;
  supports_vision?: boolean;
  recommended_for?: string;
  recommended_modes?: string[];
}

export interface ChatDeleteResponse {
  chat_id: string;
  messages_deleted: number;
  chat_deleted: boolean;
  status: 'deleted';
}

export interface ProjectDeleteResponse {
  project_id: string;
  chats_deleted: number;
  messages_deleted: number;
  documents_deleted: number;
  project_deleted: boolean;
  status: 'deleted';
}

export async function getChatHistory(chatId: string): Promise<ChatMessage[]> {
  const res = await fetch(`${BASE}/chat/${chatId}/history`, { headers: authHeaders() });
  if (!res.ok) throw new Error(`History fetch failed: ${res.status}`);
  const data = await res.json();
  return data.messages ?? [];
}

export async function getChatModels(): Promise<ChatModel[]> {
  const res = await fetch(`${BASE}/chat/models`);
  if (!res.ok) throw new Error(`Models fetch failed: ${res.status}`);
  const data = await res.json();
  return data.models ?? [];
}

export interface GroupedModel {
  id: string;
  label: string;
  cost_hint: string;
  cost_per_turn_est: string;
  requires_confirm: boolean;
  is_default: boolean;
  supports_vision?: boolean;
}

export interface ModelGroup {
  group: 'free' | 'cheap_paid' | 'premium';
  label: string;
  models: GroupedModel[];
}

export interface GroupedModelsResponse {
  groups: ModelGroup[];
  default_model: string;
}

export async function getGroupedModels(): Promise<GroupedModelsResponse> {
  const res = await fetch(`${BASE}/chat/models/grouped`);
  if (!res.ok) throw new Error(`Grouped models fetch failed: ${res.status}`);
  return res.json();
}

export async function deleteChat(chatId: string): Promise<ChatDeleteResponse> {
  const res = await fetch(`${BASE}/chat/${chatId}`, {
    method: 'DELETE',
    headers: authHeaders(),
  });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'Chat delete failed'));
  return res.json();
}

export async function deleteProject(projectId: string): Promise<ProjectDeleteResponse> {
  const res = await fetch(`${BASE}/project/delete`, {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ project_id: projectId }),
  });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'Project delete failed'));
  return res.json();
}

export function sendMessage(params: {
  chatId: string;
  userMessage: string;
  mode: Mode;
  projectId?: string;
  documentId?: string;
  documentIds?: string[];
  activePageIndex?: number;
  model?: string;
  imageDataUrl?: string;
  imageDataUrls?: string[];
  responseProfile?: StudyResponseProfile;
  agent?: boolean;
  autoExtractMemories?: boolean;
  sourceOnly?: boolean;
  privacyMode?: PrivacyMode;
  workerMode?: WorkerMode;
}): ReadableStreamDefaultReader<Uint8Array> {
  const controller = new AbortController();
  const endpoint = params.agent ? '/chat/agent/send' : '/chat/send';

  const requestInit: RequestInit = {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({
      chat_id: params.chatId,
      user_message: params.userMessage,
      mode: params.mode,
      project_id: params.projectId ?? null,
      document_id: params.documentId ?? null,
      document_ids: params.documentIds ?? null,
      active_page_index: params.activePageIndex ?? null,
      model: params.model ?? null,
      image_data_url: params.imageDataUrl ?? null,
      image_data_urls: params.imageDataUrls ?? null,
      response_profile: params.responseProfile ?? 'auto',
      auto_extract_memories: params.autoExtractMemories ?? null,
      source_only: params.sourceOnly ?? false,
      privacy_mode: params.privacyMode ?? 'local_default',
      worker_mode: params.workerMode ?? 'agent',
    }),
    signal: controller.signal,
  };

  const fetchWithRetry = async (): Promise<Response> => {
    for (let attempt = 0; attempt < 2; attempt += 1) {
      try {
        const res = await fetch(`${BASE}${endpoint}`, requestInit);
        if (!res.ok) {
          if (attempt === 0 && res.status >= 500) continue;
          throw new Error(`HTTP ${res.status}`);
        }
        return res;
      } catch (err) {
        if (controller.signal.aborted) throw err;
        if (attempt === 0) {
          await new Promise(resolve => window.setTimeout(resolve, 350));
          continue;
        }
        throw err;
      }
    }
    throw new Error('Network request failed');
  };

  const stream = new ReadableStream<Uint8Array>({
    async start(ctrl) {
      try {
        const res = await fetchWithRetry();
        if (!res.body) {
          ctrl.error(new Error('Empty response body'));
          return;
        }
        const reader = res.body.getReader();
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          ctrl.enqueue(value);
        }
        ctrl.close();
      } catch (e) {
        ctrl.error(e);
      }
    },
    cancel() { controller.abort(); },
  });

  return stream.getReader();
}

// ── Local-First Projects & Chats ─────────────────────────────────────────────

export interface LocalProjectRecord {
  id: string;
  user_id: string;
  name: string;
  privacy_mode: PrivacyMode;
  allow_external_providers: boolean;
  created_at: string;
  updated_at: string;
}

export interface LocalChatRecord {
  id: string;
  project_id: string;
  user_id: string;
  title: string;
  model_used: string;
  created_at: string;
  updated_at: string;
}

export async function listLocalProjects(): Promise<LocalProjectRecord[]> {
  const res = await fetch(`${BASE}/project/list`, { headers: authHeaders() });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'Projects list failed'));
  return res.json();
}

export async function createLocalProject(name: string): Promise<LocalProjectRecord> {
  const res = await fetch(`${BASE}/project/create`, {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ name }),
  });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'Project create failed'));
  return res.json();
}

export async function renameLocalProject(projectId: string, name: string): Promise<LocalProjectRecord> {
  const res = await fetch(`${BASE}/project/rename`, {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ project_id: projectId, name }),
  });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'Project rename failed'));
  return res.json();
}

export async function updateProjectSettings(
  projectId: string,
  opts: { privacy_mode?: PrivacyMode; allow_external_providers?: boolean }
) {
  const res = await fetch(`${BASE}/project/${encodeURIComponent(projectId)}/settings`, {
    method: 'PUT',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify(opts),
  });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'Project settings update failed'));
  return res.json();
}

export function exportProjectUrl(projectId: string): string {
  return `${BASE}/project/${encodeURIComponent(projectId)}/export`;
}

export async function listLocalChats(projectId?: string): Promise<LocalChatRecord[]> {
  const url = projectId
    ? `${BASE}/project/chats?project_id=${encodeURIComponent(projectId)}`
    : `${BASE}/project/chats`;
  const res = await fetch(url, { headers: authHeaders() });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'Chats list failed'));
  return res.json();
}

export async function createLocalChat(opts: {
  project_id?: string;
  title?: string;
  model_used?: string;
}): Promise<LocalChatRecord> {
  const res = await fetch(`${BASE}/project/chats/create`, {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify(opts),
  });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'Chat create failed'));
  return res.json();
}

export async function updateLocalChat(
  chatId: string,
  opts: { title?: string; project_id?: string }
): Promise<LocalChatRecord> {
  const res = await fetch(`${BASE}/project/chats/${encodeURIComponent(chatId)}`, {
    method: 'PATCH',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify(opts),
  });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'Chat update failed'));
  return res.json();
}

// ── Local Documents & Reader ─────────────────────────────────────────────────

export interface LocalDocumentRecord {
  id: string;
  stable_doc_id: string;
  version_num: number;
  supersedes_doc_id?: string | null;
  project_id: string;
  filename: string;
  content_hash: string;
  byte_size: number;
  page_count: number;
  chunk_count: number;
  figure_count: number;
  status: 'pending' | 'processing' | 'ready' | 'error';
  progress_current: number;
  progress_total: number;
  error_message?: string;
  processing_profile: PDFProcessingProfile;
  quality_mode: OCRQualityMode;
  privacy_mode: PrivacyMode;
}

export interface DocumentPageSummary {
  document_id: string;
  page_index: number;
  page_label: string;
  width: number;
  height: number;
  ocr_source: string;
  ocr_confidence: number;
  is_uncertain: number | boolean;
  heading_path: string;
  has_figures: number | boolean;
  has_equations: number | boolean;
}

export interface DocumentTocEntry {
  level: number;
  title: string;
  page_index: number;
  page_label: string;
}

export interface LocalDocumentDetail extends LocalDocumentRecord {
  pages: DocumentPageSummary[];
  toc: DocumentTocEntry[];
}

export async function uploadLocalDocument(params: {
  file: File;
  projectId: string;
  processingProfile?: PDFProcessingProfile;
  qualityMode?: OCRQualityMode;
  privacyMode?: PrivacyMode;
  supersedesDocId?: string;
}): Promise<{ document: LocalDocumentRecord; deduplicated: boolean }> {
  const fd = new FormData();
  fd.append('file', params.file);
  fd.append('project_id', params.projectId);
  fd.append('processing_profile', params.processingProfile ?? 'auto');
  fd.append('quality_mode', params.qualityMode ?? 'standard');
  fd.append('privacy_mode', params.privacyMode ?? 'local_default');
  if (params.supersedesDocId) fd.append('supersedes_doc_id', params.supersedesDocId);

  const res = await fetch(`${BASE}/pdf/upload`, {
    method: 'POST',
    headers: authHeaders(),
    body: fd,
  });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'Document upload failed'));
  return res.json();
}

export async function listLocalDocuments(projectId?: string): Promise<LocalDocumentRecord[]> {
  const url = projectId
    ? `${BASE}/pdf/documents?project_id=${encodeURIComponent(projectId)}`
    : `${BASE}/pdf/documents`;
  const res = await fetch(url, { headers: authHeaders() });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'Document list failed'));
  const data = await res.json();
  return data.documents ?? [];
}

export async function getLocalDocumentDetail(documentId: string): Promise<LocalDocumentDetail> {
  const res = await fetch(`${BASE}/pdf/documents/${encodeURIComponent(documentId)}`, {
    headers: authHeaders(),
  });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'Document detail failed'));
  return res.json();
}

export async function retryLocalDocument(documentId: string) {
  const res = await fetch(`${BASE}/pdf/documents/${encodeURIComponent(documentId)}/retry`, {
    method: 'POST',
    headers: authHeaders(),
  });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'Retry failed'));
  return res.json();
}

export function documentPageImageUrl(documentId: string, pageIndex: number, dpi = 150): string {
  return `${BASE}/pdf/documents/${encodeURIComponent(documentId)}/page/${pageIndex}/image?dpi=${dpi}`;
}

export function documentCropImageUrl(documentId: string, pageIndex: number, bbox: number[], dpi = 180): string {
  return `${BASE}/pdf/documents/${encodeURIComponent(documentId)}/crop?page=${pageIndex}&bbox=${bbox.join(',')}&dpi=${dpi}`;
}

// ── Project Memory (Lineage & Temporal) ──────────────────────────────────────

export type ProjectMemoryKind = 'decision' | 'preference' | 'fact' | 'open_question';
export type ProjectMemoryStatus = 'provisional' | 'accepted' | 'superseded' | 'retracted' | 'open' | 'resolved';

export interface ProjectMemoryRecord {
  id: string;
  project_id: string;
  user_id: string;
  kind: ProjectMemoryKind;
  status: ProjectMemoryStatus;
  title: string;
  content: string;
  origin: 'user_confirmed' | 'assistant_suggestion' | 'manual_ui';
  source_ref: Record<string, unknown>;
  recorded_at: string;
  effective_at: string;
  supersedes_id?: string | null;
  superseded_by_id?: string | null;
}

export async function listProjectMemories(params: {
  projectId: string;
  mode?: 'current' | 'as_of' | 'history';
  asOf?: string;
  q?: string;
}): Promise<ProjectMemoryRecord[]> {
  const qs = new URLSearchParams({
    project_id: params.projectId,
    mode: params.mode ?? 'current',
  });
  if (params.asOf) qs.set('as_of', params.asOf);
  if (params.q) qs.set('q', params.q);
  const res = await fetch(`${BASE}/project-memory?${qs.toString()}`, { headers: authHeaders() });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'Project memory fetch failed'));
  const data = await res.json();
  return data.records ?? [];
}

export async function createProjectMemory(params: {
  project_id: string;
  kind: ProjectMemoryKind;
  status: ProjectMemoryStatus;
  title: string;
  content: string;
  origin?: 'user_confirmed' | 'assistant_suggestion' | 'manual_ui';
  source_ref?: Record<string, unknown>;
  effective_at?: string;
}): Promise<ProjectMemoryRecord> {
  const res = await fetch(`${BASE}/project-memory`, {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ ...params, origin: params.origin ?? 'manual_ui' }),
  });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'Project memory create failed'));
  return res.json();
}

export async function supersedeProjectMemory(
  memoryId: string,
  params: {
    project_id: string;
    kind: ProjectMemoryKind;
    status: ProjectMemoryStatus;
    title: string;
    content: string;
    source_ref?: Record<string, unknown>;
    effective_at?: string;
  }
): Promise<ProjectMemoryRecord> {
  const res = await fetch(`${BASE}/project-memory/${encodeURIComponent(memoryId)}/supersede`, {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ ...params, origin: 'manual_ui' }),
  });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'Project memory supersede failed'));
  return res.json();
}

export async function deleteProjectMemory(memoryId: string, projectId: string): Promise<void> {
  const res = await fetch(
    `${BASE}/project-memory/${encodeURIComponent(memoryId)}?project_id=${encodeURIComponent(projectId)}`,
    { method: 'DELETE', headers: authHeaders() }
  );
  if (!res.ok) throw new Error(await readErrorMessage(res, 'Project memory delete failed'));
}

// ── Artifacts ─────────────────────────────────────────────────────────────

export type ArtifactKind =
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

export interface ArtifactRecord {
  id: string;
  chat_id: string;
  user_id: string | null;
  kind: ArtifactKind;
  title: string;
  version: number;
  spec: Record<string, unknown>;
  preview: string;
  download_url: string;
  file_path: string;
  created_at: string;
  updated_at: string;
}

export async function listChatArtifacts(chatId: string): Promise<ArtifactRecord[]> {
  const res = await fetch(`${BASE}/artifacts/by-chat/${encodeURIComponent(chatId)}`, {
    headers: authHeaders(),
  });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'Artifacts list failed'));
  const data = await res.json();
  return data.artifacts ?? [];
}

export async function getArtifact(artifactId: string): Promise<ArtifactRecord> {
  const res = await fetch(`${BASE}/artifacts/${encodeURIComponent(artifactId)}`, {
    headers: authHeaders(),
  });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'Artifact fetch failed'));
  return res.json();
}

export function artifactDownloadUrl(artifactId: string): string {
  return `${BASE}/artifacts/${encodeURIComponent(artifactId)}/download`;
}

export async function deleteArtifact(artifactId: string): Promise<void> {
  const res = await fetch(`${BASE}/artifacts/${encodeURIComponent(artifactId)}`, {
    method: 'DELETE',
    headers: authHeaders(),
  });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'Artifact delete failed'));
}

// ── Skills ────────────────────────────────────────────────────────────────

export interface SkillSummary {
  slug: string;
  name: string;
  description: string;
  triggers: string[];
  tools_required: string[];
  default_model?: string | null;
}

export async function listSkills(): Promise<SkillSummary[]> {
  const res = await fetch(`${BASE}/skills`, { headers: authHeaders() });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'Skills list failed'));
  const data = await res.json();
  return data.skills ?? [];
}

export async function reloadSkills(): Promise<number> {
  const res = await fetch(`${BASE}/skills/reload`, {
    method: 'POST',
    headers: authHeaders(),
  });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'Skills reload failed'));
  const data = await res.json();
  return data.loaded ?? 0;
}

// ── Legacy User Memories ──────────────────────────────────────────────────

export interface MemoryRecord {
  id: string;
  user_id: string;
  content: string;
  tags: string;
  created_at: string;
  updated_at: string;
}

export async function listMemories(): Promise<MemoryRecord[]> {
  const res = await fetch(`${BASE}/memories`, { headers: authHeaders() });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'Memories list failed'));
  const data = await res.json();
  return data.memories ?? [];
}

export async function createMemory(content: string, tags: string = ''): Promise<MemoryRecord> {
  const res = await fetch(`${BASE}/memories`, {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ content, tags }),
  });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'Memory create failed'));
  return res.json();
}

export async function updateMemory(id: string, content: string, tags: string = ''): Promise<MemoryRecord> {
  const res = await fetch(`${BASE}/memories/${encodeURIComponent(id)}`, {
    method: 'PATCH',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ content, tags }),
  });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'Memory update failed'));
  return res.json();
}

export async function deleteMemory(id: string): Promise<void> {
  const res = await fetch(`${BASE}/memories/${encodeURIComponent(id)}`, {
    method: 'DELETE',
    headers: authHeaders(),
  });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'Memory delete failed'));
}

// ── PDF (Legacy Appwrite helpers kept for compatibility) ─────────────────────

export async function triggerPdfProcessing(
  documentId: string,
  storageFileId: string,
  processingProfile: PDFProcessingProfile = 'auto',
  qualityMode: OCRQualityMode = 'standard'
) {
  const res = await fetch(`${BASE}/pdf/process`, {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({
      document_id: documentId,
      storage_file_id: storageFileId,
      processing_profile: processingProfile,
      quality_mode: qualityMode,
    }),
  });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'PDF process failed'));
  return res.json();
}

export async function deletePdfDocument(documentId: string, storageFileId?: string | null) {
  const res = await fetch(`${BASE}/pdf/delete`, {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ document_id: documentId, storage_file_id: storageFileId ?? null }),
  });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'PDF delete failed'));
  return res.json();
}

export async function reprocessPdfDocument(
  documentId: string,
  processingProfile: PDFProcessingProfile,
  qualityMode: OCRQualityMode = 'standard'
) {
  const res = await fetch(`${BASE}/pdf/reprocess`, {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({
      document_id: documentId,
      processing_profile: processingProfile,
      quality_mode: qualityMode,
    }),
  });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'PDF reprocess failed'));
  return res.json();
}

// ── Research ──────────────────────────────────────────────────────────────────

export async function runResearch(query: string, chatId: string) {
  const res = await fetch(`${BASE}/research/search`, {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ query, chat_id: chatId, mode: 'research' }),
  });
  if (!res.ok) throw new Error(`Research failed: ${res.status}`);
  return res.json();
}

// ── Billing / Cost Dashboard ─────────────────────────────────────────────────

export interface BillingOpenRouterSection {
  spent_usd: number;
  spent_bdt: number;
  budget_bdt: number;
  percent_used: number;
  projected_month_end_bdt: number;
  free_calls: number;
  paid_calls: number;
}

export interface BillingAzureSection {
  embed_spent_usd: number;
  embed_spent_bdt: number;
  docint_spent_usd: number;
  docint_spent_bdt: number;
  docint_free_pages_used: number;
  docint_free_pages_total: number;
  total_spent_usd: number;
  total_spent_bdt: number;
  budget_bdt: number;
  percent_used: number;
  projected_month_end_bdt: number;
}

export interface BillingFreeServicesSection {
  tavily_calls: number;
  tavily_free_remaining: number;
  brave_calls: number;
}

export interface BillingSummary {
  month: string;
  now: string;
  day_of_month: number;
  days_in_month: number;
  openrouter: BillingOpenRouterSection;
  azure: BillingAzureSection;
  free_services: BillingFreeServicesSection;
  grand_total_usd: number;
  grand_total_bdt: number;
  grand_budget_bdt: number;
  grand_percent_used: number;
  grand_projected_month_end_bdt: number;
  over_budget_openrouter: boolean;
  over_budget_azure: boolean;
  over_hard_ceiling: boolean;
}

export interface BillingBudget {
  month_yyyy_mm: string;
  budget_bdt_openrouter: number;
  budget_bdt_azure: number;
  budget_bdt_total: number;
}

export interface BillingByModelEntry {
  model_or_service: string;
  provider: 'openrouter' | 'azure_embed' | 'azure_docint' | 'tavily' | 'brave';
  spent_usd: number;
  spent_bdt: number;
  calls: number;
}

export interface BillingByConversationEntry {
  conversation_id: string;
  spent_usd: number;
  spent_bdt: number;
  calls: number;
}

export async function getBillingSummary(month?: string): Promise<BillingSummary> {
  const url = `${BASE}/billing/summary${month ? `?month=${encodeURIComponent(month)}` : ''}`;
  const res = await fetch(url, { headers: authHeaders() });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'Billing summary failed'));
  return res.json();
}

export async function getBillingByModel(month?: string): Promise<BillingByModelEntry[]> {
  const url = `${BASE}/billing/by-model${month ? `?month=${encodeURIComponent(month)}` : ''}`;
  const res = await fetch(url, { headers: authHeaders() });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'Billing by-model failed'));
  const data = await res.json();
  return data.entries ?? [];
}

export async function getBillingByConversation(month?: string): Promise<BillingByConversationEntry[]> {
  const url = `${BASE}/billing/by-conversation${month ? `?month=${encodeURIComponent(month)}` : ''}`;
  const res = await fetch(url, { headers: authHeaders() });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'Billing by-conversation failed'));
  const data = await res.json();
  return data.entries ?? [];
}

export async function getBillingBudget(month?: string): Promise<BillingBudget> {
  const url = `${BASE}/billing/budgets${month ? `?month=${encodeURIComponent(month)}` : ''}`;
  const res = await fetch(url, { headers: authHeaders() });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'Billing budget failed'));
  return res.json();
}

export async function updateBillingBudget(opts: {
  month_yyyy_mm?: string;
  budget_bdt_openrouter?: number;
  budget_bdt_azure?: number;
}): Promise<BillingBudget> {
  const res = await fetch(`${BASE}/billing/budgets`, {
    method: 'PUT',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify(opts),
  });
  if (!res.ok) throw new Error(await readErrorMessage(res, 'Budget update failed'));
  return res.json();
}

// ── Health ────────────────────────────────────────────────────────────────────

export async function pingBackend(): Promise<boolean> {
  try {
    const res = await fetch(`${BASE}/health`, { signal: AbortSignal.timeout(3000) });
    return res.ok;
  } catch {
    return false;
  }
}
