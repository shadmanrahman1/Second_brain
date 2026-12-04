import { create } from 'zustand';
import { persist, createJSONStorage } from 'zustand/middleware';
import { account, appwriteConfigured } from '../imports/appwrite';
import { setLocalUserId, setSessionJwt, PrivacyMode, WorkerMode } from '../imports/api';
import type { Models } from 'appwrite';

export type Mode = 'study' | 'question_bank' | 'research';
export type PDFProcessingProfile = 'auto' | 'text' | 'scanned' | 'handwritten' | 'visual';
export type OCRQualityMode = 'free_only' | 'standard' | 'frontier' | 'azure_only';
export type StudyResponseProfile = 'auto' | 'quick' | 'deep' | 'exam' | 'visual';

const LOCAL_USER = {
  $id: 'local-user',
  name: 'Local Workspace',
  email: 'local@secondbrain.local',
} as unknown as Models.User<Models.Preferences>;

interface DocViewerTarget {
  docId: string;
  pageIndex?: number;
  pageLabel?: string;
  normBbox?: number[] | null;
  label?: string;
}

interface ChatStore {
  activeProjectId: string | null;
  activeChatId: string | null;
  mode: Mode;
  activeDocumentId: string | null;
  studyDocumentIdsByScope: Record<string, string[]>;
  pdfProcessingProfile: PDFProcessingProfile;
  pdfOcrQualityMode: OCRQualityMode;
  studyResponseProfile: StudyResponseProfile;
  isLocalMode: boolean;
  isLoggedIn: boolean;
  user: Models.User<Models.Preferences> | null;
  isSidebarOpen: boolean;
  agentMode: boolean;
  sourceOnly: boolean;
  privacyMode: PrivacyMode;
  workerMode: WorkerMode;
  isArtifactPanelOpen: boolean;
  activeArtifactId: string | null;
  // Adjacent Document Viewer state
  isDocViewerOpen: boolean;
  viewerDocId: string | null;
  viewerPageIndex: number;
  viewerPageLabel: string | null;
  viewerHighlightNormBbox: number[] | null;
  viewerHighlightLabel: string | null;
  autoExtractMemories: boolean;
  selectedModelId: string | null;
  setMode: (mode: Mode) => void;
  setActiveProject: (id: string | null) => void;
  setActiveChat: (id: string | null) => void;
  setActiveDocument: (id: string | null) => void;
  setPdfProcessingProfile: (profile: PDFProcessingProfile) => void;
  setPdfOcrQualityMode: (mode: OCRQualityMode) => void;
  setStudyResponseProfile: (profile: StudyResponseProfile) => void;
  setStudyDocumentIdsForScope: (scopeId: string, ids: string[]) => void;
  toggleStudyDocumentForScope: (scopeId: string, documentId: string) => void;
  toggleSidebar: () => void;
  setAgentMode: (on: boolean) => void;
  setSourceOnly: (on: boolean) => void;
  setPrivacyMode: (mode: PrivacyMode) => void;
  setWorkerMode: (mode: WorkerMode) => void;
  setAutoExtractMemories: (on: boolean) => void;
  setSelectedModelId: (id: string | null) => void;
  openArtifactPanel: (artifactId?: string | null) => void;
  closeArtifactPanel: () => void;
  openDocViewer: (target: DocViewerTarget) => void;
  closeDocViewer: () => void;
  setViewerPage: (pageIndex: number, pageLabel?: string | null) => void;
  loginLocal: () => void;
  login: (user: Models.User<Models.Preferences>) => Promise<void>;
  logout: () => Promise<void>;
  checkSession: () => Promise<boolean>;
}

async function refreshSessionJwt(): Promise<void> {
  try {
    const jwt = await account.createJWT();
    setSessionJwt(jwt.jwt);
  } catch {
    setSessionJwt(null);
  }
}

const PERSIST_KEY = 'sb:store:v2';

export const useChatStore = create<ChatStore>()(persist((set, get) => ({
  activeProjectId: null,
  activeChatId: null,
  mode: 'study',
  activeDocumentId: null,
  studyDocumentIdsByScope: {},
  pdfProcessingProfile: 'auto',
  pdfOcrQualityMode: 'standard',
  studyResponseProfile: 'auto',
  isLocalMode: false,
  isLoggedIn: false,
  user: null,
  isSidebarOpen: typeof window === 'undefined' ? true : window.matchMedia('(min-width: 768px)').matches,
  agentMode: true,
  sourceOnly: false,
  privacyMode: 'local_default',
  workerMode: 'agent',
  isArtifactPanelOpen: false,
  activeArtifactId: null,
  isDocViewerOpen: false,
  viewerDocId: null,
  viewerPageIndex: 1,
  viewerPageLabel: null,
  viewerHighlightNormBbox: null,
  viewerHighlightLabel: null,
  autoExtractMemories: true,
  selectedModelId: null,

  setMode: (mode) => set({ mode }),
  setActiveProject: (id) => set({ activeProjectId: id }),
  setActiveChat: (id) => set({ activeChatId: id }),
  setActiveDocument: (id) => set({ activeDocumentId: id }),
  setPdfProcessingProfile: (profile) => set({ pdfProcessingProfile: profile }),
  setPdfOcrQualityMode: (mode) => set({ pdfOcrQualityMode: mode }),
  setStudyResponseProfile: (profile) => set({ studyResponseProfile: profile }),
  setStudyDocumentIdsForScope: (scopeId, ids) => set((state) => ({
    studyDocumentIdsByScope: {
      ...state.studyDocumentIdsByScope,
      [scopeId]: Array.from(new Set(ids.filter(Boolean))),
    },
  })),
  toggleStudyDocumentForScope: (scopeId, documentId) => set((state) => {
    const current = state.studyDocumentIdsByScope[scopeId] ?? [];
    const exists = current.includes(documentId);
    const next = exists
      ? current.filter((id) => id !== documentId)
      : [...current, documentId];
    return {
      studyDocumentIdsByScope: {
        ...state.studyDocumentIdsByScope,
        [scopeId]: next,
      },
    };
  }),
  toggleSidebar: () => set((state) => ({ isSidebarOpen: !state.isSidebarOpen })),
  setAgentMode: (on) => set({ agentMode: on }),
  setSourceOnly: (on) => set({ sourceOnly: on }),
  setPrivacyMode: (privacyMode) => set({ privacyMode }),
  setWorkerMode: (workerMode) => set({ workerMode }),
  setAutoExtractMemories: (on) => set({ autoExtractMemories: on }),
  setSelectedModelId: (id) => set({ selectedModelId: id }),
  openArtifactPanel: (artifactId) => set({
    isArtifactPanelOpen: true,
    isDocViewerOpen: false,
    activeArtifactId: artifactId ?? null,
  }),
  closeArtifactPanel: () => set({ isArtifactPanelOpen: false }),
  openDocViewer: (target) => set({
    isDocViewerOpen: true,
    isArtifactPanelOpen: false,
    viewerDocId: target.docId,
    activeDocumentId: target.docId,
    viewerPageIndex: target.pageIndex ?? 1,
    viewerPageLabel: target.pageLabel ?? null,
    viewerHighlightNormBbox: target.normBbox ?? null,
    viewerHighlightLabel: target.label ?? null,
  }),
  closeDocViewer: () => set({ isDocViewerOpen: false }),
  setViewerPage: (pageIndex, pageLabel = null) => set({
    viewerPageIndex: pageIndex,
    viewerPageLabel: pageLabel,
    viewerHighlightNormBbox: null,
    viewerHighlightLabel: null,
  }),

  loginLocal: () => {
    setSessionJwt(null);
    setLocalUserId('local-user');
    set({
      isLocalMode: true,
      isLoggedIn: true,
      user: LOCAL_USER,
    });
  },

  login: async (user) => {
    setLocalUserId(null);
    set({ isLocalMode: false, isLoggedIn: true, user });
    await refreshSessionJwt();
  },

  logout: async () => {
    const wasLocal = get().isLocalMode;
    if (!wasLocal) {
      try {
        await account.deleteSession('current');
      } catch (_) {
        // session already gone
      }
    }
    setSessionJwt(null);
    setLocalUserId(null);
    set({
      isLocalMode: false,
      isLoggedIn: false,
      user: null,
      activeProjectId: null,
      activeChatId: null,
      activeDocumentId: null,
      studyDocumentIdsByScope: {},
      pdfProcessingProfile: 'auto',
      pdfOcrQualityMode: 'standard',
      studyResponseProfile: 'auto',
      isArtifactPanelOpen: false,
      activeArtifactId: null,
      isDocViewerOpen: false,
      viewerDocId: null,
      viewerPageIndex: 1,
      viewerPageLabel: null,
      viewerHighlightNormBbox: null,
      viewerHighlightLabel: null,
    });
  },

  checkSession: async () => {
    if (get().isLocalMode) {
      setLocalUserId('local-user');
      set({ isLoggedIn: true, user: LOCAL_USER });
      return true;
    }
    if (!appwriteConfigured) {
      setSessionJwt(null);
      set({ isLoggedIn: false, user: null });
      return false;
    }
    try {
      const user = await account.get();
      setLocalUserId(null);
      set({ isLocalMode: false, isLoggedIn: true, user });
      await refreshSessionJwt();
      return true;
    } catch (_) {
      setSessionJwt(null);
      set({ isLoggedIn: false, user: null });
      return false;
    }
  },
}), {
  name: PERSIST_KEY,
  storage: createJSONStorage(() => localStorage),
  partialize: (s) => ({
    mode: s.mode,
    isLocalMode: s.isLocalMode,
    activeProjectId: s.activeProjectId,
    activeChatId: s.activeChatId,
    activeDocumentId: s.activeDocumentId,
    studyDocumentIdsByScope: s.studyDocumentIdsByScope,
    pdfProcessingProfile: s.pdfProcessingProfile,
    pdfOcrQualityMode: s.pdfOcrQualityMode,
    studyResponseProfile: s.studyResponseProfile,
    isSidebarOpen: s.isSidebarOpen,
    agentMode: s.agentMode,
    sourceOnly: s.sourceOnly,
    privacyMode: s.privacyMode,
    workerMode: s.workerMode,
    autoExtractMemories: s.autoExtractMemories,
    selectedModelId: s.selectedModelId,
  }),
  version: 2,
}));
