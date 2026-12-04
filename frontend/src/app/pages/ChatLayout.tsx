import { useEffect, useState } from 'react';
import { Outlet } from 'react-router-dom';
import { PanelGroup, Panel, PanelResizeHandle } from 'react-resizable-panels';
import { Sidebar } from '../components/Sidebar';
import { PDFPanel, SettingsPanel } from '../components/RightPanels';
import { ArtifactPanel } from '../components/ArtifactPanel';
import { DocumentViewerPanel } from '../components/DocumentViewerPanel';
import { CommandPalette } from '../components/CommandPalette';
import { useChatStore } from '../store';
import { useKeyboardShortcuts } from '../hooks/useKeyboardShortcuts';
import { toast } from 'sonner';

export function ChatLayout() {
  const [activePanel, setActivePanel] = useState<'none' | 'pdf' | 'research' | 'settings'>('none');
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [isDesktop, setIsDesktop] = useState(() =>
    typeof window === 'undefined' ? true : window.matchMedia('(min-width: 768px)').matches
  );

  const {
    isSidebarOpen,
    toggleSidebar,
    isArtifactPanelOpen,
    activeArtifactId,
    activeChatId,
    closeArtifactPanel,
    isDocViewerOpen,
    closeDocViewer,
    agentMode,
    setAgentMode,
  } = useChatStore();

  useEffect(() => {
    const mq = window.matchMedia('(min-width: 768px)');
    const onChange = () => setIsDesktop(mq.matches);
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);

  useEffect(() => {
    const open = () => setActivePanel('settings');
    window.addEventListener('studymind:open-settings', open);
    return () => window.removeEventListener('studymind:open-settings', open);
  }, []);

  useKeyboardShortcuts([
    {
      keys: ['cmd+k'],
      handler: () => setPaletteOpen(true),
      description: 'Open command palette',
    },
    {
      keys: ['cmd+j'],
      handler: () => {
        const next = !agentMode;
        setAgentMode(next);
        toast.success(`Agent mode ${next ? 'ON' : 'OFF'}`);
      },
      description: 'Toggle agent mode',
    },
    {
      keys: ['cmd+m'],
      handler: () => setActivePanel('settings'),
      description: 'Open memories',
    },
    {
      keys: ['cmd+\\'],
      handler: () => toggleSidebar(),
      description: 'Toggle sidebar',
    },
    {
      keys: ['esc'],
      handler: () => {
        if (paletteOpen) { setPaletteOpen(false); return; }
        if (activePanel !== 'none') { setActivePanel('none'); return; }
        if (isDocViewerOpen) { closeDocViewer(); return; }
        if (isArtifactPanelOpen) { closeArtifactPanel(); return; }
      },
      allowInInputs: true,
      description: 'Close open panel or palette',
    },
  ]);

  const showDesktopViewer = isDesktop && isDocViewerOpen;
  const showDesktopArtifact = isDesktop && isArtifactPanelOpen && !!activeChatId;

  return (
    <div className="relative flex h-[100dvh] w-full bg-[#0f0f0e] text-zinc-100 overflow-hidden selection:bg-emerald-500/30">
      {isSidebarOpen && (
        <button
          onClick={toggleSidebar}
          className="md:hidden absolute inset-0 z-30 bg-black/55 backdrop-blur-[1px]"
          aria-label="Close sidebar overlay"
        />
      )}
      <Sidebar setActivePanel={setActivePanel} />

      <div className="flex-1 flex min-w-0 min-h-0 bg-[#0f0f0e]">
        {isDesktop ? (
          <PanelGroup direction="horizontal" id="sb-chat-workspace-split">
            <Panel id="chat-main" order={1} defaultSize={56} minSize={30}>
              <div className="h-full flex flex-col min-w-0 min-h-0">
                <Outlet context={{ setActivePanel }} />
              </div>
            </Panel>

            {showDesktopViewer && (
              <>
                <PanelResizeHandle className="w-1.5 bg-white/[0.02] hover:bg-emerald-500/30 transition-colors" />
                <Panel id="doc-viewer" order={2} defaultSize={44} minSize={24} maxSize={68}>
                  <DocumentViewerPanel />
                </Panel>
              </>
            )}

            {showDesktopArtifact && (
              <>
                <PanelResizeHandle className="w-1.5 bg-white/[0.02] hover:bg-emerald-500/30 transition-colors" />
                <Panel id="artifact-pane" order={3} defaultSize={34} minSize={22} maxSize={60}>
                  <ArtifactPanel
                    chatId={activeChatId!}
                    isOpen={isArtifactPanelOpen}
                    initialArtifactId={activeArtifactId}
                    onClose={closeArtifactPanel}
                  />
                </Panel>
              </>
            )}
          </PanelGroup>
        ) : (
          <div className="flex-1 flex flex-col min-w-0 min-h-0">
            <Outlet context={{ setActivePanel }} />
          </div>
        )}
      </div>

      {/* Narrow-screen (<768px) overlay drawers for Document Viewer & Artifacts */}
      {!isDesktop && isDocViewerOpen && <DocumentViewerPanel />}
      {!isDesktop && isArtifactPanelOpen && activeChatId && (
        <div className="fixed inset-y-0 right-0 z-50 w-full max-w-[460px]">
          <ArtifactPanel
            chatId={activeChatId}
            isOpen={isArtifactPanelOpen}
            initialArtifactId={activeArtifactId}
            onClose={closeArtifactPanel}
          />
        </div>
      )}

      {activePanel !== 'none' && (
        <button
          onClick={() => setActivePanel('none')}
          className="md:hidden absolute inset-0 z-30 bg-black/50"
          aria-label="Close panel overlay"
        />
      )}

      {activePanel === 'pdf' && <PDFPanel onClose={() => setActivePanel('none')} />}
      {activePanel === 'settings' && <SettingsPanel onClose={() => setActivePanel('none')} />}

      <CommandPalette open={paletteOpen} onOpenChange={setPaletteOpen} />
    </div>
  );
}
