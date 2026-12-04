import { useEffect, useMemo, useState } from 'react';
import { Command } from 'cmdk';
import { useNavigate } from 'react-router-dom';
import {
  MessageSquare, Plus, Folder, Brain, Wrench, FileText, Settings,
  GraduationCap, Library, Search, Loader2,
} from 'lucide-react';
import { useChatStore } from '../store';
import { databases, ID, DB_ID, COLLECTIONS, Query } from '../../imports/appwrite';
import { platformModLabel } from '../hooks/useKeyboardShortcuts';
import { toast } from 'sonner';

/**
 * Cmd+K / Ctrl+K command palette.
 *
 * Behaves like Linear's / Raycast's: fuzzy search across:
 *   - actions (new chat, toggle agent, open memories, switch mode, ...)
 *   - your chats by title
 *   - your projects by name
 *
 * Opens via global keyboard shortcut wired in RootLayout. Closes on Esc, on
 * selection, on backdrop click.
 */

interface ChatHit {
  id: string;
  title: string;
}
interface ProjectHit {
  id: string;
  name: string;
}

interface Props {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

export function CommandPalette({ open, onOpenChange }: Props) {
  const navigate = useNavigate();
  const {
    user, mode, setMode, agentMode, setAgentMode,
    openArtifactPanel, closeArtifactPanel, isArtifactPanelOpen,
  } = useChatStore();

  const [query, setQuery] = useState('');
  const [chats, setChats] = useState<ChatHit[]>([]);
  const [projects, setProjects] = useState<ProjectHit[]>([]);
  const [loading, setLoading] = useState(false);

  // Refresh chats + projects lazily, once per open.
  useEffect(() => {
    if (!open || !user?.$id) return;
    let cancelled = false;
    setLoading(true);
    Promise.all([
      databases.listDocuments(DB_ID, COLLECTIONS.chats, [
        Query.equal('user_id', user.$id),
        Query.orderDesc('$updatedAt'),
        Query.limit(100),
      ]),
      databases.listDocuments(DB_ID, COLLECTIONS.projects, [
        Query.equal('user_id', user.$id),
        Query.orderDesc('$updatedAt'),
        Query.limit(50),
      ]),
    ])
      .then(([chatsRes, projectsRes]) => {
        if (cancelled) return;
        setChats(chatsRes.documents.map((d: { $id: string; title?: string }) => ({
          id: d.$id,
          title: d.title || 'Untitled chat',
        })));
        setProjects(projectsRes.documents.map((d: { $id: string; name?: string }) => ({
          id: d.$id,
          name: d.name || 'Untitled project',
        })));
      })
      .catch(() => {
        // Silent; palette still usable for actions.
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [open, user?.$id]);

  // Reset query when closed so the next open starts clean.
  useEffect(() => {
    if (!open) setQuery('');
  }, [open]);

  const handleNewChat = async () => {
    if (!user?.$id) {
      toast.error('Sign in to create a chat');
      return;
    }
    try {
      const doc = await databases.createDocument(DB_ID, COLLECTIONS.chats, ID.unique(), {
        user_id: user.$id,
        project_id: '__no_project__',
        title: 'New Chat',
      });
      onOpenChange(false);
      navigate(`/chat/${doc.$id}`);
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'Failed to create chat');
    }
  };

  // Memoize so cmdk doesn't re-mount items on every keystroke.
  const chatItems = useMemo(() => chats, [chats]);
  const projectItems = useMemo(() => projects, [projects]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-[60] flex items-start justify-center pt-[18vh] px-4"
      onClick={(e) => {
        // Click outside the panel closes it.
        if (e.target === e.currentTarget) onOpenChange(false);
      }}
    >
      <div className="fixed inset-0 bg-black/55 backdrop-blur-sm animate-in fade-in duration-150" />

      <Command
        label="Global Command Menu"
        className="relative w-full max-w-xl rounded-2xl border border-white/15 bg-[#161616]/95 backdrop-blur-xl shadow-2xl overflow-hidden animate-in fade-in zoom-in-95 slide-in-from-top-4 duration-200"
        // Disable cmdk's built-in filter so we can mix dynamic chat titles +
        // static actions and let cmdk score both uniformly.
      >
        <div className="flex items-center gap-2 px-4 border-b border-white/10">
          <Search className="w-4 h-4 text-zinc-500 shrink-0" />
          <Command.Input
            value={query}
            onValueChange={setQuery}
            placeholder="Type a command or search…"
            className="flex-1 bg-transparent text-[14px] text-zinc-100 placeholder-zinc-500 py-3.5 focus:outline-none"
            autoFocus
          />
          {loading && <Loader2 className="w-3.5 h-3.5 animate-spin text-zinc-500" />}
          <kbd className="text-[10px] font-mono text-zinc-500 px-1.5 py-0.5 rounded border border-white/10">
            esc
          </kbd>
        </div>

        <Command.List className="max-h-[60vh] overflow-y-auto p-2 custom-scrollbar">
          <Command.Empty className="px-3 py-8 text-center text-[13px] text-zinc-500">
            No results. Try another keyword.
          </Command.Empty>

          {/* Actions */}
          <Command.Group heading="Actions" className="[&_[cmdk-group-heading]]:px-2 [&_[cmdk-group-heading]]:py-1 [&_[cmdk-group-heading]]:text-[10px] [&_[cmdk-group-heading]]:uppercase [&_[cmdk-group-heading]]:tracking-wider [&_[cmdk-group-heading]]:text-zinc-500">
            <PaletteItem
              icon={Plus}
              label="New chat"
              shortcut={`${platformModLabel}+Shift+N`}
              onSelect={handleNewChat}
            />
            <PaletteItem
              icon={Wrench}
              label={`Turn agent mode ${agentMode ? 'OFF' : 'ON'}`}
              shortcut={`${platformModLabel}+J`}
              onSelect={() => {
                setAgentMode(!agentMode);
                toast.success(`Agent mode ${!agentMode ? 'ON' : 'OFF'}`);
                onOpenChange(false);
              }}
            />
            <PaletteItem
              icon={FileText}
              label={`${isArtifactPanelOpen ? 'Close' : 'Open'} artifact panel`}
              onSelect={() => {
                if (isArtifactPanelOpen) closeArtifactPanel();
                else openArtifactPanel(null);
                onOpenChange(false);
              }}
            />
            <PaletteItem
              icon={Brain}
              label="Open memories"
              shortcut={`${platformModLabel}+M`}
              onSelect={() => {
                onOpenChange(false);
                // Settings panel is mounted at RootLayout; broadcast a custom
                // event the panel listens for.
                window.dispatchEvent(new CustomEvent('studymind:open-settings'));
              }}
            />
            <PaletteItem
              icon={Settings}
              label="Open settings"
              onSelect={() => {
                onOpenChange(false);
                window.dispatchEvent(new CustomEvent('studymind:open-settings'));
              }}
            />
          </Command.Group>

          {/* Mode switching */}
          <Command.Group heading="Switch mode" className="[&_[cmdk-group-heading]]:px-2 [&_[cmdk-group-heading]]:pt-3 [&_[cmdk-group-heading]]:pb-1 [&_[cmdk-group-heading]]:text-[10px] [&_[cmdk-group-heading]]:uppercase [&_[cmdk-group-heading]]:tracking-wider [&_[cmdk-group-heading]]:text-zinc-500">
            <PaletteItem
              icon={GraduationCap}
              label="Study mode"
              hint={mode === 'study' ? 'current' : undefined}
              onSelect={() => { setMode('study'); onOpenChange(false); }}
            />
            <PaletteItem
              icon={Library}
              label="Question Bank mode"
              hint={mode === 'question_bank' ? 'current' : undefined}
              onSelect={() => { setMode('question_bank'); onOpenChange(false); }}
            />
            <PaletteItem
              icon={Search}
              label="Research mode"
              hint={mode === 'research' ? 'current' : undefined}
              onSelect={() => { setMode('research'); onOpenChange(false); }}
            />
          </Command.Group>

          {/* Chats */}
          {chatItems.length > 0 && (
            <Command.Group heading="Chats" className="[&_[cmdk-group-heading]]:px-2 [&_[cmdk-group-heading]]:pt-3 [&_[cmdk-group-heading]]:pb-1 [&_[cmdk-group-heading]]:text-[10px] [&_[cmdk-group-heading]]:uppercase [&_[cmdk-group-heading]]:tracking-wider [&_[cmdk-group-heading]]:text-zinc-500">
              {chatItems.slice(0, 30).map(c => (
                <PaletteItem
                  key={c.id}
                  icon={MessageSquare}
                  label={c.title}
                  onSelect={() => { onOpenChange(false); navigate(`/chat/${c.id}`); }}
                />
              ))}
            </Command.Group>
          )}

          {/* Projects */}
          {projectItems.length > 0 && (
            <Command.Group heading="Projects" className="[&_[cmdk-group-heading]]:px-2 [&_[cmdk-group-heading]]:pt-3 [&_[cmdk-group-heading]]:pb-1 [&_[cmdk-group-heading]]:text-[10px] [&_[cmdk-group-heading]]:uppercase [&_[cmdk-group-heading]]:tracking-wider [&_[cmdk-group-heading]]:text-zinc-500">
              {projectItems.map(p => (
                <PaletteItem
                  key={p.id}
                  icon={Folder}
                  label={p.name}
                  onSelect={() => { onOpenChange(false); navigate(`/projects/${p.id}`); }}
                />
              ))}
            </Command.Group>
          )}
        </Command.List>

        <div className="border-t border-white/10 px-3 py-2 flex items-center justify-between text-[10px] text-zinc-500 font-mono">
          <span>↑↓ navigate · ↵ select · esc close</span>
          <span>Press <kbd className="px-1 py-0.5 rounded border border-white/10">{platformModLabel}+K</kbd> anywhere</span>
        </div>
      </Command>
    </div>
  );
}

function PaletteItem({
  icon: Icon,
  label,
  shortcut,
  hint,
  onSelect,
}: {
  icon: React.ComponentType<{ className?: string }>;
  label: string;
  shortcut?: string;
  hint?: string;
  onSelect: () => void;
}) {
  return (
    <Command.Item
      value={label}
      onSelect={onSelect}
      className="flex items-center gap-2.5 px-3 py-2 rounded-md cursor-pointer text-[13px] text-zinc-200 aria-selected:bg-white/[0.07] aria-selected:text-white transition-colors"
    >
      <Icon className="w-4 h-4 text-zinc-400 shrink-0" />
      <span className="flex-1 truncate">{label}</span>
      {hint && (
        <span className="text-[10px] uppercase tracking-wider text-emerald-400/80 px-1.5 py-0.5 rounded bg-emerald-500/10 border border-emerald-500/20">
          {hint}
        </span>
      )}
      {shortcut && (
        <kbd className="text-[10px] font-mono text-zinc-500 px-1.5 py-0.5 rounded border border-white/10">
          {shortcut}
        </kbd>
      )}
    </Command.Item>
  );
}
