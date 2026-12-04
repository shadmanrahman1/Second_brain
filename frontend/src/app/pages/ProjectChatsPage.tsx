import React, { useEffect, useMemo, useState } from 'react';
import { useNavigate, useParams } from 'react-router-dom';
import { PanelLeft, Plus, Search, MessageSquare, Loader2, ArrowLeft } from 'lucide-react';
import { useChatStore } from '../store';
import { cn } from '../components/UI';
import { databases, ID, Query, DB_ID, COLLECTIONS } from '../../imports/appwrite';
import { listLocalProjects, listLocalChats, createLocalChat } from '../../imports/api';

interface ProjectRecord {
  $id: string;
  name: string;
}

interface ChatRecord {
  $id: string;
  title: string;
  $createdAt?: string;
  $updatedAt?: string;
}

function formatChatUpdatedAt(chat: ChatRecord): string {
  const raw = chat.$updatedAt || chat.$createdAt;
  if (!raw) return 'Updated recently';

  const ts = new Date(raw).getTime();
  if (Number.isNaN(ts)) return 'Updated recently';

  const diffMs = Date.now() - ts;
  const diffHours = Math.floor(diffMs / (1000 * 60 * 60));
  const diffDays = Math.floor(diffHours / 24);

  if (diffHours < 1) return 'Updated just now';
  if (diffHours < 24) return `Updated ${diffHours}h ago`;
  if (diffDays === 1) return 'Updated 1 day ago';
  return `Updated ${diffDays} days ago`;
}

export function ProjectChatsPage() {
  const navigate = useNavigate();
  const { projectId } = useParams();
  const {
    user,
    isLocalMode,
    isSidebarOpen,
    toggleSidebar,
    setActiveProject,
    setActiveChat,
  } = useChatStore();

  const [project, setProject] = useState<ProjectRecord | null>(null);
  const [projectLoading, setProjectLoading] = useState(true);
  const [chats, setChats] = useState<ChatRecord[]>([]);
  const [chatsLoading, setChatsLoading] = useState(true);
  const [creatingChat, setCreatingChat] = useState(false);
  const [search, setSearch] = useState('');

  useEffect(() => {
    if (!projectId) {
      navigate('/projects');
      return;
    }
    setActiveProject(projectId);
  }, [projectId, navigate, setActiveProject]);

  useEffect(() => {
    if (!projectId || !user) {
      setProject(null);
      setProjectLoading(false);
      return;
    }

    let cancelled = false;
    setProjectLoading(true);

    if (isLocalMode) {
      listLocalProjects()
        .then((rows) => {
          if (cancelled) return;
          const match = rows.find((p) => p.id === projectId);
          setProject(match ? { $id: match.id, name: match.name } : null);
        })
        .catch((err) => {
          console.error('Failed to load local project', err);
          if (!cancelled) setProject(null);
        })
        .finally(() => {
          if (!cancelled) setProjectLoading(false);
        });
      return () => { cancelled = true; };
    }

    databases
      .getDocument(DB_ID, COLLECTIONS.projects, projectId)
      .then((doc) => {
        if (cancelled) return;
        setProject(doc as unknown as ProjectRecord);
      })
      .catch((err) => {
        console.error('Failed to load project', err);
        if (!cancelled) setProject(null);
      })
      .finally(() => {
        if (!cancelled) setProjectLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [projectId, user, isLocalMode]);

  useEffect(() => {
    if (!projectId || !user) {
      setChats([]);
      setChatsLoading(false);
      return;
    }

    let cancelled = false;
    setChatsLoading(true);

    if (isLocalMode) {
      listLocalChats(projectId)
        .then((rows) => {
          if (cancelled) return;
          setChats(rows.map((c) => ({
            $id: c.id,
            title: c.title,
            $createdAt: c.created_at,
            $updatedAt: c.updated_at,
          })));
        })
        .catch((err) => {
          console.error('Failed to load local project chats', err);
          if (!cancelled) setChats([]);
        })
        .finally(() => {
          if (!cancelled) setChatsLoading(false);
        });
      return () => { cancelled = true; };
    }

    databases
      .listDocuments(DB_ID, COLLECTIONS.chats, [
        Query.equal('user_id', user.$id),
        Query.equal('project_id', projectId),
        Query.orderDesc('$updatedAt'),
        Query.limit(200),
      ])
      .then((res) => {
        if (cancelled) return;
        setChats(res.documents as unknown as ChatRecord[]);
      })
      .catch((err) => {
        console.error('Failed to load project chats', err);
        if (!cancelled) setChats([]);
      })
      .finally(() => {
        if (!cancelled) setChatsLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [projectId, user, isLocalMode]);

  const filteredChats = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return chats;
    return chats.filter((chat) => (chat.title || '').toLowerCase().includes(q));
  }, [chats, search]);

  const handleCreateProjectChat = async () => {
    if (!projectId || !user || creatingChat) return;

    setCreatingChat(true);
    try {
      const createdId = isLocalMode
        ? (await createLocalChat({ project_id: projectId, title: 'New Chat' })).id
        : (await databases.createDocument(DB_ID, COLLECTIONS.chats, ID.unique(), {
            project_id: projectId,
            user_id: user.$id,
            title: 'New Chat',
            model_used: 'groq/llama-3.3-70b-versatile',
          })).$id;

      setActiveProject(projectId);
      setActiveChat(createdId);
      navigate(`/chat/${createdId}`);
    } catch (err) {
      console.error('Failed to create project chat', err);
      alert('Failed to create chat in this project. Please try again.');
    } finally {
      setCreatingChat(false);
    }
  };

  const openChat = (chatId: string) => {
    if (!projectId) return;
    setActiveProject(projectId);
    setActiveChat(chatId);
    navigate(`/chat/${chatId}`);
  };

  return (
    <div className="flex-1 min-h-0 overflow-y-auto bg-[#1b1b1a] text-zinc-100 custom-scrollbar">
      <div className="mx-auto max-w-6xl px-4 sm:px-8 lg:px-12 py-8 sm:py-10">
        {!isSidebarOpen && (
          <div className="mb-5">
            <button
              onClick={toggleSidebar}
              className="p-2 text-zinc-400 hover:text-white hover:bg-white/10 rounded-xl transition-colors"
              title="Open Sidebar"
            >
              <PanelLeft className="w-6 h-6" strokeWidth={1.5} />
            </button>
          </div>
        )}

        <div className="flex items-center justify-between gap-4 mb-7">
          <div className="flex items-center gap-3 min-w-0">
            <button
              onClick={() => navigate('/projects')}
              className="p-2 rounded-xl border border-white/10 text-zinc-400 hover:text-zinc-200 hover:bg-white/5 transition-colors"
              title="Back to projects"
            >
              <ArrowLeft className="w-4 h-4" strokeWidth={1.8} />
            </button>
            <div className="min-w-0">
              <p className="text-xs uppercase tracking-wider text-zinc-500 font-semibold">Project</p>
              <h1 className="text-3xl sm:text-4xl font-semibold tracking-tight text-zinc-100 truncate">
                {projectLoading ? 'Loading...' : (project?.name || 'Project')}
              </h1>
            </div>
          </div>
          <button
            onClick={handleCreateProjectChat}
            disabled={creatingChat || !projectId}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl border border-white/20 bg-white text-zinc-900 hover:bg-zinc-100 disabled:opacity-70 transition-colors text-sm font-semibold"
          >
            {creatingChat ? <Loader2 className="w-4 h-4 animate-spin" /> : <Plus className="w-4 h-4" />}
            New chat
          </button>
        </div>

        <div className="mb-6">
          <div className="relative">
            <Search className="w-5 h-5 text-zinc-500 absolute left-4 top-1/2 -translate-y-1/2" />
            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search chats in this project..."
              className="w-full h-14 rounded-2xl border border-white/10 bg-[#2a2a27]/50 pl-12 pr-4 text-lg text-zinc-100 placeholder:text-zinc-500 focus:outline-none focus:ring-2 focus:ring-white/20"
            />
          </div>
        </div>

        {chatsLoading ? (
          <div className="flex items-center justify-center py-14 text-zinc-500">
            <Loader2 className="w-5 h-5 animate-spin mr-2" /> Loading chats...
          </div>
        ) : filteredChats.length === 0 ? (
          <div className="rounded-2xl border border-dashed border-white/15 p-12 text-center">
            <p className="text-zinc-300 text-lg font-medium">No chats in this project yet.</p>
            <p className="text-zinc-500 text-sm mt-2">Create a project chat to start working inside this workspace.</p>
            <button
              onClick={handleCreateProjectChat}
              disabled={creatingChat || !projectId}
              className="mt-5 inline-flex items-center gap-2 px-4 py-2 rounded-xl border border-white/20 bg-white text-zinc-900 hover:bg-zinc-100 disabled:opacity-70 transition-colors text-sm font-semibold"
            >
              {creatingChat ? <Loader2 className="w-4 h-4 animate-spin" /> : <Plus className="w-4 h-4" />}
              New chat in project
            </button>
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            {filteredChats.map((chat) => (
              <button
                key={chat.$id}
                onClick={() => openChat(chat.$id)}
                className={cn(
                  'text-left rounded-2xl border border-white/10 bg-[#2a2a27]/30 p-6 transition-all hover:border-white/25 hover:bg-[#2a2a27]/50'
                )}
              >
                <div className="flex items-start justify-between gap-3">
                  <div className="min-w-0">
                    <div className="flex items-center gap-2 mb-1">
                      <MessageSquare className="w-4 h-4 text-zinc-300" />
                      <p className="text-2xl font-semibold text-zinc-100 truncate">{chat.title || 'Untitled Chat'}</p>
                    </div>
                    <p className="text-sm text-zinc-500 mt-5">{formatChatUpdatedAt(chat)}</p>
                  </div>
                </div>
              </button>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
