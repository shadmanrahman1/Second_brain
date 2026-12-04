import React, { useState, useEffect, useMemo } from 'react';
import { Plus, MessageSquare, Folder, Settings, Loader2, BrainCircuit, PanelLeftClose, Trash2, MoreVertical, Check, Moon, ArrowRight, Pencil } from 'lucide-react';
import { useNavigate, useLocation } from 'react-router-dom';
import { cn } from './UI';
import { useChatStore } from '../store';
import { databases, ID, Query, DB_ID, COLLECTIONS } from '../../imports/appwrite';
import {
  deleteChat,
  deleteProject,
  listLocalProjects,
  createLocalProject,
  renameLocalProject,
  listLocalChats,
  createLocalChat,
  updateLocalChat,
} from '../../imports/api';

interface ProjectRecord {
  $id: string;
  name: string;
}

interface ChatRecord {
  $id: string;
  title: string;
  project_id?: string;
}

type ChatTitleEventDetail = {
  chatId: string;
  title: string;
};

const NO_PROJECT_ID = '__no_project__';

export function Sidebar({ setActivePanel }: { setActivePanel: (panel: 'none' | 'pdf' | 'research' | 'settings') => void }) {
  const navigate = useNavigate();
  const location = useLocation();
  const { activeProjectId, setActiveProject, setActiveChat, logout, user, isLocalMode, isSidebarOpen, toggleSidebar } = useChatStore();

  const [projects, setProjects] = useState<ProjectRecord[]>([]);
  const [chats, setChats] = useState<ChatRecord[]>([]);
  const [loadingProjects, setLoadingProjects] = useState(true);
  const [loading, setLoading] = useState(true);
  const [creatingChat, setCreatingChat] = useState(false);
  const [deletingProjectId, setDeletingProjectId] = useState<string | null>(null);
  const [deletingChatId, setDeletingChatId] = useState<string | null>(null);
  const [renamingProjectId, setRenamingProjectId] = useState<string | null>(null);
  const [renamingChatId, setRenamingChatId] = useState<string | null>(null);
  const [movingChatId, setMovingChatId] = useState<string | null>(null);
  const [chatMenuOpenId, setChatMenuOpenId] = useState<string | null>(null);
  const [projectMenuOpenId, setProjectMenuOpenId] = useState<string | null>(null);
  const [isThemeDark, setIsThemeDark] = useState(true);

  const currentChatId = location.pathname.startsWith('/chat/')
    ? location.pathname.split('/').pop() || ''
    : '';
  const isProjectsView = location.pathname.startsWith('/projects');
  const isChatsView = location.pathname.startsWith('/chat');

  const projectNameById = useMemo(() => {
    const map = new Map(projects.map((project) => [project.$id, project.name]));
    map.set(NO_PROJECT_ID, 'No project');
    return map;
  }, [projects]);

  useEffect(() => {
    if (currentChatId) {
      setActiveChat(currentChatId);
    }
  }, [currentChatId, setActiveChat]);

  // 1. Fetch Projects on mount
  useEffect(() => {
    if (!user) {
      setProjects([]);
      setLoadingProjects(false);
      return;
    }

    let isMounted = true;
    const loadProjects = async () => {
      try {
        if (isLocalMode) {
          const rows = await listLocalProjects();
          if (rows.length === 0) {
            const created = await createLocalProject('My Workspace');
            if (isMounted) {
              setProjects([{ $id: created.id, name: created.name }]);
              setActiveProject(created.id);
            }
          } else if (isMounted) {
            setProjects(rows.map(r => ({ $id: r.id, name: r.name })));
            if (!activeProjectId) setActiveProject(rows[0].id);
          }
          return;
        }
        const res = await databases.listDocuments(DB_ID, COLLECTIONS.projects, [
          Query.equal('user_id', user.$id),
          Query.orderDesc('$createdAt')
        ]);

        if (res.documents.length === 0) {
          // Create default project if none exists
          const defaultProject = await databases.createDocument(DB_ID, COLLECTIONS.projects, ID.unique(), {
            user_id: user.$id,
            name: "My Workspace"
          });
          if (isMounted) {
            setProjects([defaultProject as unknown as ProjectRecord]);
            setActiveProject(defaultProject.$id);
          }
        } else {
          if (isMounted) {
            setProjects(res.documents as unknown as ProjectRecord[]);
            if (!activeProjectId) setActiveProject(res.documents[0].$id);
          }
        }
      } catch (err) {
        console.error("Failed to load projects", err);
      } finally {
        if (isMounted) setLoadingProjects(false);
      }
    };

    loadProjects();
    return () => { isMounted = false; };
  }, [user, isLocalMode, activeProjectId, setActiveProject]);

  // 2. Fetch Chats for the user (global recent list)
  useEffect(() => {
    if (!user) {
      setChats([]);
      setLoading(false);
      return;
    }

    let isMounted = true;
    setLoading(true);

    const loadChats = async () => {
      try {
        if (isLocalMode) {
          const rows = await listLocalChats();
          if (isMounted) {
            setChats(rows.map(c => ({ $id: c.id, title: c.title, project_id: c.project_id })));
          }
          return;
        }
        const res = await databases.listDocuments(DB_ID, COLLECTIONS.chats, [
          Query.equal('user_id', user.$id),
          Query.orderDesc('$createdAt')
        ]);

        if (isMounted) {
          setChats(res.documents as unknown as ChatRecord[]);
        }
      } catch (err) {
        console.error("Failed to load chats", err);
      } finally {
        if (isMounted) setLoading(false);
      }
    };

    loadChats();
    return () => { isMounted = false; };
  }, [user, isLocalMode]);

  useEffect(() => {
    if (!chatMenuOpenId && !projectMenuOpenId) return;

    const closeOnOutsideClick = (event: MouseEvent) => {
      const target = event.target as HTMLElement | null;
      if (!target?.closest('[data-sidebar-menu-root="true"]')) {
        setChatMenuOpenId(null);
        setProjectMenuOpenId(null);
      }
    };

    document.addEventListener('mousedown', closeOnOutsideClick);
    return () => document.removeEventListener('mousedown', closeOnOutsideClick);
  }, [chatMenuOpenId, projectMenuOpenId]);

  useEffect(() => {
    const handleChatTitle = async (event: Event) => {
      const detail = (event as CustomEvent<ChatTitleEventDetail>).detail;
      if (!detail?.chatId || !detail?.title) return;

      setChats(prev => {
        let updated = prev.map(chat => chat.$id === detail.chatId ? { ...chat, title: detail.title } : chat);
        if (!updated.some(c => c.$id === detail.chatId)) {
          updated = [{ $id: detail.chatId, title: detail.title }, ...updated];
        }
        return updated;
      });

      if (!user) return;

      try {
        if (isLocalMode) {
          await updateLocalChat(detail.chatId, { title: detail.title });
          return;
        }
        await databases.updateDocument(DB_ID, COLLECTIONS.chats, detail.chatId, { title: detail.title });
      } catch (err) {
        console.error('Failed to persist chat title', err);
      }
    };

    window.addEventListener('studymind:chat-title', handleChatTitle as EventListener);
    return () => window.removeEventListener('studymind:chat-title', handleChatTitle as EventListener);
  }, [user, isLocalMode]);

  const handleNewChat = async () => {
    if (!user || creatingChat) return;

    setCreatingChat(true);
    try {
      if (isLocalMode) {
        const created = await createLocalChat({
          project_id: activeProjectId || NO_PROJECT_ID,
          title: 'New Chat',
        });
        setChats(prev => [{ $id: created.id, title: created.title, project_id: created.project_id }, ...prev]);
        setActiveChat(created.id);
        navigate(`/chat/${created.id}`);
        closeSidebarOnMobile();
        return;
      }
      const newChat = await databases.createDocument(DB_ID, COLLECTIONS.chats, ID.unique(), {
        project_id: NO_PROJECT_ID,
        user_id: user.$id,
        title: "New Chat",
        model_used: "groq/llama-3.3-70b-versatile" // Default
      });

      setChats(prev => [newChat as unknown as ChatRecord, ...prev]);
      setActiveProject(null);
      setActiveChat(newChat.$id);
      navigate(`/chat/${newChat.$id}`);
      closeSidebarOnMobile();
    } catch (err) {
      console.error("Failed to create chat", err);
    } finally {
      setCreatingChat(false);
    }
  };

  const handleNewProject = async () => {
    const name = prompt("Enter project name:");
    if (!name || !name.trim() || !user) return;

    try {
      if (isLocalMode) {
        const created = await createLocalProject(name.trim());
        setProjects(prev => [{ $id: created.id, name: created.name }, ...prev]);
        setActiveProject(created.id);
        return;
      }
      const newProject = await databases.createDocument(DB_ID, COLLECTIONS.projects, ID.unique(), {
        user_id: user.$id,
        name: name.trim()
      });
      setProjects(prev => [newProject as unknown as ProjectRecord, ...prev]);
      setActiveProject(newProject.$id);
    } catch (err) {
      console.error("Failed to create project", err);
    }
  };

  const handleDeleteProject = async (project: ProjectRecord) => {
    if (!project?.$id || deletingProjectId) return;

    if (projects.length <= 1) {
      alert('At least one project is required.');
      return;
    }

    const projectLabel = (project.name || 'Untitled Project').trim();
    const shouldDelete = window.confirm(
      `Delete "${projectLabel}"? This will remove the project from your workspace.`
    );
    if (!shouldDelete) return;

    setDeletingProjectId(project.$id);
    try {
      const result = await deleteProject(project.$id);
      if (!result.project_deleted) {
        throw new Error('Project could not be deleted on backend');
      }

      const remainingProjects = projects.filter(p => p.$id !== project.$id);
      setProjects(remainingProjects);
      setChats(prev => prev.filter(chat => chat.project_id !== project.$id));

      if (currentChatId && chats.some(chat => chat.$id === currentChatId && chat.project_id === project.$id)) {
        setActiveChat(null);
        navigate('/projects');
      }

      if (activeProjectId === project.$id) {
        const nextProject = remainingProjects[0] ?? null;
        setActiveProject(nextProject ? nextProject.$id : null);
        setActiveChat(null);
        navigate('/projects');
      }
    } catch (err) {
      console.error('Failed to delete project', err);
      alert('Failed to delete project. Please try again.');
    } finally {
      setDeletingProjectId(null);
    }
  };

  const handleRenameProject = async (project: ProjectRecord) => {
    if (!project?.$id || renamingProjectId || deletingProjectId) return;

    const currentName = (project.name || 'Untitled Project').trim();
    const nextName = window.prompt('Rename project:', currentName);
    if (nextName === null) return;

    const trimmed = nextName.trim();
    if (!trimmed) {
      alert('Project name cannot be empty.');
      return;
    }
    if (trimmed === currentName) return;

    setRenamingProjectId(project.$id);
    try {
      if (isLocalMode) {
        await renameLocalProject(project.$id, trimmed);
      } else {
        await databases.updateDocument(DB_ID, COLLECTIONS.projects, project.$id, {
          name: trimmed,
        });
      }

      setProjects(prev => prev.map(p =>
        p.$id === project.$id ? { ...p, name: trimmed } : p
      ));
      setProjectMenuOpenId(null);
    } catch (err) {
      console.error('Failed to rename project', err);
      alert('Failed to rename project. Please try again.');
    } finally {
      setRenamingProjectId(null);
    }
  };

  const handleMoveChatToProject = async (chat: ChatRecord, targetProjectId: string) => {
    if (!chat?.$id || !targetProjectId || movingChatId) return;
    if (chat.project_id === targetProjectId) {
      setChatMenuOpenId(null);
      return;
    }

    setMovingChatId(chat.$id);
    try {
      if (isLocalMode) {
        await updateLocalChat(chat.$id, { project_id: targetProjectId });
      } else {
        await databases.updateDocument(DB_ID, COLLECTIONS.chats, chat.$id, {
          project_id: targetProjectId,
        });
      }

      setChats(prev => prev.map(c =>
        c.$id === chat.$id ? { ...c, project_id: targetProjectId } : c
      ));

      if (currentChatId === chat.$id) {
        setActiveProject(targetProjectId === NO_PROJECT_ID ? null : targetProjectId);
      }
      setChatMenuOpenId(null);
    } catch (err) {
      console.error('Failed to move chat to project', err);
      alert('Failed to add chat to project. Please try again.');
    } finally {
      setMovingChatId(null);
    }
  };

  const handleLogout = async () => {
    await logout();
    navigate('/login');
  };

  const handleDeleteChat = async (chat: ChatRecord) => {
    if (!chat?.$id || deletingChatId) return;

    const chatLabel = (chat.title || 'Untitled Chat').trim();
    const shouldDelete = window.confirm(
      `Delete "${chatLabel}"? This will permanently remove the chat and its message history.`
    );
    if (!shouldDelete) return;

    setDeletingChatId(chat.$id);
    try {
      await deleteChat(chat.$id);

      const remainingChats = chats.filter(c => c.$id !== chat.$id);
      setChats(remainingChats);

      if (currentChatId === chat.$id) {
        if (remainingChats.length > 0) {
          const nextChat = remainingChats[0];
          setActiveChat(nextChat.$id);
          navigate(`/chat/${nextChat.$id}`);
        } else {
          setActiveChat(null);
          navigate('/chat');
        }
      }
    } catch (err) {
      console.error('Failed to delete chat', err);
      alert('Failed to delete chat. Please try again.');
    } finally {
      setDeletingChatId(null);
    }
  };

  const handleRenameChat = async (chat: ChatRecord) => {
    if (!chat?.$id || renamingChatId || deletingChatId || movingChatId) return;

    const currentTitle = (chat.title || 'Untitled Chat').trim();
    const nextTitle = window.prompt('Rename chat:', currentTitle);
    if (nextTitle === null) return;

    const trimmed = nextTitle.trim();
    if (!trimmed) {
      alert('Chat name cannot be empty.');
      return;
    }
    if (trimmed === currentTitle) return;

    setRenamingChatId(chat.$id);
    try {
      if (isLocalMode) {
        await updateLocalChat(chat.$id, { title: trimmed });
      } else {
        await databases.updateDocument(DB_ID, COLLECTIONS.chats, chat.$id, {
          title: trimmed,
        });
      }

      setChats(prev => prev.map(c =>
        c.$id === chat.$id ? { ...c, title: trimmed } : c
      ));
      setChatMenuOpenId(null);
    } catch (err) {
      console.error('Failed to rename chat', err);
      alert('Failed to rename chat. Please try again.');
    } finally {
      setRenamingChatId(null);
    }
  };

  const closeSidebarOnMobile = () => {
    if (typeof window === 'undefined') return;
    if (window.matchMedia('(max-width: 767px)').matches && isSidebarOpen) {
      toggleSidebar();
    }
  };

  const displayName = user?.name || user?.email?.split('@')[0] || 'User';
  const displayInitial = displayName.charAt(0).toUpperCase();

  return (
    <div className={cn(
      "fixed left-0 top-0 z-40 h-[100dvh] flex flex-col bg-[#0f0f0f] text-zinc-300 border-r border-white/10 transition-all duration-300 ease-out shrink-0 md:relative md:z-auto md:h-full",
      isSidebarOpen
        ? "translate-x-0 w-[82vw] max-w-[300px] md:w-[248px]"
        : "-translate-x-full w-[82vw] max-w-[300px] border-transparent md:translate-x-0 md:w-0 md:overflow-hidden"
    )}>
      <div className="p-4 flex items-center justify-between border-b border-white/5 whitespace-nowrap">
        <div className="flex items-center gap-3 px-2">
          <div className="w-8 h-8 bg-zinc-900 shadow-inner rounded-xl flex items-center justify-center text-emerald-400 border border-white/5">
            <BrainCircuit className="w-5 h-5" strokeWidth={1.5} />
          </div>
          <div>
            <h1 className="text-[14px] font-semibold text-zinc-100 tracking-tight leading-none mb-0.5">Second Brain</h1>
            <p className="text-[10px] font-medium text-emerald-500/80 uppercase tracking-wider">Premium Workspace</p>
          </div>
        </div>
        <button onClick={toggleSidebar} className="p-1.5 text-zinc-500 hover:text-white hover:bg-white/10 rounded-lg transition-colors" title="Collapse Sidebar">
          <PanelLeftClose className="w-5 h-5" strokeWidth={1.5} />
        </button>
      </div>

      <div className="p-4">
        <button
          onClick={handleNewChat}
          disabled={creatingChat}
          className="w-full flex items-center gap-2.5 bg-gradient-to-r from-white/8 to-white/4 hover:from-white/10 hover:to-white/6 border border-white/10 disabled:opacity-50 disabled:bg-white/5 disabled:border-transparent text-zinc-100 py-2.5 px-4 rounded-xl font-medium transition-all text-sm"
        >
          {creatingChat ? <Loader2 className="w-4 h-4 animate-spin" /> : <Plus className="w-4 h-4" />}
          New Chat
        </button>

        <div className="mt-3 space-y-1">
          <button
            onClick={() => navigate(currentChatId ? `/chat/${currentChatId}` : '/chat')}
            className={cn(
              "w-full flex items-center gap-2.5 px-3 py-2 rounded-xl text-sm transition-colors",
              isChatsView
                ? "bg-white/14 text-zinc-100"
                : "text-zinc-400 hover:text-zinc-200 hover:bg-white/5"
            )}
          >
            <MessageSquare className="w-4 h-4" strokeWidth={1.8} />
            Chats
          </button>
          <button
            onClick={() => navigate('/projects')}
            className={cn(
              "w-full flex items-center gap-2.5 px-3 py-2 rounded-xl text-sm transition-colors",
              isProjectsView
                ? "bg-white/14 text-zinc-100"
                : "text-zinc-400 hover:text-zinc-200 hover:bg-white/5"
            )}
          >
            <Folder className="w-4 h-4" strokeWidth={1.8} />
            Projects
          </button>
        </div>
      </div>

      <div className="flex-1 overflow-y-auto w-full flex flex-col custom-scrollbar">
        <div className="px-4 pb-4 flex-1 space-y-6 mt-4">
          <div>
            <div className="flex items-center justify-between mb-3 px-1">
              <span className="text-xs font-semibold text-zinc-500 uppercase tracking-wider">Projects</span>
              <button
                onClick={handleNewProject}
                className="text-zinc-500 hover:text-white transition-colors"
                title="New Project"
              >
                <Plus className="w-4 h-4" strokeWidth={2} />
              </button>
            </div>

            <div className="space-y-0.5">
              {loadingProjects ? (
                <p className="text-xs text-zinc-500 px-3 py-2">Loading projects...</p>
              ) : projects.length === 0 ? (
                <p className="text-xs text-zinc-500 px-3 py-2">No projects yet.</p>
              ) : projects.map(p => (
                <div
                  key={p.$id}
                  className={cn(
                    "w-full flex items-center gap-1 px-1 py-1 rounded-xl transition-all group",
                    activeProjectId === p.$id
                      ? "bg-white/14 shadow-sm"
                      : "hover:bg-white/5"
                  )}
                >
                  <button
                    onClick={() => {
                      setProjectMenuOpenId(null);
                      setActiveProject(p.$id);
                      navigate(`/projects/${p.$id}`);
                      closeSidebarOnMobile();
                    }}
                    className={cn(
                      "flex-1 min-w-0 flex items-center gap-3 px-2 py-1.5 rounded-lg text-sm text-left transition-all",
                      activeProjectId === p.$id
                        ? "text-white font-medium"
                        : "text-zinc-400 hover:text-zinc-200"
                    )}
                  >
                    <Folder className={cn("w-4 h-4 shrink-0 transition-colors", activeProjectId === p.$id ? "text-zinc-200" : "text-zinc-500 group-hover:text-zinc-400")} strokeWidth={activeProjectId === p.$id ? 2 : 1.5} />
                    <span className="truncate">{p.name}</span>
                  </button>
                  <div className="relative" data-sidebar-menu-root="true">
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        setChatMenuOpenId(null);
                        setProjectMenuOpenId((prev) => (prev === p.$id ? null : p.$id));
                      }}
                      className={cn(
                        "p-1.5 rounded-lg transition-all text-zinc-500 hover:text-zinc-200 hover:bg-white/10",
                        projectMenuOpenId === p.$id ? "opacity-100" : "opacity-70 hover:opacity-100"
                      )}
                      title="Project options"
                      aria-label="Project options"
                    >
                      <MoreVertical className="w-3.5 h-3.5" strokeWidth={2} />
                    </button>

                    {projectMenuOpenId === p.$id && (
                      <div className="absolute right-0 top-full mt-1 w-44 rounded-xl border border-white/10 bg-[#181817] shadow-2xl z-30 p-1.5">
                        <button
                          onClick={(e) => {
                            e.stopPropagation();
                            handleRenameProject(p);
                          }}
                          disabled={renamingProjectId === p.$id || deletingProjectId === p.$id}
                          className="w-full flex items-center gap-2 px-2 py-1.5 rounded-lg text-xs text-zinc-300 hover:text-white hover:bg-white/5 transition-colors"
                        >
                          {renamingProjectId === p.$id ? (
                            <Loader2 className="w-3.5 h-3.5 animate-spin" strokeWidth={2} />
                          ) : (
                            <Pencil className="w-3.5 h-3.5" strokeWidth={2} />
                          )}
                          Rename project
                        </button>
                        <div className="h-px bg-white/10 my-1" />
                        <button
                          onClick={(e) => {
                            e.stopPropagation();
                            setProjectMenuOpenId(null);
                            handleDeleteProject(p);
                          }}
                          disabled={deletingProjectId === p.$id || projects.length <= 1}
                          className={cn(
                            "w-full flex items-center gap-2 px-2 py-1.5 rounded-lg text-xs transition-colors",
                            projects.length <= 1
                              ? "text-zinc-500 cursor-not-allowed"
                              : "text-red-300 hover:text-red-200 hover:bg-red-500/10"
                          )}
                        >
                          {deletingProjectId === p.$id ? (
                            <Loader2 className="w-3.5 h-3.5 animate-spin" strokeWidth={2} />
                          ) : (
                            <Trash2 className="w-3.5 h-3.5" strokeWidth={2} />
                          )}
                          Delete project
                        </button>
                      </div>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div>
            <div className="flex items-center justify-between mb-3 px-1">
              <span className="text-xs font-semibold text-zinc-500 uppercase tracking-wider">Recent Chats</span>
            </div>
            <div className="space-y-0.5">
              {loading ? (
                <div className="flex items-center justify-center p-4">
                  <Loader2 className="w-4 h-4 animate-spin text-zinc-600" />
                </div>
              ) : chats.length === 0 ? (
                <p className="text-xs text-zinc-500 px-3 py-2">No chats yet.</p>
              ) : chats.map(c => (
                <div
                  key={c.$id}
                  className={cn(
                    "w-full flex items-center gap-1 px-1 py-1 rounded-xl transition-all group",
                    currentChatId === c.$id
                      ? "bg-white/14 shadow-sm"
                      : "hover:bg-white/5"
                  )}
                >
                  <button
                    onClick={() => {
                      if (c.project_id && c.project_id !== NO_PROJECT_ID) {
                        setActiveProject(c.project_id);
                      } else {
                        setActiveProject(null);
                      }
                      setActiveChat(c.$id);
                      navigate(`/chat/${c.$id}`);
                      closeSidebarOnMobile();
                    }}
                    className={cn(
                      "flex-1 min-w-0 flex items-center gap-3 px-2 py-1.5 rounded-lg text-sm text-left transition-all",
                      currentChatId === c.$id
                        ? "text-white font-medium"
                        : "text-zinc-400 hover:text-zinc-200"
                    )}
                  >
                    <MessageSquare className={cn("w-4 h-4 shrink-0 transition-colors", currentChatId === c.$id ? "text-blue-400" : "text-zinc-500 group-hover:text-zinc-400")} strokeWidth={currentChatId === c.$id ? 2 : 1.5} />
                    <div className="min-w-0 flex-1">
                      <span className="truncate block">{c.title || 'Untitled Chat'}</span>
                      <span className="truncate block text-[10px] text-zinc-500 mt-0.5">
                        {projectNameById.get(c.project_id ?? NO_PROJECT_ID) ?? 'No project'}
                      </span>
                    </div>
                  </button>
                  <div className="relative" data-sidebar-menu-root="true">
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        setProjectMenuOpenId(null);
                        setChatMenuOpenId((prev) => (prev === c.$id ? null : c.$id));
                      }}
                      className={cn(
                        "p-1.5 rounded-lg transition-all text-zinc-500 hover:text-zinc-200 hover:bg-white/10",
                        chatMenuOpenId === c.$id ? "opacity-100" : "opacity-70 hover:opacity-100"
                      )}
                      title="Chat options"
                      aria-label="Chat options"
                    >
                      <MoreVertical className="w-3.5 h-3.5" strokeWidth={2} />
                    </button>

                    {chatMenuOpenId === c.$id && (
                      <div className="absolute right-0 top-full mt-1 w-56 rounded-xl border border-white/10 bg-[#181817] shadow-2xl z-30 p-1.5">
                        <button
                          onClick={(e) => {
                            e.stopPropagation();
                            handleRenameChat(c);
                          }}
                          disabled={renamingChatId === c.$id}
                          className="w-full flex items-center gap-2 px-2 py-1.5 rounded-lg text-xs text-zinc-300 hover:text-white hover:bg-white/5 transition-colors"
                        >
                          {renamingChatId === c.$id ? (
                            <Loader2 className="w-3.5 h-3.5 animate-spin" strokeWidth={2} />
                          ) : (
                            <Pencil className="w-3.5 h-3.5" strokeWidth={2} />
                          )}
                          Rename chat
                        </button>
                        <div className="h-px bg-white/10 my-1" />
                        {c.project_id && c.project_id !== NO_PROJECT_ID && (
                          <>
                            <button
                              onClick={(e) => {
                                e.stopPropagation();
                                handleMoveChatToProject(c, NO_PROJECT_ID);
                              }}
                              disabled={movingChatId === c.$id}
                              className="w-full flex items-center gap-2 px-2 py-1.5 rounded-lg text-xs text-zinc-300 hover:text-white hover:bg-white/5 transition-colors"
                            >
                              Remove from project
                            </button>
                            <div className="h-px bg-white/10 my-1" />
                          </>
                        )}
                        <p className="px-2 py-1 text-[10px] uppercase tracking-[0.14em] text-zinc-500 font-semibold">
                          Add to project
                        </p>
                        <div className="max-h-36 overflow-y-auto custom-scrollbar space-y-0.5 pr-0.5">
                          {projects.map((project) => (
                            <button
                              key={`${c.$id}-${project.$id}`}
                              onClick={(e) => {
                                e.stopPropagation();
                                handleMoveChatToProject(c, project.$id);
                              }}
                              disabled={movingChatId === c.$id}
                              className={cn(
                                "w-full flex items-center justify-between gap-2 px-2 py-1.5 rounded-lg text-left text-xs transition-colors",
                                c.project_id === project.$id
                                  ? "bg-white/10 text-white"
                                  : "text-zinc-300 hover:bg-white/5 hover:text-white"
                              )}
                            >
                              <span className="truncate">{project.name}</span>
                              {c.project_id === project.$id && <Check className="w-3.5 h-3.5 text-emerald-400 shrink-0" strokeWidth={2} />}
                            </button>
                          ))}
                        </div>
                        <div className="h-px bg-white/10 my-1" />
                        <button
                          onClick={(e) => {
                            e.stopPropagation();
                            setChatMenuOpenId(null);
                            handleDeleteChat(c);
                          }}
                          disabled={deletingChatId === c.$id}
                          className="w-full flex items-center gap-2 px-2 py-1.5 rounded-lg text-xs text-red-300 hover:text-red-200 hover:bg-red-500/10 transition-colors"
                        >
                          {deletingChatId === c.$id ? (
                            <Loader2 className="w-3.5 h-3.5 animate-spin" strokeWidth={2} />
                          ) : (
                            <Trash2 className="w-3.5 h-3.5" strokeWidth={2} />
                          )}
                          Delete chat
                        </button>
                      </div>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>

      <div className="p-4 border-t border-white/10 space-y-1.5 shrink-0 pb-3">
        <div className="px-2 pt-2 pb-3">
          <p className="text-[10px] uppercase tracking-[0.18em] text-zinc-500 font-semibold">Developed by</p>
          <p className="text-[12px] font-medium text-amber-100/90 mt-1">Digital Dokan AI</p>
        </div>
        <button
          onClick={() => setIsThemeDark((prev) => !prev)}
          className="w-full flex items-center justify-between px-2 py-2 rounded-lg text-sm text-left text-zinc-300 hover:bg-white/5 transition-all"
        >
          <span className="inline-flex items-center gap-2.5">
            <Moon className="w-4 h-4 text-zinc-400" strokeWidth={1.9} />
            Theme
          </span>
          <span className={cn(
            'w-9 h-5 rounded-full p-0.5 transition-colors',
            isThemeDark ? 'bg-emerald-500/90' : 'bg-zinc-600'
          )}>
            <span className={cn(
              'block h-4 w-4 rounded-full bg-white transition-transform',
              isThemeDark ? 'translate-x-4' : 'translate-x-0'
            )} />
          </span>
        </button>
        <button
          onClick={() => {
            setActivePanel('settings');
            closeSidebarOnMobile();
          }}
          className="w-full flex items-center gap-2.5 px-2 py-2 rounded-lg text-sm text-left hover:bg-white/5 text-zinc-300 transition-all"
        >
          <Settings className="w-4 h-4 text-zinc-400" strokeWidth={1.9} />
          Settings
        </button>
        <button
          onClick={handleLogout}
          className="w-full flex items-center gap-2 justify-between bg-white/4 p-1.5 rounded-xl border border-white/10 hover:bg-white/8 transition-colors"
          title="Log Out"
        >
          <div className="flex-1 flex items-center gap-2.5 px-2 py-1 text-sm text-zinc-200 min-w-0">
            <div className="w-6 h-6 rounded-full bg-zinc-800 text-zinc-500 flex items-center justify-center font-semibold text-[10px] border border-white/10 shrink-0">
              {displayInitial}
            </div>
            <span className="flex-1 truncate text-xs font-medium">{displayName}</span>
          </div>
          <ArrowRight className="w-4 h-4 mr-2 shrink-0 text-zinc-500" strokeWidth={1.8} />
        </button>
      </div>
    </div>
  );
}
