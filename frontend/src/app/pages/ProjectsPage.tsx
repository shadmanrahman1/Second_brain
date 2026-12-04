import React, { useEffect, useMemo, useState } from 'react';
import { Search, Plus, MoreVertical, Trash2, FolderGit2, PanelLeft, Loader2 } from 'lucide-react';
import { useNavigate } from 'react-router-dom';
import { useChatStore } from '../store';
import { cn } from '../components/UI';
import { databases, ID, Query, DB_ID, COLLECTIONS } from '../../imports/appwrite';
import { deleteProject, listLocalProjects, createLocalProject } from '../../imports/api';

interface ProjectRecord {
  $id: string;
  name: string;
  $createdAt?: string;
  $updatedAt?: string;
}

function formatUpdatedAt(project: ProjectRecord): string {
  const raw = project.$updatedAt || project.$createdAt;
  if (!raw) return 'Updated recently';

  const updatedAt = new Date(raw).getTime();
  if (Number.isNaN(updatedAt)) return 'Updated recently';

  const now = Date.now();
  const diffDays = Math.max(0, Math.floor((now - updatedAt) / (1000 * 60 * 60 * 24)));
  if (diffDays === 0) return 'Updated today';
  if (diffDays === 1) return 'Updated 1 day ago';
  return `Updated ${diffDays} days ago`;
}

export function ProjectsPage() {
  const navigate = useNavigate();
  const { user, isLocalMode, activeProjectId, setActiveProject, isSidebarOpen, toggleSidebar } = useChatStore();

  const [projects, setProjects] = useState<ProjectRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [search, setSearch] = useState('');
  const [sortBy, setSortBy] = useState<'activity' | 'name'>('activity');
  const [creatingProject, setCreatingProject] = useState(false);
  const [deletingProjectId, setDeletingProjectId] = useState<string | null>(null);
  const [menuProjectId, setMenuProjectId] = useState<string | null>(null);

  useEffect(() => {
    if (!user) {
      setProjects([]);
      setLoading(false);
      return;
    }

    let cancelled = false;
    setLoading(true);

    if (isLocalMode) {
      listLocalProjects()
        .then((rows) => {
          if (cancelled) return;
          setProjects(rows.map((p) => ({
            $id: p.id,
            name: p.name,
            $createdAt: p.created_at,
            $updatedAt: p.updated_at,
          })));
        })
        .catch((err) => {
          console.error('Failed to load local projects list', err);
          if (!cancelled) setProjects([]);
        })
        .finally(() => {
          if (!cancelled) setLoading(false);
        });
      return () => { cancelled = true; };
    }

    databases.listDocuments(DB_ID, COLLECTIONS.projects, [
      Query.equal('user_id', user.$id),
      Query.orderDesc('$updatedAt'),
      Query.limit(100),
    ]).then((res) => {
      if (cancelled) return;
      setProjects(res.documents as unknown as ProjectRecord[]);
    }).catch((err) => {
      console.error('Failed to load projects list', err);
      if (!cancelled) setProjects([]);
    }).finally(() => {
      if (!cancelled) setLoading(false);
    });

    return () => {
      cancelled = true;
    };
  }, [user, isLocalMode]);

  useEffect(() => {
    if (!menuProjectId) return;

    const closeOnOutsideClick = (event: MouseEvent) => {
      const target = event.target as HTMLElement | null;
      if (!target?.closest('[data-project-menu-root="true"]')) {
        setMenuProjectId(null);
      }
    };

    document.addEventListener('mousedown', closeOnOutsideClick);
    return () => document.removeEventListener('mousedown', closeOnOutsideClick);
  }, [menuProjectId]);

  const filteredProjects = useMemo(() => {
    const q = search.trim().toLowerCase();
    let items = projects.filter((project) => {
      if (!q) return true;
      return project.name.toLowerCase().includes(q);
    });

    if (sortBy === 'name') {
      items = [...items].sort((a, b) => a.name.localeCompare(b.name));
    } else {
      items = [...items].sort((a, b) => {
        const aTime = new Date(a.$updatedAt || a.$createdAt || 0).getTime();
        const bTime = new Date(b.$updatedAt || b.$createdAt || 0).getTime();
        return bTime - aTime;
      });
    }

    return items;
  }, [projects, search, sortBy]);

  const handleCreateProject = async () => {
    if (!user || creatingProject) return;

    const name = prompt('Enter project name:');
    if (!name || !name.trim()) return;

    setCreatingProject(true);
    try {
      if (isLocalMode) {
        const created = await createLocalProject(name.trim());
        setProjects((prev) => [
          {
            $id: created.id,
            name: created.name,
            $createdAt: created.created_at,
            $updatedAt: created.updated_at,
          },
          ...prev,
        ]);
        setActiveProject(created.id);
        return;
      }
      const created = await databases.createDocument(DB_ID, COLLECTIONS.projects, ID.unique(), {
        user_id: user.$id,
        name: name.trim(),
      });

      setProjects((prev) => [created as unknown as ProjectRecord, ...prev]);
      setActiveProject(created.$id);
    } catch (err) {
      console.error('Failed to create project', err);
      alert('Failed to create project. Please try again.');
    } finally {
      setCreatingProject(false);
    }
  };

  const handleDeleteProject = async (project: ProjectRecord) => {
    if (!project?.$id || deletingProjectId) return;

    if (projects.length <= 1) {
      alert('At least one project is required.');
      return;
    }

    const shouldDelete = window.confirm(
      `Delete "${project.name}"? This permanently removes chats and files in this project.`
    );
    if (!shouldDelete) return;

    setDeletingProjectId(project.$id);
    try {
      const result = await deleteProject(project.$id);
      if (!result.project_deleted) throw new Error('Project delete not confirmed by backend');

      const remaining = projects.filter((p) => p.$id !== project.$id);
      setProjects(remaining);
      setMenuProjectId(null);

      if (activeProjectId === project.$id) {
        setActiveProject(remaining[0]?.$id ?? null);
      }
    } catch (err) {
      console.error('Failed to delete project', err);
      alert('Failed to delete project. Please try again.');
    } finally {
      setDeletingProjectId(null);
    }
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
          <h1 className="text-4xl font-semibold tracking-tight text-zinc-100">Projects</h1>
          <button
            onClick={handleCreateProject}
            disabled={creatingProject}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl border border-white/20 bg-white text-zinc-900 hover:bg-zinc-100 disabled:opacity-70 transition-colors text-sm font-semibold"
          >
            {creatingProject ? <Loader2 className="w-4 h-4 animate-spin" /> : <Plus className="w-4 h-4" />}
            New project
          </button>
        </div>

        <div className="mb-5">
          <div className="relative">
            <Search className="w-5 h-5 text-zinc-500 absolute left-4 top-1/2 -translate-y-1/2" />
            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search projects..."
              className="w-full h-14 rounded-2xl border border-white/10 bg-[#2a2a27]/50 pl-12 pr-4 text-lg text-zinc-100 placeholder:text-zinc-500 focus:outline-none focus:ring-2 focus:ring-white/20"
            />
          </div>
        </div>

        <div className="mb-6 flex justify-end">
          <label className="inline-flex items-center gap-3 text-zinc-400 text-sm">
            <span>Sort by</span>
            <select
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value as 'activity' | 'name')}
              className="h-10 rounded-xl border border-white/15 bg-[#2a2a27]/50 px-3 text-zinc-200 focus:outline-none"
            >
              <option value="activity">Activity</option>
              <option value="name">Name</option>
            </select>
          </label>
        </div>

        {loading ? (
          <div className="flex items-center justify-center py-14 text-zinc-500">
            <Loader2 className="w-5 h-5 animate-spin mr-2" /> Loading projects...
          </div>
        ) : filteredProjects.length === 0 ? (
          <div className="rounded-2xl border border-dashed border-white/15 p-12 text-center text-zinc-500">
            No projects found.
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            {filteredProjects.map((project) => (
              <button
                key={project.$id}
                onClick={() => {
                  setActiveProject(project.$id);
                  navigate(`/projects/${project.$id}`);
                }}
                className={cn(
                  "text-left rounded-2xl border border-white/10 bg-[#2a2a27]/30 p-6 transition-all hover:border-white/25 hover:bg-[#2a2a27]/50",
                  activeProjectId === project.$id && "border-emerald-500/40 shadow-[0_0_0_1px_rgba(16,185,129,0.25)]"
                )}
              >
                <div className="flex items-start justify-between gap-3">
                  <div className="min-w-0">
                    <div className="flex items-center gap-2 mb-1">
                      <FolderGit2 className="w-4 h-4 text-emerald-400" />
                      <p className="text-3xl font-semibold text-zinc-100 truncate">{project.name}</p>
                    </div>
                    <p className="text-base text-zinc-500 mt-6">{formatUpdatedAt(project)}</p>
                  </div>

                  <div className="relative" data-project-menu-root="true">
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        e.preventDefault();
                        setMenuProjectId((prev) => (prev === project.$id ? null : project.$id));
                      }}
                      className="p-1.5 rounded-lg text-zinc-500 hover:text-zinc-200 hover:bg-white/10"
                      title="Project options"
                    >
                      <MoreVertical className="w-4 h-4" />
                    </button>

                    {menuProjectId === project.$id && (
                      <div className="absolute right-0 top-full mt-2 z-30 w-40 rounded-xl border border-white/10 bg-[#181817] p-1.5 shadow-2xl">
                        <button
                          onClick={(e) => {
                            e.stopPropagation();
                            e.preventDefault();
                            handleDeleteProject(project);
                          }}
                          disabled={deletingProjectId === project.$id || projects.length <= 1}
                          className="w-full flex items-center gap-2 px-2 py-1.5 rounded-lg text-sm text-red-300 hover:bg-red-500/10 disabled:opacity-50"
                        >
                          {deletingProjectId === project.$id ? (
                            <Loader2 className="w-4 h-4 animate-spin" />
                          ) : (
                            <Trash2 className="w-4 h-4" />
                          )}
                          Delete
                        </button>
                      </div>
                    )}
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
