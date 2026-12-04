import React, { useEffect, useRef, useState } from 'react';
import { useNavigate, useOutletContext, useParams } from 'react-router-dom';
import { ChatWindow } from '../components/ChatWindow';
import { useChatStore } from '../store';
import { Loader2 } from 'lucide-react';
import { databases, ID, DB_ID, COLLECTIONS, Query } from '../../imports/appwrite';
import { listLocalChats, createLocalChat } from '../../imports/api';

const NO_PROJECT_ID = '__no_project__';

export function ChatPage() {
  const navigate = useNavigate();
  const { chatId } = useParams();
  const { setActivePanel } = useOutletContext<{ setActivePanel: (panel: 'none' | 'pdf' | 'research' | 'settings') => void }>();
  const setActiveChat = useChatStore(state => state.setActiveChat);
  const setActiveProject = useChatStore(state => state.setActiveProject);
  const isLocalMode = useChatStore(state => state.isLocalMode);
  const user = useChatStore(state => state.user);
  const [resolvingChat, setResolvingChat] = useState(false);
  const [resolveError, setResolveError] = useState<string | null>(null);
  const hasResolvedRef = useRef(false);

  useEffect(() => {
    setActiveChat(chatId ?? null);
  }, [chatId, setActiveChat]);

  useEffect(() => {
    if (chatId || !user || hasResolvedRef.current) return;

    hasResolvedRef.current = true;
    setResolvingChat(true);
    setResolveError(null);

    const resolveInitialChat = async () => {
      try {
        // 1) Cheapest path: if the user had a chat open last session, jump
        // straight there. Skip the Appwrite roundtrip. If the persisted id
        // points at a chat that's since been deleted, the chat-history GET
        // inside ChatWindow will simply show an empty thread — recoverable.
        const persistedChatId = useChatStore.getState().activeChatId;
        if (persistedChatId) {
          navigate(`/chat/${persistedChatId}`, { replace: true });
          return;
        }

        // 2) Fall back to "most recent chat" from SQLite (local) or Appwrite.
        if (isLocalMode) {
          const localChats = await listLocalChats();
          const latestLocal = localChats[0];
          if (latestLocal?.id) {
            const projectId = latestLocal.project_id;
            setActiveProject(projectId && projectId !== NO_PROJECT_ID ? projectId : null);
            setActiveChat(latestLocal.id);
            navigate(`/chat/${latestLocal.id}`, { replace: true });
            return;
          }
          const created = await createLocalChat({
            project_id: NO_PROJECT_ID,
            title: 'New Chat',
          });
          setActiveProject(null);
          setActiveChat(created.id);
          navigate(`/chat/${created.id}`, { replace: true });
          return;
        }

        const existingChats = await databases.listDocuments(DB_ID, COLLECTIONS.chats, [
          Query.equal('user_id', user.$id),
          Query.orderDesc('$createdAt'),
          Query.limit(1),
        ]);

        const latestChat = existingChats.documents?.[0] as { $id: string; project_id?: string } | undefined;
        if (latestChat?.$id) {
          const projectId = latestChat.project_id;
          setActiveProject(projectId && projectId !== NO_PROJECT_ID ? projectId : null);
          setActiveChat(latestChat.$id);
          navigate(`/chat/${latestChat.$id}`, { replace: true });
          return;
        }

        const newChat = await databases.createDocument(DB_ID, COLLECTIONS.chats, ID.unique(), {
          project_id: NO_PROJECT_ID,
          user_id: user.$id,
          title: 'New Chat',
          model_used: 'groq/llama-3.3-70b-versatile',
        });

        setActiveProject(null);
        setActiveChat(newChat.$id);
        navigate(`/chat/${newChat.$id}`, { replace: true });
      } catch (err) {
        console.error('Failed to resolve initial chat route', err);
        setResolveError('Unable to open a chat right now. Please refresh and try again.');
      } finally {
        setResolvingChat(false);
      }
    };

    void resolveInitialChat();
  }, [chatId, user, isLocalMode, navigate, setActiveChat, setActiveProject]);

  if (!chatId) {
    return (
      <div className="flex-1 min-h-0 bg-[#1b1b1a] text-zinc-300 relative">
        <div className="absolute inset-0 pointer-events-none">
          <div className="absolute top-[20%] left-[22%] w-[320px] h-[320px] rounded-full bg-amber-500/5 blur-[120px]" />
          <div className="absolute bottom-[18%] right-[18%] w-[300px] h-[300px] rounded-full bg-indigo-500/5 blur-[120px]" />
        </div>

        <div className="relative z-10 h-full min-h-[100dvh] flex flex-col items-center justify-center gap-3 px-6 text-center">
          {resolvingChat && <Loader2 className="w-6 h-6 animate-spin text-zinc-400" strokeWidth={2} />}
          <p className="text-sm text-zinc-400">
            {resolvingChat ? 'Opening your chat...' : 'Preparing chat...'}
          </p>
          {resolveError && (
            <p className="text-xs text-red-400 max-w-md">{resolveError}</p>
          )}
        </div>
      </div>
    );
  }

  return (
    <ChatWindow
      chatId={chatId}
      onOpenPanel={setActivePanel}
    />
  );
}
