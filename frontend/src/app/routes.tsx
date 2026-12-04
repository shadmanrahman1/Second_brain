import { createBrowserRouter, redirect } from 'react-router-dom';
import { RootLayout } from './pages/RootLayout';
import { ChatLayout } from './pages/ChatLayout';
import { ChatPage } from './pages/ChatPage';
import { ProjectsPage } from './pages/ProjectsPage';
import { ProjectChatsPage } from './pages/ProjectChatsPage';
import { LoginPage } from './pages/LoginPage';
import { useChatStore } from './store';

const requireAuth = async () => {
  if (useChatStore.getState().isLoggedIn) return null;
  const authed = await useChatStore.getState().checkSession();
  if (!authed) return redirect('/login');
  return null;
};

const redirectAuthenticatedHome = async () => {
  const authed = useChatStore.getState().isLoggedIn
    || await useChatStore.getState().checkSession();
  if (!authed) return redirect('/login');

  const { activeChatId } = useChatStore.getState();
  if (activeChatId) return redirect(`/chat/${activeChatId}`);
  return redirect('/chat');
};

const redirectIfAlreadyAuthed = async () => {
  const authed = useChatStore.getState().isLoggedIn
    || await useChatStore.getState().checkSession();
  if (authed) return redirect('/chat');
  return null;
};

export const router = createBrowserRouter([
  {
    path: '/',
    Component: RootLayout,
    children: [
      {
        index: true,
        loader: redirectAuthenticatedHome,
      },
      {
        path: 'login',
        loader: redirectIfAlreadyAuthed,
        Component: LoginPage,
      },
      {
        path: 'chat',
        Component: ChatLayout,
        loader: requireAuth,
        children: [
          {
            index: true,
            Component: ChatPage,
          },
          {
            path: ':chatId',
            Component: ChatPage,
          },
        ],
      },
      {
        path: 'projects',
        Component: ChatLayout,
        loader: requireAuth,
        children: [
          {
            index: true,
            Component: ProjectsPage,
          },
          {
            path: ':projectId',
            Component: ProjectChatsPage,
          },
        ],
      },
    ],
  }
]);
