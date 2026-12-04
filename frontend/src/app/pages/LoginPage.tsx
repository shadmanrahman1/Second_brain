import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { account, appwriteConfigured } from '../../imports/appwrite';
import { useChatStore } from '../store';
import { BrainCircuit, Loader2 } from 'lucide-react';
import { Card } from '../components/UI';

export function LoginPage() {
  const navigate = useNavigate();
  const login = useChatStore(state => state.login);
  const loginLocal = useChatStore(state => state.loginLocal);

  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState('');
  const [isSignUp, setIsSignUp] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!appwriteConfigured) return;
    setIsLoading(true);
    setError('');

    try {
      if (isSignUp) {
        // Create account then session
        await account.create('unique()', email, password);
        await account.createEmailPasswordSession(email, password);
      } else {
        await account.createEmailPasswordSession(email, password);
      }

      // Get the user object after successful auth, then issue a JWT for the
      // backend (store.login refreshes setSessionJwt internally).
      const user = await account.get();
      await login(user);
      navigate('/chat');
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Authentication failed';
      setError(msg);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="flex h-[100dvh] w-full items-center justify-center bg-[#0f0f0e] relative overflow-hidden selection:bg-emerald-500/30 px-4 py-6">
      {/* Ambient background glow */}
      <div className="absolute top-0 right-1/4 w-[800px] h-[800px] bg-emerald-500/10 rounded-full blur-[120px] opacity-30 pointer-events-none" />
      <div className="absolute bottom-[-20%] left-[-10%] w-[600px] h-[600px] bg-blue-500/10 rounded-full blur-[100px] opacity-20 pointer-events-none" />

      <Card className="w-full max-w-md p-6 sm:p-8 border-white/5 bg-zinc-950/60 backdrop-blur-xl shadow-2xl relative z-10 transition-all duration-500 animate-in fade-in slide-in-from-bottom-8">
        <div className="flex flex-col items-center justify-center text-center mb-8 sm:mb-10">
          <div className="w-14 h-14 bg-zinc-900/80 backdrop-blur-md text-emerald-400 rounded-2xl flex items-center justify-center mb-5 border border-white/10 shadow-[0_0_20px_rgba(16,185,129,0.15)] ring-1 ring-white/5">
            <BrainCircuit className="w-7 h-7" strokeWidth={1.5} />
          </div>
          <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-white mb-2">Second Brain</h1>
          <p className="text-sm text-zinc-400">Discover your premium AI workspace</p>
        </div>

        <form onSubmit={handleSubmit} className="space-y-5">
          <div className="space-y-2">
            <label className="text-xs font-medium text-zinc-400 ml-1">Email Address</label>
            <input
              type="email"
              value={email}
              onChange={e => setEmail(e.target.value)}
              className="w-full bg-black/40 border border-white/10 rounded-xl px-4 py-3 text-sm text-white placeholder-zinc-600 focus:outline-none focus:border-emerald-500/50 focus:ring-1 focus:ring-emerald-500/50 transition-all"
              placeholder="you@company.com"
              required
              autoComplete="email"
            />
          </div>

          <div className="space-y-2">
            <label className="text-xs font-medium text-zinc-400 ml-1">Password</label>
            <input
              type="password"
              value={password}
              onChange={e => setPassword(e.target.value)}
              className="w-full bg-black/40 border border-white/10 rounded-xl px-4 py-3 text-sm text-white placeholder-zinc-600 focus:outline-none focus:border-emerald-500/50 focus:ring-1 focus:ring-emerald-500/50 transition-all"
              placeholder="••••••••"
              required
              autoComplete={isSignUp ? 'new-password' : 'current-password'}
            />
          </div>

          {error && (
            <div className="text-xs text-red-400 bg-red-500/10 border border-red-500/20 rounded-xl px-4 py-3 flex items-center gap-2">
              <span className="w-1.5 h-1.5 rounded-full bg-red-500 shrink-0" />
              {error}
            </div>
          )}

          <button
            type="submit"
            disabled={isLoading || !appwriteConfigured}
            className="w-full bg-white hover:bg-zinc-200 text-black disabled:bg-zinc-800 disabled:text-zinc-500 font-medium py-3 px-4 rounded-xl mt-4 transition-all shadow-[0_0_20px_rgba(255,255,255,0.1)] hover:shadow-[0_0_25px_rgba(255,255,255,0.15)] flex items-center justify-center gap-2"
          >
            {isLoading && <Loader2 className="w-4 h-4 animate-spin" />}
            {isLoading ? 'Please wait...' : isSignUp ? 'Create Account' : 'Sign In'}
          </button>
          {!appwriteConfigured && (
            <p className="text-xs text-zinc-400">Appwrite sign-in requires a configured project.</p>
          )}
        </form>

        <div className="mt-5 pt-5 border-t border-white/10 space-y-3">
          <button
            type="button"
            onClick={() => {
              loginLocal();
              navigate('/chat');
            }}
            data-testid="local-workspace-btn"
            className="w-full bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-500/35 text-emerald-200 font-medium py-3 px-4 rounded-xl transition-all flex items-center justify-center gap-2 text-sm"
          >
            Continue in Local Workspace (Local-First)
          </button>
          <p className="text-[11px] text-zinc-500 text-center">
            Runs locally with SQLite + FTS5 + CPU OCR. No cloud login or API key required.
          </p>
        </div>

        <div className="mt-6 text-center space-y-4">
          <button
            hidden={!appwriteConfigured}
            onClick={() => { setIsSignUp(!isSignUp); setError(''); }}
            className="text-xs font-medium text-zinc-500 hover:text-white transition-colors"
          >
            {isSignUp ? 'Already have an account? Sign in' : "Don't have an account? Sign up"}
          </button>

          <div className="flex items-center justify-center gap-2 text-[10px] text-zinc-700 uppercase tracking-widest font-mono">
            <span>Powered by Appwrite & FastAPI</span>
          </div>
        </div>
      </Card>
    </div>
  );
}
