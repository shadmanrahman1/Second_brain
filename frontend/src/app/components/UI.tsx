import React from 'react';
import { clsx, type ClassValue } from 'clsx';
import { twMerge } from 'tailwind-merge';

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export function Badge({ children, className, variant = 'default' }: { children: React.ReactNode, className?: string, variant?: 'default' | 'outline' | 'green' | 'blue' | 'amber' | 'red' | 'purple' }) {
  const variants = {
    default: 'bg-[#2a2a27]/80 text-zinc-100 border border-white/10',
    outline: 'border border-white/15 text-zinc-300',
    green: 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/20',
    blue: 'bg-blue-500/10 text-blue-400 border border-blue-500/20',
    amber: 'bg-amber-500/10 text-amber-400 border border-amber-500/20',
    red: 'bg-red-500/10 text-red-400 border border-red-500/20',
    purple: 'bg-purple-500/10 text-purple-400 border border-purple-500/20',
  };

  return (
    <span className={cn("inline-flex items-center px-2 py-0.5 rounded-full text-xs font-medium", variants[variant], className)}>
      {children}
    </span>
  );
}

export function Tag({ children, className, icon: Icon }: { children: React.ReactNode, className?: string, icon?: React.ElementType }) {
  return (
    <span className={cn("inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-[#2a2a27]/55 hover:bg-[#2a2a27]/80 border border-white/10 text-xs font-mono text-zinc-300 transition-colors cursor-pointer", className)}>
      {Icon && <Icon className="w-3.5 h-3.5" />}
      {children}
    </span>
  );
}

export function Card({ children, className }: { children: React.ReactNode, className?: string }) {
  return (
    <div className={cn("bg-[#1f1f1d]/75 border border-white/10 rounded-xl overflow-hidden", className)}>
      {children}
    </div>
  );
}

export function SectionTitle({ children, className }: { children: React.ReactNode, className?: string }) {
  return (
    <h3 className={cn("text-xs font-semibold text-zinc-400 uppercase tracking-wider mb-3", className)}>
      {children}
    </h3>
  );
}

export function ModeToggle({ modes, activeMode, onChange }: { modes: { id: string, label: string, icon?: React.ElementType }[], activeMode: string, onChange: (id: string) => void }) {
  return (
    <div className="flex bg-[#1f1f1d]/75 border border-white/10 rounded-lg p-1 overflow-x-auto max-w-[70vw] sm:max-w-none">
      {modes.map((mode) => (
        <button
          key={mode.id}
          onClick={() => onChange(mode.id)}
          className={cn(
            "flex items-center gap-1.5 sm:gap-2 px-2 sm:px-3 py-1.5 rounded-md text-xs sm:text-sm font-medium transition-colors whitespace-nowrap",
            activeMode === mode.id
              ? "bg-[#2a2a27]/90 text-zinc-100 shadow-sm"
              : "text-zinc-400 hover:text-zinc-200 hover:bg-white/5"
          )}
        >
          {mode.icon && <mode.icon className="w-4 h-4 shrink-0" />}
          <span className="hidden sm:inline">{mode.label}</span>
        </button>
      ))}
    </div>
  );
}
