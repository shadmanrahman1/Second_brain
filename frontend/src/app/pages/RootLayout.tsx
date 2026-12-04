import React from 'react';
import { Outlet } from 'react-router-dom';

export function RootLayout() {
  return (
    <div className="font-sans w-full min-h-[100dvh] text-zinc-300 bg-[#0f0f0e]">
      <Outlet />
    </div>
  );
}
