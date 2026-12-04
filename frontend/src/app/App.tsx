import { RouterProvider } from 'react-router-dom';
import { Toaster } from 'sonner';
import { router } from './routes';

export default function App() {
  return (
    <>
      <RouterProvider router={router} />
      {/*
        Single global toast outlet. Themed to match the dark surface so the
        toasts feel native, not bolted on. `closeButton` keeps them dismissable;
        `richColors` keys success/error/warning styling off the toast variant.
      */}
      <Toaster
        position="bottom-right"
        theme="dark"
        richColors
        closeButton
        expand
        duration={3500}
        toastOptions={{
          style: {
            background: '#1b1b1a',
            border: '1px solid rgba(255,255,255,0.10)',
            color: '#e4e4e7',
          },
        }}
      />
    </>
  );
}
