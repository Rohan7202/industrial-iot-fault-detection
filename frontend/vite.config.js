import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// VITE_API_BASE_URL is injected at build time. On Render set it to the deployed
// Web Service URL, e.g. https://fault-detection-api.onrender.com
export default defineConfig({
  plugins: [react()],
  server: {
    host: '0.0.0.0',
    port: 5173,
    // Dev-only: allow proxied/forwarded preview hosts (sandbox previews,
    // tunnels). This has no effect on the production build served by Render.
    allowedHosts: ['.e2b.app', '.onrender.com', 'localhost', '127.0.0.1'],
    // Dev-only proxy so the browser can use relative /api paths locally.
    proxy: {
      '/api': {
        target: process.env.VITE_PROXY_TARGET || 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
  preview: {
    host: '0.0.0.0',
    port: 4173,
  },
  build: {
    outDir: 'dist',
    sourcemap: false,
    // Recharts + d3 is ~550 kB minified on its own; it is isolated in its own
    // chunk so this is a known, bounded cost rather than a regression signal.
    chunkSizeWarningLimit: 700,
    rollupOptions: {
      output: {
        // Recharts + d3 is the bulk of the bundle; split it so the initial
        // paint is not blocked by the charting library.
        manualChunks: {
          charts: ['recharts'],
          react: ['react', 'react-dom'],
        },
      },
    },
  },
})
