import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// 生产构建产物 dist/ 由 server.py 直接托管；开发期用 vite 代理到本机 8520
export default defineConfig({
  plugins: [react()],
  base: '/',
  server: {
    port: 5173,
    proxy: {
      '/api': 'http://127.0.0.1:8520',
      '/figures': 'http://127.0.0.1:8520',
      '/uploads': 'http://127.0.0.1:8520',
    },
  },
  build: { outDir: 'dist', emptyOutDir: true, chunkSizeWarningLimit: 900 },
})
