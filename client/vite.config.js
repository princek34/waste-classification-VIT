import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// Relative base lets the exact same build run on Express (/), FastAPI (/), and Vercel
export default defineConfig({
  base: './',
  plugins: [react()],
})
