/**
 * Purpose: Vite configuration for the PageSage AI React frontend.
 *
 * Proxies `/api` requests to the local FastAPI backend during `npm run dev`
 * and builds a self-contained static bundle into `frontend/dist` served directly
 * by FastAPI on `http://127.0.0.1:8000`.
 */

import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
      },
    },
  },
  build: {
    outDir: "dist",
    emptyOutDir: true,
  },
});
