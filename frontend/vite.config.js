import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev server forwards /api/* to the FastAPI backend so the client can use
// relative URLs in development (no CORS). In production the nginx container
// performs the same proxy, so the built app stays deployment-agnostic.
const API_TARGET = process.env.VITE_API_BASE_URL || "http://localhost:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: API_TARGET,
        changeOrigin: true,
      },
    },
  },
});
