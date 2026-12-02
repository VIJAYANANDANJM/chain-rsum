import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// Dev server: the React app on :5173 proxies /api to the FastAPI backend on :8000.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: {
      // Backend address; override with CHAINRSUM_API, e.g. CHAINRSUM_API=http://127.0.0.1:8001
      "/api": { target: process.env.CHAINRSUM_API ?? "http://127.0.0.1:8000", changeOrigin: true },
    },
  },
});
