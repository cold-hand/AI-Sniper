import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

// Dev server proxies the detection API to the FastAPI app (or an API Gateway
// in front of it). API_TARGET and optional API_KEY resolve in priority order:
// real env (PowerShell $env:... / bash export), then frontend/.env or
// frontend/.env.local (gitignored), then defaults. loadEnv with an empty prefix
// pulls ALL vars from the frontend .env files (vite only exposes VITE_-prefixed
// ones, and only after the config has already been evaluated).
const env = loadEnv("development", process.cwd(), "");
const api = process.env.API_TARGET || env.API_TARGET || "http://127.0.0.1:8755";
const apiKey = process.env.API_KEY || env.API_KEY || "";

// Hardened against the "processing hung" stall: the FastAPI app closes idle
// keep-alive connections after ~5s, and vite's proxy agent could re-use a
// socket the backend had already closed - the browser request was swallowed
// and the fetch spun forever while the backend itself scored in ~2-5s.
// proxyTimeout fails a wedged request client-side at 90s; Connection: close
// removes the stale keep-alive socket reuse entirely.
export function buildProxyRoute({ target, apiKey: key = "" }) {
  return {
    target,
    // Remote targets require a rewritten Host header (otherwise the upstream
    // CDN sees Host: 127.0.0.1:5173 and answers 403 - Cloudflare does).
    changeOrigin: true,
    timeout: 90_000,
    proxyTimeout: 90_000,
    configure: (proxy) => {
      proxy.on("proxyReq", (proxyReq) => {
        proxyReq.setHeader("Connection", "close");
        if (key) {
          proxyReq.setHeader("x-api-key", key);
        }
      });
    },
  };
}

const proxyRoute = buildProxyRoute({ target: api, apiKey });

export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1", // pin IPv4 loopback - default binds ::1 only and 127.0.0.1 gets refused
    allowedHosts: true, // the UI is shared via tunnels whose hostnames rotate (ngrok/cloudflare) - allow any Host
    proxy: {
      "/layer1": proxyRoute,
      "/layer2": proxyRoute,
      "/ensemble": proxyRoute,
    },
  },
  test: {
    environment: "jsdom",
    globals: true,
  },
});
