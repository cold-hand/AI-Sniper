import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev server proxies the detection API to the FastAPI app. Default is the
// local scoring server; set API_TARGET to score against a remote box, e.g.
// $env:API_TARGET = "https://<instance>.vast.ai:<port>"  (PowerShell)
// API_TARGET=https://<instance>.vast.ai:<port>           (bash)
// The app serves CORS (CORS_ORIGINS, default *) so browser fetches reach it
// cross-origin even when bypassing the proxy... the proxy below still exists
// so a purely local run needs no CORS and no env vars.
const api = process.env.API_TARGET || "http://127.0.0.1:8755";

// Hardened against the "processing hung" stall: the FastAPI app closes idle
// keep-alive connections after ~5s, and vite's proxy agent could re-use a
// socket the backend had already closed - the browser request was swallowed
// and the fetch spun forever while the backend itself scored in ~2-5s.
// proxyTimeout fails a wedged request client-side at 90s; Connection: close
// removes the stale keep-alive socket reuse entirely.
const proxyRoute = {
  target: api,
  timeout: 90_000,
  proxyTimeout: 90_000,
  configure: (proxy) => {
    proxy.on("proxyReq", (proxyReq) => proxyReq.setHeader("Connection", "close"));
  },
};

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
