// @vitest-environment node
import { describe, expect, it, vi } from "vitest";
import config, { buildProxyRoute } from "../vite.config.js";

// Locks in the proxy hardening against the "processing hung" class of stall:
// vite's proxy agent reusing a keep-alive socket the backend had closed,
// which swallowed browser requests while the backend itself stayed fast.
describe("vite proxy hardening", () => {
  it("gives every API route timeouts so a wedged upstream errors instead of spinning forever", () => {
    for (const route of ["/layer1", "/layer2", "/ensemble"]) {
      const opts = config.server.proxy[route];
      expect(opts, `${route} must be an options object, not the string shorthand`).toBeTypeOf("object");
      expect(opts.proxyTimeout, `${route} proxyTimeout`).toBeGreaterThan(0);
      expect(opts.timeout, `${route} timeout`).toBeGreaterThan(0);
      expect(opts.changeOrigin, `${route} rewrites Host for remote targets (CDN 403 without it)`).toBe(true);
      expect(typeof opts.configure, `${route} configure hook`).toBe("function");
    }
  });

  it("sets Connection: close on proxied requests so closed backend sockets are never reused", () => {
    const setHeader = vi.fn();
    const events = {};
    const proxy = { on: (event, fn) => { events[event] = fn; } };
    // All routes share one options object; exercise the ensemble hook.
    config.server.proxy["/ensemble"].configure(proxy);
    events.proxyReq({ setHeader });
    expect(setHeader).toHaveBeenCalledWith("Connection", "close");
  });

  it("attaches x-api-key on proxied requests when apiKey is configured", () => {
    const setHeader = vi.fn();
    const events = {};
    const proxy = { on: (event, fn) => { events[event] = fn; } };
    const route = buildProxyRoute({ target: "https://example.gateway.dev", apiKey: "test-key-123" });
    route.configure(proxy);
    events.proxyReq({ setHeader });
    expect(setHeader).toHaveBeenCalledWith("Connection", "close");
    expect(setHeader).toHaveBeenCalledWith("x-api-key", "test-key-123");
  });

  it("omits x-api-key on proxied requests when apiKey is empty", () => {
    const setHeader = vi.fn();
    const events = {};
    const proxy = { on: (event, fn) => { events[event] = fn; } };
    const route = buildProxyRoute({ target: "http://127.0.0.1:8755", apiKey: "" });
    route.configure(proxy);
    events.proxyReq({ setHeader });
    expect(setHeader).toHaveBeenCalledWith("Connection", "close");
    expect(setHeader).not.toHaveBeenCalledWith("x-api-key", expect.anything());
  });
});
