// @vitest-environment node
import { describe, expect, it, vi } from "vitest";
import { DEFAULT_API_TARGET, handleInspectPost } from "../functions/ensemble/inspect.js";

describe("Cloudflare Pages Function: POST /ensemble/inspect", () => {
  it("defaults API_TARGET to https://ai-sniper.mus.black and omits x-api-key when API_KEY is unset", async () => {
    const fetchFn = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ ai_likelihood: 12.0, verdict: "unlikely" }), { status: 200 }),
    );
    const res = await handleInspectPost(
      {
        request: new Request("https://pages.example/ensemble/inspect", {
          method: "POST",
          body: JSON.stringify({ text: "hello" }),
        }),
        env: {},
      },
      fetchFn,
    );

    expect(res.status).toBe(200);
    expect(fetchFn).toHaveBeenCalledWith(`${DEFAULT_API_TARGET}/ensemble/inspect`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: "hello" }),
    });
  });

  it("proxies body to API_TARGET with x-api-key header and returns upstream response", async () => {
    const upstreamPayload = { ai_likelihood: 87.3, verdict: "likely", estimated_ai_share: 43.8 };
    const fetchFn = vi.fn().mockResolvedValue(
      new Response(JSON.stringify(upstreamPayload), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );

    const res = await handleInspectPost(
      {
        request: new Request("https://pages.example/ensemble/inspect", {
          method: "POST",
          body: JSON.stringify({ text: "Sample post text" }),
        }),
        env: {
          API_TARGET: "https://custom.gateway.dev/",
          API_KEY: "secret-key-xyz",
        },
      },
      fetchFn,
    );

    expect(fetchFn).toHaveBeenCalledWith("https://custom.gateway.dev/ensemble/inspect", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "x-api-key": "secret-key-xyz",
      },
      body: JSON.stringify({ text: "Sample post text" }),
    });
    expect(res.status).toBe(200);
    expect(await res.json()).toEqual(upstreamPayload);
  });

  it("defaults API_TARGET to the GCP API Gateway URL when unset", async () => {
    const fetchFn = vi.fn().mockResolvedValue(new Response("{}", { status: 200 }));

    await handleInspectPost(
      {
        request: new Request("https://pages.example/ensemble/inspect", {
          method: "POST",
          body: JSON.stringify({ text: "hello" }),
        }),
        env: { API_KEY: "k" },
      },
      fetchFn,
    );

    expect(fetchFn).toHaveBeenCalledWith(
      `${DEFAULT_API_TARGET}/ensemble/inspect`,
      expect.any(Object),
    );
  });

  it("returns 502 JSON when upstream fetch throws", async () => {
    const fetchFn = vi.fn().mockRejectedValue(new Error("connection reset"));

    const res = await handleInspectPost(
      {
        request: new Request("https://pages.example/ensemble/inspect", {
          method: "POST",
          body: JSON.stringify({ text: "hello" }),
        }),
        env: { API_KEY: "k" },
      },
      fetchFn,
    );

    expect(res.status).toBe(502);
    expect(await res.json()).toEqual({
      detail: "Scoring backend unreachable: connection reset",
    });
  });
});
