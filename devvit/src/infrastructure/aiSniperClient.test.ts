import { describe, expect, it, vi } from "vitest";
import { HttpAiSniperClient, type FetchLike } from "./aiSniperClient.js";

describe("HttpAiSniperClient", () => {
  it("validates required constructor options", () => {
    expect(() => new HttpAiSniperClient({ endpointUrl: "", apiKey: "k" })).toThrow(/endpointUrl/);
    expect(() => new HttpAiSniperClient({ endpointUrl: "https://example.com", apiKey: " " })).toThrow(
      /apiKey/,
    );
  });

  it("POSTs text with x-api-key header and parses snake_case scores", async () => {
    const fetchFn: FetchLike = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => ({
        ai_likelihood: 74.5,
        estimated_ai_share: 61.2,
        verdict: "likely",
      }),
      text: async () => "",
    });

    const client = new HttpAiSniperClient({
      endpointUrl: "https://ai-sniper-gateway-abn9vxq1.ue.gateway.dev/ensemble/inspect",
      apiKey: "secret-key-123",
      fetchFn,
    });

    const result = await client.inspect("Sample post body");

    expect(fetchFn).toHaveBeenCalledWith(
      "https://ai-sniper-gateway-abn9vxq1.ue.gateway.dev/ensemble/inspect",
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "x-api-key": "secret-key-123",
        },
        body: JSON.stringify({ text: "Sample post body" }),
      },
    );
    expect(result).toEqual({
      aiLikelihood: 74.5,
      estimatedAiShare: 61.2,
      verdict: "likely",
    });
  });

  it("returns null when backend responds with HTTP 422 (text too short)", async () => {
    const fetchFn: FetchLike = vi.fn().mockResolvedValue({
      ok: false,
      status: 422,
      json: async () => ({ detail: "Text too short" }),
      text: async () => "Text too short",
    });

    const client = new HttpAiSniperClient({
      endpointUrl: "https://example.gateway.dev/ensemble/inspect",
      apiKey: "secret",
      fetchFn,
    });

    expect(await client.inspect("hi")).toBeNull();
  });

  it("throws a descriptive error on HTTP 500 or malformed payloads", async () => {
    const serverErrorFetch: FetchLike = vi.fn().mockResolvedValue({
      ok: false,
      status: 503,
      json: async () => ({}),
      text: async () => "upstream unavailable",
    });
    const client1 = new HttpAiSniperClient({
      endpointUrl: "https://example.gateway.dev/ensemble/inspect",
      apiKey: "secret",
      fetchFn: serverErrorFetch,
    });
    await expect(client1.inspect("hello")).rejects.toThrow(/HTTP 503: upstream unavailable/);

    const malformedFetch: FetchLike = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => ({ verdict: "likely" }),
      text: async () => "",
    });
    const client2 = new HttpAiSniperClient({
      endpointUrl: "https://example.gateway.dev/ensemble/inspect",
      apiKey: "secret",
      fetchFn: malformedFetch,
    });
    await expect(client2.inspect("hello")).rejects.toThrow(/missing numeric ai_likelihood/);
  });
});
