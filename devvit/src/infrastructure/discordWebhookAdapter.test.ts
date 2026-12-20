import { describe, expect, it, vi } from "vitest";
import type { FetchLike } from "./aiSniperClient.js";
import { DiscordWebhookAdapter } from "./discordWebhookAdapter.js";

const validUrl = "https://discord.com/api/webhooks/123456/secret-token";

describe("DiscordWebhookAdapter", () => {
  it("validates webhookUrl on construction", () => {
    expect(() => new DiscordWebhookAdapter({ webhookUrl: "" })).toThrow(/non-empty/);
    expect(() => new DiscordWebhookAdapter({ webhookUrl: "https://example.com/hook" })).toThrow(
      /discord\.com/,
    );
  });

  it("POSTs formatted embed JSON to the Discord webhook", async () => {
    const fetchFn: FetchLike = vi.fn().mockResolvedValue({
      ok: true,
      status: 204,
      json: async () => ({}),
      text: async () => "",
    });
    const adapter = new DiscordWebhookAdapter({ webhookUrl: validUrl, fetchFn });

    const ref = await adapter.notify(
      {
        id: "t3_abc",
        subredditId: "t5_sub",
        subredditName: "testsub",
        title: "AI Essay",
        body: "Body text",
        permalink: "/r/testsub/comments/abc/ai_essay/",
      },
      { aiLikelihood: 85.0, estimatedAiShare: 70.0, verdict: "likely" },
      { shouldAlert: true, threshold: 50, reasons: ["overall_likelihood", "estimated_ai_share"] },
    );

    expect(adapter.channel).toBe("discord");
    expect(ref).toBe("discord:204");
    expect(fetchFn).toHaveBeenCalledWith(
      validUrl,
      expect.objectContaining({
        method: "POST",
        headers: { "Content-Type": "application/json" },
      }),
    );
  });

  it("throws a descriptive error when Discord returns a non-OK status", async () => {
    const fetchFn: FetchLike = vi.fn().mockResolvedValue({
      ok: false,
      status: 400,
      json: async () => ({}),
      text: async () => "invalid webhook payload",
    });
    const adapter = new DiscordWebhookAdapter({ webhookUrl: validUrl, fetchFn });

    await expect(
      adapter.notify(
        {
          id: "t3_abc",
          subredditId: "t5_sub",
          subredditName: "testsub",
          title: "AI Essay",
          body: "Body text",
          permalink: "/r/testsub/comments/abc/ai_essay/",
        },
        { aiLikelihood: 85.0, estimatedAiShare: 70.0, verdict: "likely" },
        { shouldAlert: true, threshold: 50, reasons: ["overall_likelihood"] },
      ),
    ).rejects.toThrow(/Discord webhook failed with HTTP 400: invalid webhook payload/);
  });
});
