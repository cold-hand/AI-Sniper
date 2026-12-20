import { describe, expect, it, vi } from "vitest";
import type { FetchLike } from "./aiSniperClient.js";
import { SlackWebhookAdapter } from "./slackWebhookAdapter.js";

const validUrl = "https://hooks.slack.com/services/test-workspace/test-channel/test-token";

describe("SlackWebhookAdapter", () => {
  it("validates webhookUrl on construction", () => {
    expect(() => new SlackWebhookAdapter({ webhookUrl: "" })).toThrow(/non-empty/);
    expect(() => new SlackWebhookAdapter({ webhookUrl: "https://example.com/hook" })).toThrow(
      /hooks\.slack\.com/,
    );
  });

  it("POSTs formatted Block Kit JSON to the Slack webhook", async () => {
    const fetchFn: FetchLike = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => ({}),
      text: async () => "ok",
    });
    const adapter = new SlackWebhookAdapter({ webhookUrl: validUrl, fetchFn });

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

    expect(adapter.channel).toBe("slack");
    expect(ref).toBe("slack:200");
    expect(fetchFn).toHaveBeenCalledWith(
      validUrl,
      expect.objectContaining({
        method: "POST",
        headers: { "Content-Type": "application/json" },
      }),
    );
  });

  it("throws a descriptive error when Slack returns a non-OK status", async () => {
    const fetchFn: FetchLike = vi.fn().mockResolvedValue({
      ok: false,
      status: 403,
      json: async () => ({}),
      text: async () => "invalid_token",
    });
    const adapter = new SlackWebhookAdapter({ webhookUrl: validUrl, fetchFn });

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
    ).rejects.toThrow(/Slack webhook failed with HTTP 403: invalid_token/);
  });
});
