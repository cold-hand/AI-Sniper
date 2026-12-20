import { describe, expect, it, vi } from "vitest";
import { DevvitModmailAdapter, type DevvitModMailClient } from "./redditModmailAdapter.js";

describe("DevvitModmailAdapter", () => {
  it("formats and delegates to createModNotification with subredditId, subject, and bodyMarkdown", async () => {
    const modMailClient: DevvitModMailClient = {
      createModNotification: vi.fn().mockResolvedValue("conv_999"),
    };
    const adapter = new DevvitModmailAdapter(modMailClient);

    const conversationId = await adapter.notify(
      {
        id: "t3_1",
        subredditId: "t5_mySub",
        subredditName: "mySub",
        title: "Test Post",
        body: "Some text",
        permalink: "/r/mySub/comments/1/test_post/",
        authorName: "alice",
      },
      { aiLikelihood: 77.0, estimatedAiShare: 61.5, verdict: "likely" },
      { shouldAlert: true, threshold: 50, reasons: ["overall_likelihood", "estimated_ai_share"] },
    );

    expect(adapter.channel).toBe("modmail");
    expect(conversationId).toBe("conv_999");
    expect(modMailClient.createModNotification).toHaveBeenCalledTimes(1);
    const call = vi.mocked(modMailClient.createModNotification).mock.calls[0][0];
    expect(call.subredditId).toBe("t5_mySub");
    expect(call.subject).toContain("77.0%");
    expect(call.bodyMarkdown).toContain("https://www.reddit.com/r/mySub/comments/1/test_post/");
  });
});
