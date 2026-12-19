import { describe, expect, it, vi } from "vitest";
import { DevvitModmailAdapter, type DevvitModMailClient } from "./redditModmailAdapter.js";

describe("DevvitModmailAdapter", () => {
  it("delegates to createModNotification with subredditId, subject, and bodyMarkdown", async () => {
    const modMailClient: DevvitModMailClient = {
      createModNotification: vi.fn().mockResolvedValue("conv_999"),
    };
    const adapter = new DevvitModmailAdapter(modMailClient);

    const conversationId = await adapter.sendNotification("t5_mySub", {
      subject: "AI-Sniper Alert",
      bodyMarkdown: "Post is likely AI generated.",
    });

    expect(conversationId).toBe("conv_999");
    expect(modMailClient.createModNotification).toHaveBeenCalledWith({
      subredditId: "t5_mySub",
      subject: "AI-Sniper Alert",
      bodyMarkdown: "Post is likely AI generated.",
    });
  });
});
