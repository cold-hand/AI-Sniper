import { describe, expect, it, vi } from "vitest";
import type { LoggerPort, ModmailPort, ScoringClientPort } from "./ports.js";
import { ScanPostUseCase } from "./scanPostUseCase.js";
import type { PostSubmission } from "../domain/types.js";

function makeLogger(): LoggerPort {
  return {
    info: vi.fn(),
    warn: vi.fn(),
    error: vi.fn(),
  };
}

const basePost: PostSubmission = {
  id: "t3_xyz789",
  subredditId: "t5_sub123",
  subredditName: "example",
  title: "My new essay",
  body: "This is a full-length text body for testing AI-Sniper.",
  permalink: "/r/example/comments/xyz789/my_new_essay/",
  authorName: "alice",
};

describe("ScanPostUseCase", () => {
  it("skips posts with empty text bodies without calling AI-Sniper or Modmail", async () => {
    const scoringClient: ScoringClientPort = { inspect: vi.fn() };
    const modmail: ModmailPort = { sendNotification: vi.fn() };
    const useCase = new ScanPostUseCase({ scoringClient, modmail, logger: makeLogger() });

    const outcome = await useCase.execute({ ...basePost, body: "   " });

    expect(outcome).toEqual({ status: "skipped_empty" });
    expect(scoringClient.inspect).not.toHaveBeenCalled();
    expect(modmail.sendNotification).not.toHaveBeenCalled();
  });

  it("skips posts when AI-Sniper returns null (422 text too short)", async () => {
    const scoringClient: ScoringClientPort = { inspect: vi.fn().mockResolvedValue(null) };
    const modmail: ModmailPort = { sendNotification: vi.fn() };
    const useCase = new ScanPostUseCase({ scoringClient, modmail, logger: makeLogger() });

    const outcome = await useCase.execute(basePost);

    expect(outcome).toEqual({ status: "skipped_too_short" });
    expect(scoringClient.inspect).toHaveBeenCalledWith(basePost.body);
    expect(modmail.sendNotification).not.toHaveBeenCalled();
  });

  it("does not send Modmail when both overall and estimated share are below 50%", async () => {
    const scoringClient: ScoringClientPort = {
      inspect: vi.fn().mockResolvedValue({
        aiLikelihood: 24.5,
        estimatedAiShare: 18.0,
        verdict: "unlikely",
      }),
    };
    const modmail: ModmailPort = { sendNotification: vi.fn() };
    const useCase = new ScanPostUseCase({ scoringClient, modmail, logger: makeLogger() });

    const outcome = await useCase.execute(basePost);

    expect(outcome.status).toBe("below_threshold");
    expect(modmail.sendNotification).not.toHaveBeenCalled();
  });

  it("sends Modmail when overall AI likelihood is >= 50%", async () => {
    const scoringClient: ScoringClientPort = {
      inspect: vi.fn().mockResolvedValue({
        aiLikelihood: 82.1,
        estimatedAiShare: 30.0,
        verdict: "likely",
      }),
    };
    const modmail: ModmailPort = {
      sendNotification: vi.fn().mockResolvedValue("conv_001"),
    };
    const useCase = new ScanPostUseCase({ scoringClient, modmail, logger: makeLogger() });

    const outcome = await useCase.execute(basePost);

    expect(outcome.status).toBe("alert_sent");
    if (outcome.status === "alert_sent") {
      expect(outcome.conversationId).toBe("conv_001");
      expect(outcome.decision.reasons).toEqual(["overall_likelihood"]);
    }
    expect(modmail.sendNotification).toHaveBeenCalledTimes(1);
    const [subId, alert] = vi.mocked(modmail.sendNotification).mock.calls[0];
    expect(subId).toBe("t5_sub123");
    expect(alert.bodyMarkdown).toContain("https://www.reddit.com/r/example/comments/xyz789/my_new_essay/");
    expect(alert.bodyMarkdown).toContain("82.1%");
    expect(alert.bodyMarkdown).toContain("30.0%");
    expect(alert.bodyMarkdown).toContain("likely to be AI generated");
  });

  it("sends Modmail when estimated AI share is >= 50% even if overall is below 50%", async () => {
    const scoringClient: ScoringClientPort = {
      inspect: vi.fn().mockResolvedValue({
        aiLikelihood: 35.0,
        estimatedAiShare: 58.6,
        verdict: "uncertain",
      }),
    };
    const modmail: ModmailPort = {
      sendNotification: vi.fn().mockResolvedValue("conv_002"),
    };
    const useCase = new ScanPostUseCase({ scoringClient, modmail, logger: makeLogger() });

    const outcome = await useCase.execute(basePost);

    expect(outcome.status).toBe("alert_sent");
    if (outcome.status === "alert_sent") {
      expect(outcome.decision.reasons).toEqual(["estimated_ai_share"]);
    }
    expect(modmail.sendNotification).toHaveBeenCalledTimes(1);
  });
});
