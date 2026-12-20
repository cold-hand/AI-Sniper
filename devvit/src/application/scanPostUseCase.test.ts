import { describe, expect, it, vi } from "vitest";
import type { AlertNotifierPort, LoggerPort, ScoringClientPort } from "./ports.js";
import { ScanPostUseCase } from "./scanPostUseCase.js";
import type { AlertChannel, PostSubmission } from "../domain/types.js";

function makeLogger(): LoggerPort {
  return {
    info: vi.fn(),
    warn: vi.fn(),
    error: vi.fn(),
  };
}

function makeNotifier(channel: AlertChannel, result: string | Error = `${channel}_ok`): AlertNotifierPort {
  return {
    channel,
    notify:
      result instanceof Error
        ? vi.fn().mockRejectedValue(result)
        : vi.fn().mockResolvedValue(result),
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
  it("skips posts with empty text bodies without calling AI-Sniper or notifiers", async () => {
    const scoringClient: ScoringClientPort = { inspect: vi.fn() };
    const modmail = makeNotifier("modmail");
    const useCase = new ScanPostUseCase({ scoringClient, notifiers: [modmail], logger: makeLogger() });

    const outcome = await useCase.execute({ ...basePost, body: "   " });

    expect(outcome).toEqual({ status: "skipped_empty" });
    expect(scoringClient.inspect).not.toHaveBeenCalled();
    expect(modmail.notify).not.toHaveBeenCalled();
  });

  it("skips posts when AI-Sniper returns null (422 text too short)", async () => {
    const scoringClient: ScoringClientPort = { inspect: vi.fn().mockResolvedValue(null) };
    const modmail = makeNotifier("modmail");
    const useCase = new ScanPostUseCase({ scoringClient, notifiers: [modmail], logger: makeLogger() });

    const outcome = await useCase.execute(basePost);

    expect(outcome).toEqual({ status: "skipped_too_short" });
    expect(scoringClient.inspect).toHaveBeenCalledWith(basePost.body);
    expect(modmail.notify).not.toHaveBeenCalled();
  });

  it("does not notify when both overall and estimated share are below threshold", async () => {
    const scoringClient: ScoringClientPort = {
      inspect: vi.fn().mockResolvedValue({
        aiLikelihood: 24.5,
        estimatedAiShare: 18.0,
        verdict: "unlikely",
      }),
    };
    const modmail = makeNotifier("modmail");
    const useCase = new ScanPostUseCase({ scoringClient, notifiers: [modmail], logger: makeLogger() });

    const outcome = await useCase.execute(basePost);

    expect(outcome.status).toBe("below_threshold");
    expect(modmail.notify).not.toHaveBeenCalled();
  });

  it("dispatches to all configured channels (Modmail, Discord, Slack) when overall >= 50%", async () => {
    const scoringClient: ScoringClientPort = {
      inspect: vi.fn().mockResolvedValue({
        aiLikelihood: 82.1,
        estimatedAiShare: 30.0,
        verdict: "likely",
      }),
    };
    const modmail = makeNotifier("modmail", "conv_001");
    const discord = makeNotifier("discord", "discord:204");
    const slack = makeNotifier("slack", "slack:200");
    const useCase = new ScanPostUseCase({
      scoringClient,
      notifiers: [modmail, discord, slack],
      logger: makeLogger(),
    });

    const outcome = await useCase.execute(basePost);

    expect(outcome.status).toBe("alert_sent");
    if (outcome.status === "alert_sent") {
      expect(outcome.decision.reasons).toEqual(["overall_likelihood"]);
      expect(outcome.deliveries).toEqual([
        { channel: "modmail", referenceId: "conv_001" },
        { channel: "discord", referenceId: "discord:204" },
        { channel: "slack", referenceId: "slack:200" },
      ]);
      expect(outcome.failures).toEqual([]);
    }
  });

  it("isolates per-channel failures so other selected channels still receive alerts", async () => {
    const scoringClient: ScoringClientPort = {
      inspect: vi.fn().mockResolvedValue({
        aiLikelihood: 35.0,
        estimatedAiShare: 58.6,
        verdict: "uncertain",
      }),
    };
    const discord = makeNotifier("discord", new Error("Discord 500"));
    const slack = makeNotifier("slack", "slack:200");
    const useCase = new ScanPostUseCase({
      scoringClient,
      notifiers: [discord, slack],
      logger: makeLogger(),
    });

    const outcome = await useCase.execute(basePost);

    expect(outcome.status).toBe("alert_sent");
    if (outcome.status === "alert_sent") {
      expect(outcome.deliveries).toEqual([{ channel: "slack", referenceId: "slack:200" }]);
      expect(outcome.failures).toHaveLength(1);
      expect(outcome.failures[0].channel).toBe("discord");
    }
  });

  it("returns alert_failed when every configured notifier fails", async () => {
    const scoringClient: ScoringClientPort = {
      inspect: vi.fn().mockResolvedValue({
        aiLikelihood: 90.0,
        estimatedAiShare: 85.0,
        verdict: "likely",
      }),
    };
    const discord = makeNotifier("discord", new Error("Discord 500"));
    const useCase = new ScanPostUseCase({
      scoringClient,
      notifiers: [discord],
      logger: makeLogger(),
    });

    const outcome = await useCase.execute(basePost);
    expect(outcome.status).toBe("alert_failed");
  });
});
