import { describe, expect, it } from "vitest";
import type { AlertDecision, InspectionScore, PostSubmission } from "./types.js";
import { formatDiscordAlert, formatSlackAlert } from "./webhookFormatters.js";

const samplePost: PostSubmission = {
  id: "t3_abc123",
  subredditId: "t5_sub1",
  subredditName: "mycommunity",
  title: "Essay on AI",
  body: "In today's rapidly evolving landscape...",
  permalink: "/r/mycommunity/comments/abc123/essay_on_ai/",
  authorName: "writer99",
};

const sampleScore: InspectionScore = {
  aiLikelihood: 81.2,
  estimatedAiShare: 67.5,
  verdict: "likely",
};

const sampleDecision: AlertDecision = {
  shouldAlert: true,
  threshold: 50,
  reasons: ["overall_likelihood", "estimated_ai_share"],
};

describe("formatDiscordAlert", () => {
  it("builds a Discord embed with post URL, scores, author, and likely-AI notice", () => {
    const payload = formatDiscordAlert(samplePost, sampleScore, sampleDecision);

    expect(payload.content).toContain("r/mycommunity");
    expect(payload.content).toContain("likely to be AI generated");
    expect(payload.embeds).toHaveLength(1);

    const [embed] = payload.embeds;
    expect(embed.title).toBe("Essay on AI");
    expect(embed.url).toBe("https://www.reddit.com/r/mycommunity/comments/abc123/essay_on_ai/");
    expect(embed.description).toContain("likely to be AI generated");
    expect(embed.fields).toEqual([
      { name: "Overall AI Likelihood", value: "81.2%", inline: true },
      { name: "Estimated AI Share", value: "67.5%", inline: true },
      { name: "Verdict", value: "likely", inline: true },
      { name: "Author", value: "u/writer99", inline: true },
    ]);
  });

  it("handles null estimatedAiShare and missing author", () => {
    const payload = formatDiscordAlert(
      { ...samplePost, authorName: undefined },
      { ...sampleScore, estimatedAiShare: null },
      sampleDecision,
    );
    expect(payload.embeds[0].fields).toEqual([
      { name: "Overall AI Likelihood", value: "81.2%", inline: true },
      { name: "Estimated AI Share", value: "N/A", inline: true },
      { name: "Verdict", value: "likely", inline: true },
    ]);
  });
});

describe("formatSlackAlert", () => {
  it("builds a Slack Block Kit payload and fallback text with post URL and scores", () => {
    const payload = formatSlackAlert(samplePost, sampleScore, sampleDecision);

    expect(payload.text).toContain("likely to be AI generated");
    expect(payload.text).toContain("81.2%");
    expect(payload.text).toContain("67.5%");
    expect(payload.text).toContain("https://www.reddit.com/r/mycommunity/comments/abc123/essay_on_ai/");
    expect(payload.blocks).toHaveLength(3);
  });
});
