import { describe, expect, it } from "vitest";
import { buildPostUrl, formatModmailAlert } from "./modmailFormatter.js";
import type { AlertDecision, InspectionScore, PostSubmission } from "./types.js";

const samplePost: PostSubmission = {
  id: "t3_abc123",
  subredditId: "t5_testsub",
  subredditName: "mycommunity",
  title: "Thoughts on modern productivity",
  body: "In today's fast-paced world...",
  permalink: "/r/mycommunity/comments/abc123/thoughts_on_modern_productivity/",
  authorName: "poster42",
};

describe("buildPostUrl", () => {
  it("prepends https://www.reddit.com to relative permalinks", () => {
    expect(buildPostUrl("/r/test/comments/123/hello/")).toBe(
      "https://www.reddit.com/r/test/comments/123/hello/",
    );
    expect(buildPostUrl("r/test/comments/123/hello/")).toBe(
      "https://www.reddit.com/r/test/comments/123/hello/",
    );
  });

  it("preserves already-absolute URLs", () => {
    expect(buildPostUrl("https://www.reddit.com/r/test/comments/123/")).toBe(
      "https://www.reddit.com/r/test/comments/123/",
    );
  });
});

describe("formatModmailAlert", () => {
  it("includes the full post URL, both scores, and states it is likely to be AI generated", () => {
    const score: InspectionScore = {
      aiLikelihood: 78.4,
      estimatedAiShare: 64.2,
      verdict: "likely",
    };
    const decision: AlertDecision = {
      shouldAlert: true,
      threshold: 50,
      reasons: ["overall_likelihood", "estimated_ai_share"],
    };

    const alert = formatModmailAlert(samplePost, score, decision);

    expect(alert.subject.length).toBeLessThanOrEqual(100);
    expect(alert.subject).toContain("78.4%");
    expect(alert.bodyMarkdown).toContain(
      "https://www.reddit.com/r/mycommunity/comments/abc123/thoughts_on_modern_productivity/",
    );
    expect(alert.bodyMarkdown).toContain("likely to be AI generated");
    expect(alert.bodyMarkdown).toContain("78.4%");
    expect(alert.bodyMarkdown).toContain("64.2%");
    expect(alert.bodyMarkdown).toContain("u/poster42");
  });

  it("displays N/A when estimatedAiShare is null", () => {
    const score: InspectionScore = {
      aiLikelihood: 55.0,
      estimatedAiShare: null,
      verdict: "uncertain",
    };
    const decision: AlertDecision = {
      shouldAlert: true,
      threshold: 50,
      reasons: ["overall_likelihood"],
    };

    const alert = formatModmailAlert({ ...samplePost, authorName: undefined }, score, decision);
    expect(alert.bodyMarkdown).toContain("Estimated AI Share:** N/A");
    expect(alert.bodyMarkdown).not.toContain("Author:");
  });
});
