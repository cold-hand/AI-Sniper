import type { AlertDecision, InspectionScore, ModmailAlert, PostSubmission } from "./types.js";

const REDDIT_ORIGIN = "https://www.reddit.com";
const MAX_MODMAIL_SUBJECT_LENGTH = 100;

/**
 * Resolves a Reddit permalink (relative or absolute) to a full https URL.
 */
export function buildPostUrl(permalink: string): string {
  const trimmed = permalink.trim();
  if (/^https?:\/\//i.test(trimmed)) {
    return trimmed;
  }
  const normalizedPath = trimmed.startsWith("/") ? trimmed : `/${trimmed}`;
  return `${REDDIT_ORIGIN}${normalizedPath}`;
}

function formatPercent(value: number): string {
  return `${value.toFixed(1)}%`;
}

/**
 * Formats the Modmail notification sent to moderators when a post crosses the
 * AI-likelihood or estimated-AI-share threshold.
 */
export function formatModmailAlert(
  post: PostSubmission,
  score: InspectionScore,
  decision: AlertDecision,
): ModmailAlert {
  const peakScore =
    score.estimatedAiShare !== null
      ? Math.max(score.aiLikelihood, score.estimatedAiShare)
      : score.aiLikelihood;

  const rawSubject = `AI-Sniper Alert: Post likely AI-generated (${formatPercent(peakScore)})`;
  const subject =
    rawSubject.length > MAX_MODMAIL_SUBJECT_LENGTH
      ? rawSubject.slice(0, MAX_MODMAIL_SUBJECT_LENGTH)
      : rawSubject;

  const postUrl = buildPostUrl(post.permalink);
  const shareLine =
    score.estimatedAiShare !== null
      ? `- **Estimated AI Share:** ${formatPercent(score.estimatedAiShare)}`
      : `- **Estimated AI Share:** N/A`;

  const lines: string[] = [
    `A new post in **r/${post.subredditName}** was scanned by **AI-Sniper** and is **likely to be AI generated** (crossed the ${formatPercent(decision.threshold)} alert threshold).`,
    "",
    `**Post:** ${post.title || "(untitled)"}`,
    `**URL:** ${postUrl}`,
  ];

  if (post.authorName) {
    lines.push(`**Author:** u/${post.authorName}`);
  }

  lines.push(
    "",
    "### AI-Sniper Scores",
    `- **Overall AI Likelihood:** ${formatPercent(score.aiLikelihood)}`,
    shareLine,
    `- **Verdict:** ${score.verdict}`,
  );

  return {
    subject,
    bodyMarkdown: lines.join("\n"),
  };
}
