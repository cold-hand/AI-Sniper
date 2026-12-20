import { buildPostUrl } from "./modmailFormatter.js";
import type {
  AlertDecision,
  DiscordEmbedField,
  DiscordWebhookPayload,
  InspectionScore,
  PostSubmission,
  SlackWebhookPayload,
} from "./types.js";

const ALERT_EMBED_COLOR = 0xf43f5e; // AI-Sniper crimson-rose

function formatPercent(value: number): string {
  return `${value.toFixed(1)}%`;
}

/**
 * Formats a Discord incoming webhook payload with a rich embed containing the
 * post link, AI-Sniper scores, and likely-AI notice.
 */
export function formatDiscordAlert(
  post: PostSubmission,
  score: InspectionScore,
  decision: AlertDecision,
): DiscordWebhookPayload {
  const postUrl = buildPostUrl(post.permalink);
  const fields: DiscordEmbedField[] = [
    { name: "Overall AI Likelihood", value: formatPercent(score.aiLikelihood), inline: true },
    {
      name: "Estimated AI Share",
      value: score.estimatedAiShare !== null ? formatPercent(score.estimatedAiShare) : "N/A",
      inline: true,
    },
    { name: "Verdict", value: score.verdict, inline: true },
  ];

  if (post.authorName) {
    fields.push({ name: "Author", value: `u/${post.authorName}`, inline: true });
  }

  return {
    content: `AI-Sniper flagged a post in **r/${post.subredditName}** as likely to be AI generated.`,
    embeds: [
      {
        title: post.title || "(untitled)",
        url: postUrl,
        description: `This post is **likely to be AI generated** (crossed the ${formatPercent(decision.threshold)} alert threshold).\n${postUrl}`,
        color: ALERT_EMBED_COLOR,
        fields,
      },
    ],
  };
}

/**
 * Formats a Slack incoming webhook payload (Block Kit + plain-text fallback)
 * containing the post link, AI-Sniper scores, and likely-AI notice.
 */
export function formatSlackAlert(
  post: PostSubmission,
  score: InspectionScore,
  decision: AlertDecision,
): SlackWebhookPayload {
  const postUrl = buildPostUrl(post.permalink);
  const shareText =
    score.estimatedAiShare !== null ? formatPercent(score.estimatedAiShare) : "N/A";
  const authorSuffix = post.authorName ? ` by u/${post.authorName}` : "";

  const fallbackText =
    `AI-Sniper Alert (r/${post.subredditName}): "${post.title || "(untitled)"}"${authorSuffix} ` +
    `is likely to be AI generated (Overall: ${formatPercent(score.aiLikelihood)}, ` +
    `Estimated AI Share: ${shareText}). ${postUrl}`;

  const fields: Record<string, string>[] = [
    { type: "mrkdwn", text: `*Overall AI Likelihood:*\n${formatPercent(score.aiLikelihood)}` },
    { type: "mrkdwn", text: `*Estimated AI Share:*\n${shareText}` },
    { type: "mrkdwn", text: `*Verdict:*\n${score.verdict}` },
  ];

  if (post.authorName) {
    fields.push({ type: "mrkdwn", text: `*Author:*\nu/${post.authorName}` });
  }

  return {
    text: fallbackText,
    blocks: [
      {
        type: "header",
        text: {
          type: "plain_text",
          text: "AI-Sniper Alert: Likely AI-Generated Post",
        },
      },
      {
        type: "section",
        text: {
          type: "mrkdwn",
          text:
            `A new post in *r/${post.subredditName}* is *likely to be AI generated* ` +
            `(crossed the ${formatPercent(decision.threshold)} threshold).\n` +
            `*Post:* <${postUrl}|${post.title || "(untitled)"}>\n*URL:* ${postUrl}`,
        },
      },
      {
        type: "section",
        fields,
      },
    ],
  };
}
