import type { AlertChannel, AlertDecision, AlertTriggerReason, InspectionScore } from "./types.js";

export const DEFAULT_ALERT_THRESHOLD = 50;
export const MIN_ALERT_THRESHOLD = 1;
export const MAX_ALERT_THRESHOLD = 100;
export const MAX_TEXT_LENGTH = 40_000;
export const DEFAULT_ALERT_CHANNELS: readonly AlertChannel[] = ["modmail"];

const VALID_CHANNELS = new Set<AlertChannel>(["modmail", "discord", "slack"]);
const DISCORD_WEBHOOK_PREFIX = "https://discord.com/api/webhooks/";
const SLACK_WEBHOOK_PREFIX = "https://hooks.slack.com/services/";

/**
 * Validates a moderator-configured sensitivity threshold percentage (1-100).
 * Returns an error message string if invalid, or undefined when valid
 * (matches Devvit's SettingField.onValidate contract).
 */
export function validateAlertThreshold(value: number | undefined): string | undefined {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return `Sensitivity threshold must be a number between ${MIN_ALERT_THRESHOLD} and ${MAX_ALERT_THRESHOLD}.`;
  }
  if (value < MIN_ALERT_THRESHOLD || value > MAX_ALERT_THRESHOLD) {
    return `Sensitivity threshold must be between ${MIN_ALERT_THRESHOLD}% and ${MAX_ALERT_THRESHOLD}%.`;
  }
  return undefined;
}

/**
 * Resolves a configured threshold to a safe value, falling back to DEFAULT_ALERT_THRESHOLD (50%).
 */
export function resolveAlertThreshold(value: number | undefined): number {
  return validateAlertThreshold(value) === undefined ? (value as number) : DEFAULT_ALERT_THRESHOLD;
}

/**
 * Validates an optional Discord incoming webhook URL (must use discord.com to match devvit.json).
 */
export function validateDiscordWebhookUrl(value: string | undefined): string | undefined {
  const trimmed = value?.trim() ?? "";
  if (!trimmed) return undefined;
  if (!trimmed.startsWith(DISCORD_WEBHOOK_PREFIX) || trimmed.length <= DISCORD_WEBHOOK_PREFIX.length) {
    return `Discord webhook URL must start with ${DISCORD_WEBHOOK_PREFIX}`;
  }
  return undefined;
}

/**
 * Validates an optional Slack incoming webhook URL (must use hooks.slack.com to match devvit.json).
 */
export function validateSlackWebhookUrl(value: string | undefined): string | undefined {
  const trimmed = value?.trim() ?? "";
  if (!trimmed) return undefined;
  if (!trimmed.startsWith(SLACK_WEBHOOK_PREFIX) || trimmed.length <= SLACK_WEBHOOK_PREFIX.length) {
    return `Slack webhook URL must start with ${SLACK_WEBHOOK_PREFIX}`;
  }
  return undefined;
}

/**
 * Normalizes the Devvit select setting value into a deduplicated list of alert channels.
 * Falls back to ["modmail"] if empty or invalid.
 */
export function resolveAlertChannels(value: unknown): AlertChannel[] {
  const rawList = Array.isArray(value) ? value : typeof value === "string" ? [value] : [];
  const resolved: AlertChannel[] = [];
  for (const item of rawList) {
    if (typeof item === "string" && VALID_CHANNELS.has(item as AlertChannel)) {
      const channel = item as AlertChannel;
      if (!resolved.includes(channel)) {
        resolved.push(channel);
      }
    }
  }
  return resolved.length > 0 ? resolved : [...DEFAULT_ALERT_CHANNELS];
}

/**
 * Extracts and normalizes the text body of a Reddit post for AI-Sniper scoring.
 * Returns null if the post has no non-whitespace body (e.g., image/link posts).
 * Truncates to MAX_TEXT_LENGTH to respect the API Gateway OpenAPI schema limit.
 */
export function extractScannableText(rawBody: string | null | undefined): string | null {
  if (!rawBody) return null;
  const trimmed = rawBody.trim();
  if (trimmed.length === 0) return null;
  return trimmed.length > MAX_TEXT_LENGTH ? trimmed.slice(0, MAX_TEXT_LENGTH) : trimmed;
}

/**
 * Evaluates an AI-Sniper inspection score against the alert threshold.
 * Triggers an alert if EITHER overall aiLikelihood >= threshold
 * OR estimatedAiShare >= threshold.
 */
export function evaluateScore(
  score: InspectionScore,
  threshold: number = DEFAULT_ALERT_THRESHOLD,
): AlertDecision {
  const effectiveThreshold = Number.isFinite(threshold) ? threshold : DEFAULT_ALERT_THRESHOLD;
  const reasons: AlertTriggerReason[] = [];

  if (Number.isFinite(score.aiLikelihood) && score.aiLikelihood >= effectiveThreshold) {
    reasons.push("overall_likelihood");
  }

  if (
    score.estimatedAiShare !== null &&
    Number.isFinite(score.estimatedAiShare) &&
    score.estimatedAiShare >= effectiveThreshold
  ) {
    reasons.push("estimated_ai_share");
  }

  return {
    shouldAlert: reasons.length > 0,
    threshold: effectiveThreshold,
    reasons,
  };
}
