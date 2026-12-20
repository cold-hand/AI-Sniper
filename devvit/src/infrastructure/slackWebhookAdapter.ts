import type { AlertNotifierPort } from "../application/ports.js";
import { validateSlackWebhookUrl } from "../domain/policy.js";
import type { AlertDecision, InspectionScore, PostSubmission } from "../domain/types.js";
import { formatSlackAlert } from "../domain/webhookFormatters.js";
import type { FetchLike } from "./aiSniperClient.js";

export interface SlackWebhookAdapterOptions {
  readonly webhookUrl: string;
  readonly fetchFn?: FetchLike;
}

/**
 * Infrastructure adapter that delivers AI-Sniper alerts to a Slack channel
 * via an incoming webhook URL.
 */
export class SlackWebhookAdapter implements AlertNotifierPort {
  readonly channel = "slack" as const;
  private readonly webhookUrl: string;
  private readonly fetchFn: FetchLike;

  constructor(options: SlackWebhookAdapterOptions) {
    const trimmed = options.webhookUrl.trim();
    if (!trimmed) {
      throw new Error("SlackWebhookAdapter requires a non-empty webhookUrl");
    }
    const validationError = validateSlackWebhookUrl(trimmed);
    if (validationError) {
      throw new Error(validationError);
    }
    this.webhookUrl = trimmed;
    this.fetchFn = options.fetchFn ?? (globalThis.fetch as FetchLike);
  }

  async notify(
    post: PostSubmission,
    score: InspectionScore,
    decision: AlertDecision,
  ): Promise<string> {
    const payload = formatSlackAlert(post, score, decision);
    const response = await this.fetchFn(this.webhookUrl, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      let detail = "";
      try {
        detail = await response.text();
      } catch {
        // ignore body read errors
      }
      throw new Error(
        `Slack webhook failed with HTTP ${response.status}${detail ? `: ${detail.slice(0, 200)}` : ""}`,
      );
    }

    return `slack:${response.status}`;
  }
}
