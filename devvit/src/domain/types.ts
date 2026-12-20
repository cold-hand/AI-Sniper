/**
 * Core domain types for AI-Sniper Reddit post scanning.
 * Zero external dependencies — framework and transport agnostic.
 */

export interface PostSubmission {
  readonly id: string;
  readonly subredditId: `t5_${string}`;
  readonly subredditName: string;
  readonly title: string;
  readonly body: string;
  readonly permalink: string;
  readonly authorName?: string;
}

export interface InspectionScore {
  /** 0-100 calibrated overall likelihood that the post is AI-generated. */
  readonly aiLikelihood: number;
  /** 0-100 estimated share of the post that is AI-generated, if layer 4 ran. */
  readonly estimatedAiShare: number | null;
  /** Policy verdict string returned by AI-Sniper (e.g. "unlikely", "uncertain", "likely"). */
  readonly verdict: string;
}

export type AlertTriggerReason = "overall_likelihood" | "estimated_ai_share";

export interface AlertDecision {
  readonly shouldAlert: boolean;
  readonly threshold: number;
  readonly reasons: readonly AlertTriggerReason[];
}

export interface ModmailAlert {
  readonly subject: string;
  readonly bodyMarkdown: string;
}

export type AlertChannel = "modmail" | "discord" | "slack";

export interface DiscordEmbedField {
  readonly name: string;
  readonly value: string;
  readonly inline?: boolean;
}

export interface DiscordWebhookPayload {
  readonly content: string;
  readonly embeds: readonly [
    {
      readonly title: string;
      readonly url: string;
      readonly description: string;
      readonly color: number;
      readonly fields: readonly DiscordEmbedField[];
    },
  ];
}

export interface SlackWebhookPayload {
  readonly text: string;
  readonly blocks: readonly Record<string, unknown>[];
}
