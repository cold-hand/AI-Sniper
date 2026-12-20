import type { AlertChannel, AlertDecision, InspectionScore, PostSubmission } from "../domain/types.js";

/**
 * Outbound port for scoring text via AI-Sniper.
 * Returns null when the backend reports the text is too short to score (HTTP 422).
 */
export interface ScoringClientPort {
  inspect(text: string): Promise<InspectionScore | null>;
}

/**
 * Outbound port for delivering an AI-Sniper alert to a destination channel
 * (e.g. Reddit Modmail, Discord webhook, or Slack webhook).
 */
export interface AlertNotifierPort {
  readonly channel: AlertChannel;
  notify(post: PostSubmission, score: InspectionScore, decision: AlertDecision): Promise<string>;
}

/**
 * Minimal logging port so the use case stays decoupled from console/runtime logging.
 */
export interface LoggerPort {
  info(message: string): void;
  warn(message: string): void;
  error(message: string, err?: unknown): void;
}
