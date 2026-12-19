import type { InspectionScore, ModmailAlert } from "../domain/types.js";

/**
 * Outbound port for scoring text via AI-Sniper.
 * Returns null when the backend reports the text is too short to score (HTTP 422).
 */
export interface ScoringClientPort {
  inspect(text: string): Promise<InspectionScore | null>;
}

/**
 * Outbound port for sending moderator notifications via Reddit Modmail.
 */
export interface ModmailPort {
  sendNotification(subredditId: `t5_${string}`, alert: ModmailAlert): Promise<string>;
}

/**
 * Minimal logging port so the use case stays decoupled from console/runtime logging.
 */
export interface LoggerPort {
  info(message: string): void;
  warn(message: string): void;
  error(message: string, err?: unknown): void;
}
