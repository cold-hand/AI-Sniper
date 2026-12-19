import { formatModmailAlert } from "../domain/modmailFormatter.js";
import { DEFAULT_ALERT_THRESHOLD, evaluateScore, extractScannableText } from "../domain/policy.js";
import type { AlertDecision, InspectionScore, PostSubmission } from "../domain/types.js";
import type { LoggerPort, ModmailPort, ScoringClientPort } from "./ports.js";

export type ScanOutcome =
  | { readonly status: "skipped_empty" }
  | { readonly status: "skipped_too_short" }
  | { readonly status: "below_threshold"; readonly score: InspectionScore; readonly decision: AlertDecision }
  | {
      readonly status: "alert_sent";
      readonly score: InspectionScore;
      readonly decision: AlertDecision;
      readonly conversationId: string;
    };

export interface ScanPostUseCaseDeps {
  readonly scoringClient: ScoringClientPort;
  readonly modmail: ModmailPort;
  readonly logger: LoggerPort;
  readonly threshold?: number;
}

/**
 * Application use case: scans an incoming post's text body with AI-Sniper
 * and sends a Modmail notification if the score crosses the threshold.
 */
export class ScanPostUseCase {
  private readonly scoringClient: ScoringClientPort;
  private readonly modmail: ModmailPort;
  private readonly logger: LoggerPort;
  private readonly threshold: number;

  constructor(deps: ScanPostUseCaseDeps) {
    this.scoringClient = deps.scoringClient;
    this.modmail = deps.modmail;
    this.logger = deps.logger;
    this.threshold = deps.threshold ?? DEFAULT_ALERT_THRESHOLD;
  }

  async execute(post: PostSubmission): Promise<ScanOutcome> {
    const text = extractScannableText(post.body);
    if (text === null) {
      this.logger.info(`Skipping post ${post.id}: empty text body.`);
      return { status: "skipped_empty" };
    }

    const score = await this.scoringClient.inspect(text);
    if (score === null) {
      this.logger.info(`Skipping post ${post.id}: text too short for AI-Sniper.`);
      return { status: "skipped_too_short" };
    }

    const decision = evaluateScore(score, this.threshold);
    if (!decision.shouldAlert) {
      this.logger.info(
        `Post ${post.id} below threshold (overall=${score.aiLikelihood.toFixed(1)}%, share=${score.estimatedAiShare?.toFixed(1) ?? "n/a"}%).`,
      );
      return { status: "below_threshold", score, decision };
    }

    const alert = formatModmailAlert(post, score, decision);
    const conversationId = await this.modmail.sendNotification(post.subredditId, alert);
    this.logger.info(
      `Modmail alert sent (${conversationId}) for post ${post.id} (reasons: ${decision.reasons.join(", ")}).`,
    );

    return {
      status: "alert_sent",
      score,
      decision,
      conversationId,
    };
  }
}
