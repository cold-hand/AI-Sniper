import { DEFAULT_ALERT_THRESHOLD, evaluateScore, extractScannableText } from "../domain/policy.js";
import type { AlertChannel, AlertDecision, InspectionScore, PostSubmission } from "../domain/types.js";
import type { AlertNotifierPort, LoggerPort, ScoringClientPort } from "./ports.js";

export interface DeliveryReceipt {
  readonly channel: AlertChannel;
  readonly referenceId: string;
}

export interface DeliveryFailure {
  readonly channel: AlertChannel;
  readonly error: unknown;
}

export type ScanOutcome =
  | { readonly status: "skipped_empty" }
  | { readonly status: "skipped_too_short" }
  | { readonly status: "below_threshold"; readonly score: InspectionScore; readonly decision: AlertDecision }
  | {
      readonly status: "alert_sent";
      readonly score: InspectionScore;
      readonly decision: AlertDecision;
      readonly deliveries: readonly DeliveryReceipt[];
      readonly failures: readonly DeliveryFailure[];
    }
  | {
      readonly status: "alert_failed";
      readonly score: InspectionScore;
      readonly decision: AlertDecision;
      readonly failures: readonly DeliveryFailure[];
    };

export interface ScanPostUseCaseDeps {
  readonly scoringClient: ScoringClientPort;
  readonly notifiers: readonly AlertNotifierPort[];
  readonly logger: LoggerPort;
  readonly threshold?: number;
}

/**
 * Application use case: scans an incoming post's text body with AI-Sniper
 * and dispatches alerts to all configured notification channels when the
 * score crosses the sensitivity threshold.
 */
export class ScanPostUseCase {
  private readonly scoringClient: ScoringClientPort;
  private readonly notifiers: readonly AlertNotifierPort[];
  private readonly logger: LoggerPort;
  private readonly threshold: number;

  constructor(deps: ScanPostUseCaseDeps) {
    this.scoringClient = deps.scoringClient;
    this.notifiers = deps.notifiers;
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

    if (this.notifiers.length === 0) {
      this.logger.warn(`Post ${post.id} crossed threshold, but no alert channels are configured.`);
      return { status: "alert_failed", score, decision, failures: [] };
    }

    const deliveries: DeliveryReceipt[] = [];
    const failures: DeliveryFailure[] = [];

    for (const notifier of this.notifiers) {
      try {
        const referenceId = await notifier.notify(post, score, decision);
        deliveries.push({ channel: notifier.channel, referenceId });
        this.logger.info(
          `Alert sent via ${notifier.channel} (${referenceId}) for post ${post.id} (reasons: ${decision.reasons.join(", ")}).`,
        );
      } catch (error) {
        failures.push({ channel: notifier.channel, error });
        this.logger.error(`Failed to send alert via ${notifier.channel} for post ${post.id}`, error);
      }
    }

    if (deliveries.length === 0) {
      return { status: "alert_failed", score, decision, failures };
    }

    return {
      status: "alert_sent",
      score,
      decision,
      deliveries,
      failures,
    };
  }
}
