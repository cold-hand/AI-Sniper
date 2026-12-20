import type { AlertNotifierPort } from "../application/ports.js";
import { formatModmailAlert } from "../domain/modmailFormatter.js";
import type { AlertDecision, InspectionScore, PostSubmission } from "../domain/types.js";

/**
 * Minimal subset of Devvit's context.reddit.modMail client needed by this adapter.
 */
export interface DevvitModMailClient {
  createModNotification(params: {
    subject: string;
    bodyMarkdown: string;
    subredditId: `t5_${string}`;
  }): Promise<string>;
}

/**
 * Infrastructure adapter that delivers alerts via Reddit Modmail notifications.
 */
export class DevvitModmailAdapter implements AlertNotifierPort {
  readonly channel = "modmail" as const;
  private readonly modMailClient: DevvitModMailClient;

  constructor(modMailClient: DevvitModMailClient) {
    this.modMailClient = modMailClient;
  }

  async notify(
    post: PostSubmission,
    score: InspectionScore,
    decision: AlertDecision,
  ): Promise<string> {
    const alert = formatModmailAlert(post, score, decision);
    return this.modMailClient.createModNotification({
      subredditId: post.subredditId,
      subject: alert.subject,
      bodyMarkdown: alert.bodyMarkdown,
    });
  }
}
