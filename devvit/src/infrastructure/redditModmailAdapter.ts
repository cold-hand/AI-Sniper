import type { ModmailPort } from "../application/ports.js";
import type { ModmailAlert } from "../domain/types.js";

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
 * Infrastructure adapter that delivers Modmail alerts via Devvit's ModMailService.
 */
export class DevvitModmailAdapter implements ModmailPort {
  private readonly modMailClient: DevvitModMailClient;

  constructor(modMailClient: DevvitModMailClient) {
    this.modMailClient = modMailClient;
  }

  async sendNotification(subredditId: `t5_${string}`, alert: ModmailAlert): Promise<string> {
    return this.modMailClient.createModNotification({
      subredditId,
      subject: alert.subject,
      bodyMarkdown: alert.bodyMarkdown,
    });
  }
}
