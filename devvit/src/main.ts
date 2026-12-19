import { Devvit, SettingScope } from "@devvit/public-api";
import type { LoggerPort } from "./application/ports.js";
import { ScanPostUseCase } from "./application/scanPostUseCase.js";
import {
  DEFAULT_ALERT_THRESHOLD,
  resolveAlertThreshold,
  validateAlertThreshold,
} from "./domain/policy.js";
import type { PostSubmission } from "./domain/types.js";
import { HttpAiSniperClient } from "./infrastructure/aiSniperClient.js";
import { DevvitModmailAdapter } from "./infrastructure/redditModmailAdapter.js";

const DEFAULT_GATEWAY_ENDPOINT = "https://ai-sniper-gateway-abn9vxq1.ue.gateway.dev/ensemble/inspect";

const consoleLogger: LoggerPort = {
  info: (msg) => console.log(`[ai-sniper] ${msg}`),
  warn: (msg) => console.warn(`[ai-sniper] ${msg}`),
  error: (msg, err) => console.error(`[ai-sniper] ${msg}`, err ?? ""),
};

Devvit.configure({
  redditAPI: true,
  http: true,
});

Devvit.addSettings([
  {
    name: "aiSniperApiKey",
    label: "AI-Sniper API Gateway Key",
    type: "string",
    scope: SettingScope.App,
    isSecret: true,
    helpText: "Set via CLI: devvit settings set aiSniperApiKey <key>",
  },
  {
    name: "aiSniperEndpoint",
    label: "AI-Sniper Inspect Endpoint URL",
    type: "string",
    scope: SettingScope.App,
    defaultValue: DEFAULT_GATEWAY_ENDPOINT,
    helpText: "Full URL to the /ensemble/inspect endpoint (domain must be listed in devvit.json).",
  },
  {
    name: "alertThreshold",
    label: "Sensitivity Threshold (%)",
    type: "number",
    scope: SettingScope.Installation,
    defaultValue: DEFAULT_ALERT_THRESHOLD,
    helpText:
      "Send Modmail when overall AI likelihood OR estimated AI share is at or above this percentage (1-100, default 50). Lower = more sensitive; higher = stricter.",
    onValidate: ({ value }) => validateAlertThreshold(value),
  },
]);

Devvit.addTrigger({
  event: "PostSubmit",
  onEvent: async (event, context) => {
    const post = event.post;
    const subreddit = event.subreddit;
    if (!post || !subreddit) {
      consoleLogger.warn("PostSubmit event missing post or subreddit metadata; skipping.");
      return;
    }

    const apiKey = (await context.settings.get<string>("aiSniperApiKey"))?.trim();
    if (!apiKey) {
      consoleLogger.error("aiSniperApiKey app secret is not set. Run: devvit settings set aiSniperApiKey <key>");
      return;
    }

    const endpointUrl =
      (await context.settings.get<string>("aiSniperEndpoint"))?.trim() || DEFAULT_GATEWAY_ENDPOINT;
    const rawThreshold = await context.settings.get<number>("alertThreshold");
    const threshold = resolveAlertThreshold(rawThreshold);

    const submission: PostSubmission = {
      id: post.id,
      subredditId: subreddit.id as `t5_${string}`,
      subredditName: subreddit.name,
      title: post.title ?? "",
      body: post.selftext ?? "",
      permalink: post.permalink ?? `/r/${subreddit.name}/comments/${post.id.replace(/^t3_/, "")}`,
      authorName: event.author?.name,
    };

    const scoringClient = new HttpAiSniperClient({ endpointUrl, apiKey });
    const modmail = new DevvitModmailAdapter(context.reddit.modMail);
    const useCase = new ScanPostUseCase({
      scoringClient,
      modmail,
      logger: consoleLogger,
      threshold,
    });

    try {
      await useCase.execute(submission);
    } catch (err) {
      consoleLogger.error(`Failed to scan post ${post.id}`, err);
    }
  },
});

export default Devvit;
