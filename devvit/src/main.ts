import { Devvit, SettingScope } from "@devvit/public-api";
import type { AlertNotifierPort, LoggerPort } from "./application/ports.js";
import { ScanPostUseCase } from "./application/scanPostUseCase.js";
import {
  DEFAULT_ALERT_CHANNELS,
  DEFAULT_ALERT_THRESHOLD,
  resolveAlertChannels,
  resolveAlertThreshold,
  validateAlertThreshold,
  validateDiscordWebhookUrl,
  validateSlackWebhookUrl,
} from "./domain/policy.js";
import type { PostSubmission } from "./domain/types.js";
import { HttpAiSniperClient } from "./infrastructure/aiSniperClient.js";
import { DiscordWebhookAdapter } from "./infrastructure/discordWebhookAdapter.js";
import { DevvitModmailAdapter } from "./infrastructure/redditModmailAdapter.js";
import { SlackWebhookAdapter } from "./infrastructure/slackWebhookAdapter.js";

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
    helpText: "Set via CLI: devvit settings set aiSniperApiKey",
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
      "Send alerts when overall AI likelihood OR estimated AI share is at or above this percentage (1-100, default 50). Lower = more sensitive; higher = stricter.",
    onValidate: ({ value }) => validateAlertThreshold(value),
  },
  {
    name: "alertChannels",
    label: "Alert Destinations",
    type: "select",
    scope: SettingScope.Installation,
    multiSelect: true,
    defaultValue: [...DEFAULT_ALERT_CHANNELS],
    options: [
      { label: "Reddit Modmail", value: "modmail" },
      { label: "Discord Channel (Webhook)", value: "discord" },
      { label: "Slack Channel (Webhook)", value: "slack" },
    ],
    helpText: "Choose where to send alerts when a post crosses the sensitivity threshold.",
  },
  {
    name: "discordWebhookUrl",
    label: "Discord Webhook URL",
    type: "string",
    scope: SettingScope.Installation,
    defaultValue: "",
    helpText:
      "Required if Discord is selected above. Must start with https://discord.com/api/webhooks/",
    onValidate: ({ value }) => validateDiscordWebhookUrl(value),
  },
  {
    name: "slackWebhookUrl",
    label: "Slack Webhook URL",
    type: "string",
    scope: SettingScope.Installation,
    defaultValue: "",
    helpText:
      "Required if Slack is selected above. Must start with https://hooks.slack.com/services/",
    onValidate: ({ value }) => validateSlackWebhookUrl(value),
  },
]);

Devvit.addTrigger({
  event: "PostSubmit",
  onEvent: async (event, context) => {
    consoleLogger.info(
      `PostSubmit received for post ${event.post?.id ?? "unknown"} in r/${event.subreddit?.name ?? "unknown"}`,
    );
    const post = event.post;
    const subreddit = event.subreddit;
    if (!post || !subreddit) {
      consoleLogger.warn("PostSubmit event missing post or subreddit metadata; skipping.");
      return;
    }

    const apiKey = (await context.settings.get<string>("aiSniperApiKey"))?.trim();
    if (!apiKey) {
      consoleLogger.error("aiSniperApiKey app secret is not set. Run: devvit settings set aiSniperApiKey");
      return;
    }

    const endpointUrl =
      (await context.settings.get<string>("aiSniperEndpoint"))?.trim() || DEFAULT_GATEWAY_ENDPOINT;
    const threshold = resolveAlertThreshold(await context.settings.get<number>("alertThreshold"));
    const channels = resolveAlertChannels(await context.settings.get<string[]>("alertChannels"));
    const discordWebhookUrl = (await context.settings.get<string>("discordWebhookUrl"))?.trim() ?? "";
    const slackWebhookUrl = (await context.settings.get<string>("slackWebhookUrl"))?.trim() ?? "";

    const notifiers: AlertNotifierPort[] = [];
    for (const channel of channels) {
      if (channel === "modmail") {
        notifiers.push(new DevvitModmailAdapter(context.reddit.modMail));
      } else if (channel === "discord") {
        if (!discordWebhookUrl || validateDiscordWebhookUrl(discordWebhookUrl)) {
          consoleLogger.warn("Discord alert channel is enabled, but discordWebhookUrl is missing or invalid.");
        } else {
          notifiers.push(new DiscordWebhookAdapter({ webhookUrl: discordWebhookUrl }));
        }
      } else if (channel === "slack") {
        if (!slackWebhookUrl || validateSlackWebhookUrl(slackWebhookUrl)) {
          consoleLogger.warn("Slack alert channel is enabled, but slackWebhookUrl is missing or invalid.");
        } else {
          notifiers.push(new SlackWebhookAdapter({ webhookUrl: slackWebhookUrl }));
        }
      }
    }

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
    const useCase = new ScanPostUseCase({
      scoringClient,
      notifiers,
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
