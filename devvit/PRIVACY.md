# Privacy Policy — AI-Sniper (Reddit Devvit App)

**Effective Date:** December 20, 2026

This Privacy Policy explains what data **AI-Sniper** (`ai-sniper-mod`) processes when installed on a Reddit community ("Subreddit").

## 1. Data Processed
When a new self-post is submitted to a Subreddit where AI-Sniper is installed:
- **Post Text Body (`selftext`):** Sent transiently to the AI-Sniper scoring API (`https://ai-sniper-gateway-abn9vxq1.ue.gateway.dev/ensemble/inspect`) in a minimal JSON payload containing **only** `{"text": "..."}`. No Reddit usernames, user IDs, post IDs, subreddit names, URLs, IP addresses, or other metadata are sent to the scoring API.
- **Alert Details (Only When Flagged):** If a post's score meets or exceeds the Subreddit's configured sensitivity threshold, the app formats an alert containing the Subreddit name, post title, Reddit post URL, author username (if present), and AI-Sniper scores, and delivers it to the moderator-selected destination(s):
  - **Reddit Modmail** (internal moderator notification within Reddit), and/or
  - **Discord (`discord.com`)** or **Slack (`hooks.slack.com`)**, only if a Subreddit moderator explicitly enables those destinations and enters their own webhook URL.

## 2. Data Storage & Retention
- **No User Database:** AI-Sniper does **not** store Reddit posts, user profiles, usernames, or scoring histories in any external database.
- **Transient Processing Only:** Post text sent to the scoring backend is processed in memory to compute scores and is discarded after the HTTP response is returned.
- **Configuration Settings:** Subreddit-level settings (sensitivity threshold, selected alert destinations, and optional Discord/Slack webhook URLs) are stored solely within Reddit's Devvit platform settings for that Subreddit.

## 3. Third-Party Services (Fetch Domains)
AI-Sniper makes outbound HTTP requests only to the domains declared in `devvit.json`:
1. `ai-sniper-gateway-abn9vxq1.ue.gateway.dev` — Private Google Cloud API Gateway enforcing a strict schema (`{"text": string}` only) to score post text.
2. `discord.com` — Optional; used only if a moderator configures a Discord incoming webhook URL.
3. `hooks.slack.com` — Optional; used only if a moderator configures a Slack incoming webhook URL.

## 4. Data Sharing & Sale
We do **not** sell, rent, or trade any Reddit user data or post content to third parties, and we do **not** use Reddit user content to train machine learning models.

## 5. Deletion & Opt-Out
Because AI-Sniper stores no external user data, uninstalling the app from a Subreddit immediately stops all post scanning. Any previously delivered Modmail, Discord, or Slack alerts are governed by Reddit's, Discord's, or Slack's respective retention policies and controlled by the Subreddit's moderators.

## 6. Contact
For privacy questions or requests, please open an issue on the project repository or message the app developer on Reddit.
