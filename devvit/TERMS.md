# Terms and Conditions — AI-Sniper (Reddit Devvit App)

**Effective Date:** December 20, 2026

By installing or using **AI-Sniper** (`ai-sniper-mod`) on a Reddit community ("Subreddit"), you ("Subreddit Moderator") agree to the following Terms and Conditions.

## 1. Purpose of the App
AI-Sniper is a moderator assistance tool for Reddit's Devvit platform. When enabled on a Subreddit, it evaluates the text body of newly submitted self-posts using an external AI-text-detection API and alerts moderators via Reddit Modmail and/or moderator-configured Discord or Slack webhooks when a post meets or exceeds the configured sensitivity threshold.

## 2. Advisory Nature & Moderator Responsibility
- AI-text detection is probabilistic and can produce false positives and false negatives.
- AI-Sniper does **not** automatically remove posts or ban users; it only delivers advisory alerts to Subreddit moderators.
- Moderators remain solely responsible for all moderation decisions, community rules, and compliance with the [Reddit User Agreement](https://www.redditinc.com/policies/user-agreement) and [Moderator Code of Conduct](https://www.redditinc.com/policies/moderator-code-of-conduct).

## 3. External Services & Webhooks
- Moderators who configure optional Discord or Slack webhook URLs are responsible for ensuring those webhooks belong to channels controlled by their moderation team and comply with Discord's or Slack's respective terms of service.
- Outbound scoring requests are sent to the app's private Google Cloud API Gateway endpoint solely to compute AI-likelihood scores.

## 4. Availability & Disclaimer of Warranties
AI-Sniper is provided **"AS IS"** and **"AS AVAILABLE"** without warranties of any kind, express or implied, including merchantability, fitness for a particular purpose, accuracy, or uninterrupted availability. The scoring backend may occasionally be offline, delayed, or updated without prior notice.

## 5. Limitation of Liability
To the maximum extent permitted by law, the app developer shall not be liable for any indirect, incidental, special, consequential, or punitive damages, or any loss of data or community activity arising from the use or inability to use AI-Sniper.

## 6. Termination
Moderators may uninstall AI-Sniper from their Subreddit at any time through Reddit Mod Tools. The developer may modify, suspend, or discontinue the app at any time.

## 7. Changes to These Terms
These Terms may be updated from time to time. Continued use of the app after changes are posted constitutes acceptance of the updated Terms.
