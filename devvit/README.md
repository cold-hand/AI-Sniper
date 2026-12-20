# AI-Sniper Reddit App (Devvit — Private)

Scans incoming self-posts (`PostSubmit`) on any subreddit where the app is installed, sends the post body to your AI-Sniper GCP API Gateway, and sends a **Modmail notification** whenever **Overall AI Likelihood** or **Estimated AI Share** is **50% or higher**.

## Architecture

Follows N-Tier + DDD + Inversion of Control:

- `src/domain/` — Pure business rules with zero external dependencies (`policy.ts`, `modmailFormatter.ts`, `types.ts`).
- `src/application/` — Orchestration (`scanPostUseCase.ts`) depending only on port interfaces (`ports.ts`).
- `src/infrastructure/` — Concrete adapters (`aiSniperClient.ts`, `redditModmailAdapter.ts`).
- `src/main.ts` — Devvit composition root (`PostSubmit` trigger + app/installation settings).

## Fetch Domains

This app declares three outbound HTTP domains in `devvit.json`:

- `ai-sniper-gateway-abn9vxq1.ue.gateway.dev` — Private GCP API Gateway that receives only bare post text (`{"text": "..."}`, no usernames or metadata) and returns AI-detection scores.
- `discord.com` — Optional Discord incoming webhook for moderator alerts when Discord is selected in subreddit settings.
- `hooks.slack.com` — Optional Slack incoming webhook for moderator alerts when Slack is selected in subreddit settings.

## Local Verification

```powershell
npm --prefix devvit run test
npm --prefix devvit run typecheck
```

## Private Registration & Installation (Not Public)

`devvit upload` keeps your app **unlisted/private**—only you can install it on subreddits you moderate. Do **not** run `devvit publish`.

1. **Install the Devvit CLI and log in to Reddit:**
   ```powershell
   npm install -g devvit
   devvit login
   ```
2. **Upload privately from the `devvit/` folder:**
   ```powershell
   cd devvit
   devvit upload
   ```
   > On first upload, Reddit will queue `ai-sniper-gateway-abn9vxq1.ue.gateway.dev` (from `devvit.json`) for external HTTP domain approval (typically 1–2 business days).
3. **Set your GCP API Gateway key as a secret app setting** (never stored in code):
   ```powershell
   devvit settings set aiSniperApiKey
   ```
4. **Install on your subreddit:**
   ```powershell
   devvit install <your-subreddit-name>
   ```
   *(Replace `<your-subreddit-name>` with the subreddit name without `r/`.)*
