# AI-Sniper PRAW Moderator Bot

Standalone Python bot that streams incoming Reddit self-posts via PRAW, scores them against your AI-Sniper backend (locally on Vast.ai or via your GCP API Gateway), and sends alerts to **Reddit Modmail**, **Discord**, and/or **Slack** whenever **Overall AI Likelihood** or **Estimated AI Share** reaches your configured threshold (default `50%`).

## Mode A: No-OAuth Public Poller (No Reddit API App Required)

Polls `https://www.reddit.com/r/<SUBREDDITS>/new.json` every 30s and sends alerts to **Discord**, **Slack**, or your **console** (no Reddit OAuth client ID/secret needed):

1. Create `bot/.env` with just:
   ```env
   SUBREDDITS=ai_sniper_mod_dev
   AI_SNIPER_ENDPOINT=http://127.0.0.1:8755/ensemble/inspect
   AI_SNIPER_THRESHOLD=50
   POLL_INTERVAL_S=30
   DISCORD_WEBHOOK_URL=
   SLACK_WEBHOOK_URL=
   ```
2. Run from the repo root:
   ```powershell
   .venv\Scripts\python.exe -m bot.poller_main
   ```

## Mode B: PRAW Bot (With Modmail Support)

1. Create a Reddit **script** app at https://www.reddit.com/prefs/apps (redirect URI `http://localhost:8080`).
2. Copy `bot/.env.example` to `bot/.env` and fill in your Reddit credentials, `SUBREDDITS`, `AI_SNIPER_ENDPOINT`, and alert channels.
3. Install dependencies and run from the repo root:

```bash
pip install -r bot/requirements.txt
python -m bot.main
```

*(Tip: running this directly on your Vast.ai box lets it call `http://127.0.0.1:8755/ensemble/inspect` with zero Cloudflare tunnel or GCP API Gateway needed.)*
