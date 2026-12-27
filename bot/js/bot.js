/**
 * AI-Sniper JS Reddit bot.
 * Every POLL_INTERVAL_MS (default 60s) checks https://www.reddit.com/r/<SUBREDDITS>/new,
 * takes the first (newest) post, and if it differs from the previously seen post,
 * extracts the selftext and sends it to the AI-Sniper /ensemble/inspect endpoint.
 * Result is printed to the console.
 */

const path = require('path');
const fs = require('fs');
const dotenv = require('dotenv');
const puppeteer = require('puppeteer');
const cheerio = require('cheerio');

// Load bot/.env (one level up), fall back to local .env
const envPath = fs.existsSync(path.join(__dirname, '..', '.env'))
  ? path.join(__dirname, '..', '.env')
  : path.join(__dirname, '.env');
dotenv.config({ path: envPath });

const SUBREDDIT = (process.env.SUBREDDITS || '').split(',')[0].trim();
const AI_SNIPER_ENDPOINT = process.env.AI_SNIPER_ENDPOINT || 'http://127.0.0.1:8755/ensemble/inspect';
const AI_SNIPER_API_KEY = process.env.AI_SNIPER_API_KEY || '';
const POLL_INTERVAL_MS = Math.max(10, Number(process.env.POLL_INTERVAL_S || 60)) * 1000;
const MIN_WORDS = Math.max(1, Number(process.env.MIN_WORDS || 100));
// NordVPN SOCKS5 proxy (service credentials, not account login). Key names match what's in bot/.env.
const PROXY_HOST = (process.env.NORDVPN_SOCKS5_PROXY_HOST || '').trim();
const PROXY_PORT = (process.env.NORDVPN_SOCKS5_PROXY_PORT || '1080').trim();
const PROXY_USER = (process.env.NORD_VPN_SERVICE_CREDENTIIALS_USERNAME || process.env.NORDVPN_SERVICE_CREDENTIIALS_USERNAME || '').trim();
const PROXY_PASS = (process.env.NORD_VPN_SERVICE_CREDENTIIALS_PASSWORD || process.env.NORDVPN_SERVICE_CREDENTIIALS_PASSWORD || '').trim();
const PROXY_ENABLED = Boolean(PROXY_HOST && PROXY_USER && PROXY_PASS);
const DISCORD_WEBHOOK_URL = (process.env.DISCORD_WEBHOOK_URL || '').trim();
const AI_SNIPER_THRESHOLD = Number(process.env.AI_SNIPER_THRESHOLD || 50);
const USER_AGENT =
  process.env.REDDIT_USER_AGENT ||
  'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36';

if (!SUBREDDIT) {
  console.error('Missing required environment variable: SUBREDDITS (set it in bot/.env)');
  process.exit(1);
}

const STATE_FILE = process.env.STATE_FILE || path.join(__dirname, '.last-post');

function loadLastPost(file = STATE_FILE) {
  try {
    return fs.readFileSync(file, 'utf8').trim() || null;
  } catch {
    return null;
  }
}

function saveLastPost(url, file = STATE_FILE) {
  fs.writeFileSync(file, String(url), 'utf8');
}

let previousPostUrl = loadLastPost();
let browser = null;

async function getBrowser() {
  if (!browser || !browser.connected) {
    const args = ['--no-sandbox', '--disable-setuid-sandbox', '--disable-dev-shm-usage'];
    if (PROXY_ENABLED) args.push(`--proxy-server=socks5://${PROXY_HOST}:${PROXY_PORT}`);
    browser = await puppeteer.launch({ headless: true, args });
  }
  return browser;
}

async function fetchHtml(url, waitSelector) {
  const b = await getBrowser();
  const page = await b.newPage();
  try {
    await page.setUserAgent(USER_AGENT);
    if (PROXY_ENABLED) await page.authenticate({ username: PROXY_USER, password: PROXY_PASS });
    await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 45000 });
    if (waitSelector) {
      try {
        await page.waitForSelector(waitSelector, { timeout: 20000 });
      } catch {
        console.warn(`[fetch] timed out waiting for ${waitSelector} on ${url}`);
      }
    }
    return await page.content();
  } finally {
    await page.close();
  }
}

function extractFirstPostHref(listingHtml) {
  const $ = cheerio.load(listingHtml);
  // Parent shreddit element (<shreddit-feed>) -> first <article> within it -> its post-link <a> -> href
  let article = $('shreddit-feed').find('article').first();
  if (!article.length) article = $('article').first(); // fallback
  const link = article.find('a[slot="full-post-link"]').first();
  const href = (link.length ? link : article.find('a').first()).attr('href');
  return href || null;
}

function absolutize(href) {
  if (!href) return null;
  if (href.startsWith('http')) return href;
  return `https://www.reddit.com${href.startsWith('/') ? '' : '/'}${href}`;
}

function countWords(text) {
  return (text || '').trim().split(/\s+/).filter(Boolean).length;
}

function extractPostTitle(postHtml) {
  const $ = cheerio.load(postHtml);
  return $('shreddit-post').first().attr('post-title') || $('title').first().text().trim() || null;
}

function extractPostText(postHtml) {
  const $ = cheerio.load(postHtml);
  const body = $('shreddit-post-text-body');
  const paragraphs = body.find('p').map((_, el) => $(el).text().trim()).get().filter(Boolean);
  return paragraphs.join('\n\n').trim();
}

function shouldFlag(result, threshold = AI_SNIPER_THRESHOLD) {
  const score = Number(result && result.ai_likelihood);
  return Number.isFinite(score) && score >= threshold;
}

function formatResultSummary(result) {
  if (!result || typeof result !== 'object') return {};
  const summary = {
    ai_likelihood: result.ai_likelihood,
    verdict: result.verdict,
  };
  if (result.estimated_ai_share !== undefined) {
    summary.estimated_ai_share = result.estimated_ai_share;
  }
  return summary;
}

function buildDiscordPayload({ postUrl, postTitle, text, result }) {
  const score = Number(result.ai_likelihood);
  const share = result.estimated_ai_share;
  const excerpt = text.length > 300 ? `${text.slice(0, 300)}…` : text;
  return {
    username: 'AI-Sniper',
    embeds: [
      {
        title: `Possible AI post in r/${SUBREDDIT} (${score.toFixed(1)}% AI)`,
        url: postUrl,
        color: 0xe74c3c,
        fields: [
          { name: 'Post', value: (postTitle || postUrl).slice(0, 1024) },
          { name: 'Verdict', value: String(result.verdict || 'unknown'), inline: true },
          { name: 'Est. AI share', value: share == null ? 'n/a' : `${Number(share).toFixed(1)}%`, inline: true },
          { name: 'Excerpt', value: excerpt },
        ],
      },
    ],
  };
}

async function sendDiscordAlert(payload) {
  const res = await fetch(DISCORD_WEBHOOK_URL, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const raw = await res.text();
    throw new Error(`Discord webhook failed with HTTP ${res.status}: ${raw.slice(0, 200)}`);
  }
}

async function inspectWithAiSniper(text) {
  const headers = { 'Content-Type': 'application/json' };
  if (AI_SNIPER_API_KEY) headers['x-api-key'] = AI_SNIPER_API_KEY;

  const res = await fetch(AI_SNIPER_ENDPOINT, {
    method: 'POST',
    headers,
    body: JSON.stringify({ text }),
  });
  const raw = await res.text();
  if (!res.ok) {
    throw new Error(`AI-Sniper request failed with HTTP ${res.status}: ${raw.slice(0, 200)}`);
  }
  return JSON.parse(raw);
}

async function pollOnce() {
  const listingUrl = `https://www.reddit.com/r/${SUBREDDIT}/new`;
  console.log(`[poll] ${new Date().toISOString()} fetching ${listingUrl}`);

  const listingHtml = await fetchHtml(listingUrl, 'article');
  const href = extractFirstPostHref(listingHtml);
  if (!href) {
    console.warn('[poll] no article found on listing page (layout may have changed or Reddit blocked the request)');
    return;
  }
  const postUrl = absolutize(href);

  if (postUrl === previousPostUrl) {
    console.log('[poll] no new post (same as previous).');
    return;
  }

  console.log(`[poll] new post detected: ${postUrl}`);
  const postHtml = await fetchHtml(postUrl, 'shreddit-post-text-body');
  const text = extractPostText(postHtml);
  const postTitle = extractPostTitle(postHtml);

  previousPostUrl = postUrl; // mark seen even if empty/scoring fails, so we don't rescan forever
  try {
    saveLastPost(postUrl);
  } catch (err) {
    console.error('[state] failed to persist last post:', err.message);
  }

  if (!text) {
    console.warn('[poll] post has no selftext (link/image post?); skipping AI-Sniper.');
    return;
  }

  const wordCount = countWords(text);
  if (wordCount < MIN_WORDS) {
    console.log(`[poll] post too short (${wordCount} words < ${MIN_WORDS}); skipping AI-Sniper.`);
    return;
  }

  console.log(`[poll] extracted ${text.length} chars; sending to AI-Sniper...`);
  try {
    const result = await inspectWithAiSniper(text);
    console.log('=== AI-Sniper result ===');
    console.log(JSON.stringify(formatResultSummary(result), null, 2));
    if (shouldFlag(result)) {
      if (DISCORD_WEBHOOK_URL) {
        try {
          await sendDiscordAlert(buildDiscordPayload({ postUrl, postTitle, text, result }));
          console.log('[discord] alert sent.');
        } catch (err) {
          console.error('[discord] alert failed:', err.message);
        }
      } else {
        console.warn('[discord] score over threshold but DISCORD_WEBHOOK_URL is not set; skipping alert.');
      }
    } else {
      console.log(`[discord] ${Number(result.ai_likelihood).toFixed(1)}% below threshold ${AI_SNIPER_THRESHOLD}%; no alert.`);
    }
  } catch (err) {
    console.error('[poll] AI-Sniper call failed:', err.message);
  }
}

async function main() {
  console.log(`AI-Sniper JS bot started for r/${SUBREDDIT} (every ${POLL_INTERVAL_MS / 1000}s, endpoint=${AI_SNIPER_ENDPOINT}, proxy=${PROXY_ENABLED ? `socks5://${PROXY_HOST}:${PROXY_PORT}` : 'off'})`);
  if (previousPostUrl) console.log(`[state] resuming; last seen post: ${previousPostUrl}`);
  // Prime previousPostUrl so we don't score the current top post on startup? No — user asked to check the first new post; score on change only.
  // eslint-disable-next-line no-constant-condition
  while (true) {
    try {
      await pollOnce();
    } catch (err) {
      console.error('[poll] cycle failed:', err.message);
    }
    await new Promise((r) => setTimeout(r, POLL_INTERVAL_MS));
  }
}

process.on('SIGINT', async () => {
  if (browser) await browser.close().catch(() => {});
  process.exit(0);
});

if (require.main === module) {
  main();
}

module.exports = { shouldFlag, formatResultSummary, buildDiscordPayload, extractFirstPostHref, extractPostText, extractPostTitle, absolutize, loadLastPost, saveLastPost, countWords };
