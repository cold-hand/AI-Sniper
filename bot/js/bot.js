/**
 * AI-Sniper JS Reddit bot.
 * Checks the top of https://www.reddit.com/r/<SUBREDDITS>/new (default every 60s),
 * tracks a bounded list of recently seen posts, and for each unseen post extracts
 * the selftext and sends it to the AI-Sniper /ensemble/inspect endpoint.
 * Result is printed to the console.
 */

const path = require('path');
const fs = require('fs');
const dotenv = require('dotenv');
const puppeteer = require('puppeteer');
const cheerio = require('cheerio');

// --- console colors (auto-disabled when not a TTY or NO_COLOR is set) ---
const useColor = Boolean(process.stdout.isTTY) && !process.env.NO_COLOR;
const C = { reset: '\x1b[0m', bold: '\x1b[1m', dim: '\x1b[2m', red: '\x1b[31m', green: '\x1b[32m', yellow: '\x1b[33m', magenta: '\x1b[35m', cyan: '\x1b[36m', gray: '\x1b[90m' };
const paint = (code, s) => (useColor ? code + s + C.reset : String(s));
const tag = (name, code) => paint(code, `[${name}]`);
const scoreColor = (score) => (score >= 80 ? C.red : score >= AI_SNIPER_THRESHOLD ? C.yellow : C.green);

// Load bot/.env first, then repo root .env as fallback (shared repo-level keys, if any)
const botEnvPath = path.join(__dirname, '..', '.env');
const localEnvPath = path.join(__dirname, '.env');
const rootEnvPath = path.join(__dirname, '..', '..', '.env');
if (fs.existsSync(botEnvPath)) dotenv.config({ path: botEnvPath });
else if (fs.existsSync(localEnvPath)) dotenv.config({ path: localEnvPath });
if (fs.existsSync(rootEnvPath)) dotenv.config({ path: rootEnvPath });

const SUBREDDIT = (process.env.SUBREDDITS || '').split(',')[0].trim();
const AI_SNIPER_ENDPOINT = process.env.AI_SNIPER_ENDPOINT || 'http://127.0.0.1:8755/ensemble/inspect';
const AI_SNIPER_API_KEY = process.env.AI_SNIPER_API_KEY || '';
const POLL_INTERVAL_MS = Math.max(10, Number(process.env.POLL_INTERVAL_S || 60)) * 1000;
const MIN_WORDS = Math.max(1, Number(process.env.MIN_WORDS || 100));
// NordVPN SOCKS5 proxy (service credentials, not account login). Key names match what's in bot/.env.
// Webshare (or NordVPN SOCKS5) proxy. Webshare keys take precedence; NORD_* kept as fallback.
const PROXY_HOST = (process.env.WEBSHARE_PROXY_HOST || process.env.NORDVPN_SOCKS5_PROXY_HOST || '').trim();
const PROXY_PORT = (process.env.WEBSHARE_PROXY_PORT || process.env.NORDVPN_SOCKS5_PROXY_PORT || '1080').trim();
const USING_WEBSHARE = Boolean((process.env.WEBSHARE_PROXY_HOST || '').trim());
const NORD_ENABLED = !USING_WEBSHARE && Boolean(
  (process.env.NORDVPN_SOCKS5_PROXY_HOST || '').trim() &&
  (process.env.NORD_VPN_SERVICE_CREDENTIIALS_USERNAME || '').trim() &&
  (process.env.NORD_VPN_SERVICE_CREDENTIIALS_PASSWORD || '').trim()
);
const RELAY_HOST = '127.0.0.1';
const RELAY_PORT = Number(process.env.RELAY_PORT || 8978);
const PROXY_USER = (process.env.WEBSHARE_PROXY_USERNAME || process.env.NORD_VPN_SERVICE_CREDENTIIALS_USERNAME || process.env.NORDVPN_SERVICE_CREDENTIIALS_USERNAME || '').trim();
const PROXY_PASS = (process.env.WEBSHARE_PROXY_PASSWORD || process.env.NORD_VPN_SERVICE_CREDENTIIALS_PASSWORD || process.env.NORDVPN_SERVICE_CREDENTIIALS_PASSWORD || '').trim();
const PROXY_ENABLED = Boolean(PROXY_HOST && PROXY_USER && PROXY_PASS);
// Webshare free tier speaks HTTP CONNECT; NordVPN SOCKS5 speaks SOCKS5. Override with PROXY_SCHEME if needed.
const PROXY_SCHEME = (process.env.PROXY_SCHEME || (USING_WEBSHARE ? 'http' : 'socks5')).trim();
const DISCORD_WEBHOOK_URL = (process.env.DISCORD_WEBHOOK_URL || '').trim();
const AI_SNIPER_THRESHOLD = Number(process.env.AI_SNIPER_THRESHOLD || 70);
const USER_AGENT =
  process.env.REDDIT_USER_AGENT ||
  'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36';

if (!SUBREDDIT) {
  console.error(paint(C.red, 'Missing required environment variable: SUBREDDITS (set it in bot/.env)'));
  process.exit(1);
}

const STATE_FILE = process.env.STATE_FILE || path.join(__dirname, '.last-post');
const SEEN_FILE = process.env.SEEN_FILE || path.join(__dirname, '.seen-posts.json');
const SEEN_CAP = 200;
const FEED_SIZE = 10;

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

// Seen-list of recently processed post URLs (bounded, newest last).
// Legacy .last-post is ignored on purpose: first run with no seen-file primes the list
// instead of scoring/alerting on posts that are already old news.
function loadSeen(file = SEEN_FILE) {
  try {
    const parsed = JSON.parse(fs.readFileSync(file, 'utf8'));
    if (Array.isArray(parsed)) return parsed.filter((x) => typeof x === 'string');
  } catch {
    /* missing/corrupt file -> empty */
  }
  return [];
}

function mergeSeen(seen, newUrls, cap = SEEN_CAP) {
  const set = new Set(seen);
  for (const u of newUrls) set.add(u);
  return [...set].slice(-cap);
}

function saveSeen(list, file = SEEN_FILE) {
  fs.writeFileSync(file, JSON.stringify(list.slice(-SEEN_CAP)), 'utf8');
}

let seenPosts = loadSeen();
let seenPrimed = fs.existsSync(SEEN_FILE);
let browser = null;

const pathMod = path; // path is the module name used above

let relayChild = null;

function probeRelay() {
  return new Promise((resolve) => {
    const sock = new (require('net').Socket)();
    sock.setTimeout(1500);
    sock.once('connect', () => { sock.destroy(); resolve(true); });
    sock.once('timeout', () => { sock.destroy(); resolve(false); });
    sock.once('error', () => resolve(false));
    sock.connect(RELAY_PORT, RELAY_HOST);
  });
}

async function ensureRelay() {
  if (await probeRelay()) return true;
  const { spawn } = require('child_process');
  const repoRoot = pathMod.join(__dirname, '..', '..');
  const venvPython = pathMod.join(repoRoot, '.venv', 'Scripts', 'python.exe');
  const python = fs.existsSync(venvPython) ? venvPython : 'python';
  relayChild = spawn(python, [pathMod.join(__dirname, 'nord-relay.py')], {
    env: { ...process.env, RELAY_PORT: String(RELAY_PORT) },
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  relayChild.stdout.on('data', (d) => process.stdout.write(`${tag('relay', C.yellow)} ${d}`));
  relayChild.stderr.on('data', (d) => process.stderr.write(`${tag('relay', C.yellow)} ${d}`));
  relayChild.on('exit', (code) => { if (code !== 0 && code !== null) console.error(`${tag('relay', C.yellow)} exited with code ${code}`); });
  for (let i = 0; i < 40; i++) {
    await new Promise((r) => setTimeout(r, 250));
    if (await probeRelay()) return true;
  }
  throw new Error('nord-relay did not start on 127.0.0.1:' + RELAY_PORT);
}

const { execFileSync } = require('child_process');

// Kill puppeteer Chrome processes whose parent is dead (orphaned by a hard kill).
// Only targets Chrome with puppeteer's temp profile in its command line AND a dead parent,
// so it can never touch a running bot's browser or the user's normal Chrome.
function sweepOrphanedBrowsers() {
  try {
    const ps = "Get-CimInstance Win32_Process -Filter \"Name='chrome.exe'\" | Where-Object { $_.CommandLine -match 'puppeteer_dev_chrome_profile' -and -not (Get-Process -Id $_.ParentProcessId -ErrorAction SilentlyContinue) } | Select-Object -ExpandProperty ProcessId";
    const out = execFileSync('powershell.exe', ['-NoProfile', '-Command', ps], {
      stdio: ['ignore', 'pipe', 'ignore'],
      timeout: 15000,
    }).toString().trim();
    if (!out) return;
    for (const line of out.split(/\r?\n/)) {
      const pid = Number(line.trim());
      if (!Number.isInteger(pid)) continue;
      console.log(`${tag('startup', C.yellow)} killing orphaned puppeteer browser pid=${pid}`);
      try {
        execFileSync('taskkill', ['/PID', String(pid), '/T', '/F'], { stdio: 'ignore' });
      } catch { /* already gone */ }
    }
  } catch (err) {
    console.warn(`${tag('startup', C.yellow)} orphan sweep skipped:`, err.message);
  }
}

let lastBrowserProxyState = null;

const proxyConfigured = NORD_ENABLED || PROXY_ENABLED;
let proxyDisabled = false; // set true at runtime if the proxy fails; fall back to direct
function proxyActive() {
  return proxyConfigured && !proxyDisabled;
}

async function closeBrowser() {
  if (browser) {
    await browser.close().catch(() => {});
    browser = null;
  }
}

async function getBrowser() {
  const wantProxy = proxyActive();
  if (browser && browser.connected && lastBrowserProxyState === wantProxy) return browser;
  await closeBrowser(); // proxy on/off changed or browser died — relaunch with correct args
  const args = ['--no-sandbox', '--disable-setuid-sandbox', '--disable-dev-shm-usage'];
  if (wantProxy) {
    if (NORD_ENABLED) {
      await ensureRelay();
      args.push(`--proxy-server=http://${RELAY_HOST}:${RELAY_PORT}`);
    } else {
      args.push(`--proxy-server=${PROXY_SCHEME}://${PROXY_HOST}:${PROXY_PORT}`);
    }
  }
  browser = await puppeteer.launch({ headless: true, args });
  lastBrowserProxyState = wantProxy;
  return browser;
}

async function setupPage(page) {
  await page.setUserAgent(USER_AGENT);
  // Block heavy subresources: each Chrome request = one SOCKS5 CONNECT+auth to Nord,
  // and bursty parallel connects get rejected ("upstream rejected credentials").
  await page.setRequestInterception(true);
  page.on('request', (req) => {
    const t = req.resourceType();
    if (t === 'image' || t === 'media' || t === 'font' || t === 'stylesheet') {
      req.abort().catch(() => {});
    } else {
      req.continue().catch(() => {});
    }
  });
  if (PROXY_ENABLED && !NORD_ENABLED && proxyActive()) await page.authenticate({ username: PROXY_USER, password: PROXY_PASS });
}

async function fetchHtml(url, waitSelector, waitTimeout = 20000) {
  const b = await getBrowser();
  const page = await b.newPage();
  try {
    await setupPage(page);
    await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 45000 });
    if (page.url().startsWith('chrome-error://')) {
      throw new Error(`navigation failed (${page.url()})`);
    }
    if (waitSelector) {
      try {
        await page.waitForSelector(waitSelector, { timeout: waitTimeout });
      } catch {
        console.warn(`${tag('fetch', C.yellow)} timed out waiting for ${waitSelector} on ${url}`);
      }
    }
    return await page.content();
  } finally {
    await page.close();
  }
}

async function fetchListingHtml() {
  const listingUrl = `https://www.reddit.com/r/${SUBREDDIT}/new`;
  const b = await getBrowser();
  const page = await b.newPage();
  try {
    await setupPage(page);
    await page.goto(listingUrl, { waitUntil: 'domcontentloaded', timeout: 45000 });
    if (page.url().startsWith('chrome-error://')) {
      throw new Error(`navigation failed (${page.url()})`);
    }
    try {
      await page.waitForSelector('article', { timeout: 20000 });
    } catch {
      console.warn(`${tag('fetch', C.yellow)} timed out waiting for articles on listing`);
    }
    // The feed lazy-loads; scroll until we have FEED_SIZE articles or it stops growing
    let count = 0;
    for (let i = 0; i < 6; i++) {
      count = await page.$$eval('article', (els) => els.length);
      if (count >= FEED_SIZE) break;
      await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
      await new Promise((r) => setTimeout(r, 1800));
    }
    return await page.content();
  } finally {
    await page.close();
  }
}

async function withProxyFallback(fn) {
  try {
    return await fn();
  } catch (err) {
    if (proxyActive()) {
      proxyDisabled = true;
      await closeBrowser();
      console.warn(`${tag('proxy', C.yellow)} FAILED (${err.message}) — falling back to direct connection for the rest of this cycle (proxy retried next poll)`);
      return fn();
    }
    throw err;
  }
}

async function fetchWithFallback(url, waitSelector, waitTimeout) {
  return withProxyFallback(() => fetchHtml(url, waitSelector, waitTimeout));
}

function extractPostList(listingHtml, limit = FEED_SIZE) {
  const $ = cheerio.load(listingHtml);
  let articles = $('shreddit-feed').find('article');
  if (!articles.length) articles = $('article');
  const out = [];
  articles.each((_, el) => {
    if (out.length >= limit) return false;
    const $a = $(el);
    const link = $a.find('a[slot="full-post-link"]').first();
    const href = (link.length ? link : $a.find('a').first()).attr('href');
    if (!href) return undefined;
    const post = $a.find('shreddit-post').first();
    out.push({
      url: absolutize(href),
      postType: post.attr('post-type') || null,
      postTitle: post.attr('post-title') || null,
    });
    return undefined;
  });
  return out;
}

function extractPostInfo(listingHtml) {
  const $ = cheerio.load(listingHtml);
  // Parent shreddit element (<shreddit-feed>) -> first <article> within it
  let article = $('shreddit-feed').find('article').first();
  if (!article.length) article = $('article').first(); // fallback
  const link = article.find('a[slot="full-post-link"]').first();
  const href = (link.length ? link : article.find('a').first()).attr('href') || null;
  const post = article.find('shreddit-post').first();
  const postType = post.attr('post-type') || null;
  const postTitle = post.attr('post-title') || null;
  return { href, postType, postTitle };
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
  if (result.layer_scores && typeof result.layer_scores === 'object') {
    summary.layer_scores = Object.fromEntries(
      Object.entries(result.layer_scores).map(([k, v]) => [k, typeof v === 'number' ? Number(v.toFixed(3)) : v])
    );
  }
  if (result.judge_reasoning) summary.judge_reasoning = result.judge_reasoning;
  return summary;
}

function formatLayerScores(scores) {
  if (!scores || typeof scores !== 'object' || !Object.keys(scores).length) return 'n/a';
  return Object.entries(scores)
    .map(([k, v]) => `${k}: ${typeof v === 'number' ? v.toFixed(2) : v}`)
    .join('\n')
    .slice(0, 1024);
}

const EXTERNAL_LABELS = { zerogpt: 'ZeroGPT', scribbr: 'Scribbr' };

function formatExternalResults(external) {
  if (!external) return null;
  const fmt = (r) => {
    if (!r) return 'N/A';
    if (typeof r.score === 'number' && Number.isFinite(r.score)) return `${r.score.toFixed(1)}% AI`;
    return 'N/A';
  };
  const lines = [];
  for (const [key, r] of Object.entries(external)) {
    if (!r) continue;
    const label = r.label || EXTERNAL_LABELS[key] || key;
    lines.push(`${label}: ${fmt(r)}`);
  }
  return lines.length ? lines.join('\n') : null;
}

function buildDiscordPayload({ postUrl, postTitle, text, result, external = null }) {
  const score = Number(result.ai_likelihood);
  const excerpt = text.length > 300 ? `${text.slice(0, 300)}…` : text;
  const fields = [
    { name: 'Post', value: (postTitle || postUrl).slice(0, 1024) },
    { name: 'Verdict', value: String(result.verdict || 'unknown'), inline: true },
  ];
  const other = formatExternalResults(external);
  if (other) fields.push({ name: 'Other AI results', value: other.slice(0, 1024) });
  fields.push({ name: 'Judge scores', value: formatLayerScores(result.layer_scores) });
  if (result.judge_reasoning) {
    fields.push({ name: 'Judge reasoning', value: String(result.judge_reasoning).slice(0, 1024) });
  }
  fields.push({ name: 'Excerpt', value: excerpt });
  return {
    username: 'AI-Sniper',
    embeds: [
      {
        title: `Possible AI post in r/${SUBREDDIT} (${score.toFixed(1)}% AI)`,
        url: postUrl,
        color: 0xe74c3c,
        fields,
      },
    ],
  };
}

function buildEmptyPostPayload({ postUrl, postTitle, detail }) {
  return {
    username: 'AI-Sniper',
    embeds: [
      {
        title: `Empty post in r/${SUBREDDIT} — remove?`,
        url: postUrl,
        color: 0xe67e22,
        fields: [
          { name: 'Post', value: (postTitle || postUrl).slice(0, 1024) },
          { name: 'Why', value: detail || 'No selftext/body content.' },
        ],
      },
    ],
  };
}

async function reportEmptyPost(postUrl, postTitle, detail) {
  if (!DISCORD_WEBHOOK_URL) {
    console.warn(`${tag('discord', C.magenta)} empty post flagged but DISCORD_WEBHOOK_URL is not set; skipping alert.`);
    return;
  }
  try {
    await sendDiscordAlert(buildEmptyPostPayload({ postUrl, postTitle, detail }));
    console.log(paint(C.green, `${tag('discord', C.magenta)} empty-post alert sent.`));
  } catch (err) {
    console.error(`${tag('discord', C.red)} empty-post alert failed:`, err.message);
  }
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

async function processPost({ url, postType, postTitle }) {
  console.log(`${tag('poll', C.cyan)} new post detected: ${url}${postType ? ` (type: ${postType})` : ''}`);
  // Empty posts never render shreddit-post-text-body; don't wait the full timeout for them
  const postHtml = await fetchWithFallback(url, 'shreddit-post-text-body', 8000);
  const text = extractPostText(postHtml);
  const postPageTitle = extractPostTitle(postHtml) || postTitle;

  if (!text) {
    console.warn(`${tag('poll', C.yellow)} post has no selftext (link/image post?); flagging as empty.`);
    await reportEmptyPost(url, postPageTitle, 'No selftext/body content after loading the post page. Flagging for removal.');
    return;
  }

  const wordCount = countWords(text);
  if (wordCount < MIN_WORDS) {
    console.log(`${tag('poll', C.cyan)} post too short (${wordCount} words < ${MIN_WORDS}); skipping AI-Sniper.`);
    return;
  }

  console.log(`${tag('poll', C.cyan)} extracted ${text.length} chars; sending to AI-Sniper...`);
  try {
    const result = await inspectWithAiSniper(text);
    const score = Number(result.ai_likelihood) || 0;
    console.log(paint(C.bold + C.cyan, '=== AI-Sniper result ==='));
    console.log(paint(scoreColor(score), JSON.stringify(formatResultSummary(result), null, 2)));
    // External detectors are best-effort: failures degrade to "N/A", never block the run.
    // Runs for every scored post (user wants the ZeroGPT score in the console regardless of verdict);
    // the Discord alert itself still only fires on shouldFlag().
    let external = null;
    try {
      const { checkExternalDetectors } = require('./detectors');
      external = await checkExternalDetectors(text);
      for (const [name, r] of Object.entries(external)) {
        const scoreText = r && typeof r.score === 'number' ? `${r.score.toFixed(1)}% AI` : 'N/A';
        console.log(`${tag(name, C.cyan)} ${scoreText}`);
        if (r && r.error) console.warn(`${tag(name, C.yellow)} check failed: ${r.error}`);
      }
    } catch (err) {
      console.warn(`${tag('detectors', C.yellow)} external check failed: ${err.message}`);
    }
    if (shouldFlag(result)) {
      if (DISCORD_WEBHOOK_URL) {
        try {
          await sendDiscordAlert(
            buildDiscordPayload({ postUrl: url, postTitle: postPageTitle, text, result, external })
          );
          console.log(paint(C.green, `${tag('discord', C.magenta)} alert sent.`));
        } catch (err) {
          console.error(`${tag('discord', C.red)} alert failed:`, err.message);
        }
      } else {
        console.warn(`${tag('discord', C.magenta)} DISCORD_WEBHOOK_URL is not set; skipping alert.`);
      }
    } else {
      console.log(`${tag('discord', C.magenta)} ${Number(result.ai_likelihood).toFixed(1)}% below threshold ${AI_SNIPER_THRESHOLD}%; no alert.`);
    }
  } catch (err) {
    console.error(`${tag('poll', C.red)} AI-Sniper call failed:`, err.message);
  }
}

async function pollOnce() {
  // Retry the proxy each cycle: fallback is per-cycle, not permanent for the process
  if (proxyConfigured && proxyDisabled) {
    proxyDisabled = false;
    console.log(`${tag('proxy', C.yellow)} retrying proxy for this cycle`);
  }
  const listingUrl = `https://www.reddit.com/r/${SUBREDDIT}/new`;
  console.log(`${tag('poll', C.cyan)} ${new Date().toISOString()} fetching ${listingUrl}`);

  const listingHtml = await withProxyFallback(() => fetchListingHtml());
  const posts = extractPostList(listingHtml, FEED_SIZE);
  if (posts.length === 0) {
    console.warn(`${tag('poll', C.yellow)} no articles found on listing page (layout may have changed or Reddit blocked the request)`);
    return;
  }

  // First run (no seen-list on disk): prime it without scoring, so we don't
  // blast Discord with up to FEED_SIZE posts that were already on the feed.
  if (!seenPrimed) {
    seenPrimed = true;
    seenPosts = mergeSeen(seenPosts, posts.map((p) => p.url));
    try {
      saveSeen(seenPosts);
    } catch (err) {
      console.error(`${tag('state', C.red)} failed to persist seen list:`, err.message);
    }
    console.log(`${tag('state', C.gray)} priming seen list with ${posts.length} current posts (nothing scored on first run).`);
    return;
  }

  const unseen = posts.filter((p) => !seenPosts.includes(p.url));
  if (unseen.length === 0) {
    console.log(`${tag('poll', C.cyan)} no new posts (checked top ${posts.length}).`);
    return;
  }

  // Oldest first so alerts/scoring happen in chronological order
  for (const post of unseen.reverse()) {
    try {
      await processPost(post);
    } catch (err) {
      console.error(`${tag('poll', C.cyan)} failed to process ${post.url}:`, err.message);
    }
    seenPosts = mergeSeen(seenPosts, [post.url]); // mark seen even on failure so we don't hot-loop on a bad post
    try {
      saveSeen(seenPosts);
    } catch (err) {
      console.error(`${tag('state', C.red)} failed to persist seen list:`, err.message);
    }
  }
}

async function main() {
  sweepOrphanedBrowsers();
  const proxyDesc = NORD_ENABLED ? `ON (socks5 via local relay -> ${(process.env.NORDVPN_SOCKS5_PROXY_HOST || '').trim()})` : PROXY_ENABLED ? `ON (${PROXY_SCHEME}://${PROXY_HOST}:${PROXY_PORT})` : 'OFF (direct connection)';
  console.log(paint(C.bold + C.cyan, `AI-Sniper JS bot started for r/${SUBREDDIT} (every ${POLL_INTERVAL_MS / 1000}s, endpoint=${AI_SNIPER_ENDPOINT}, proxy=${proxyDesc})`));
  console.log(`${tag('state', C.gray)} seen list: ${seenPosts.length} post(s) tracked`);
  // Scrolled listing is only needed to discover new posts; individual post pages do the rest.
  while (true) {
    try {
      await pollOnce();
    } catch (err) {
      console.error(`${tag('poll', C.red)} cycle failed:`, err.message);
    }
    await new Promise((r) => setTimeout(r, POLL_INTERVAL_MS));
  }
}

process.on('SIGINT', shutdown);
process.on('SIGTERM', shutdown);
async function shutdown() {
  const pid = browser && browser.process && browser.process() ? browser.process().pid : null;
  if (browser) await browser.close().catch(() => {});
  if (pid) {
    try {
      execFileSync('taskkill', ['/PID', String(pid), '/T', '/F'], { stdio: 'ignore' });
    } catch { /* already gone */ }
  }
  if (relayChild) relayChild.kill();
  process.exit(0);
}

if (require.main === module) {
  main();
}

module.exports = { shouldFlag, formatExternalResults, formatResultSummary, buildDiscordPayload, buildEmptyPostPayload, extractFirstPostHref, extractPostInfo, extractPostList, extractPostText, extractPostTitle, absolutize, loadLastPost, saveLastPost, loadSeen, mergeSeen, countWords };
