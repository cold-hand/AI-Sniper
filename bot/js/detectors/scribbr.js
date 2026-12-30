'use strict';

/**
 * Scribbr AI detector (https://www.scribbr.com/ai-detector/).
 *
 * The site sits behind an interactive Cloudflare Turnstile challenge that does
 * NOT clear from plain automated traffic. Method (browserless.io "Bypass
 * Cloudflare with Puppeteer"): a stealth-patched browser
 * (puppeteer-extra + stealth plugin), randomized viewports, and SAVED SESSION
 * COOKIES — detectors/.scribbr-session.json holds the cookie jar + user agent
 * earned by a one-time headed run (detectors/bake-scribbr-session.js; a real
 * Chrome window solves the interstitial once, then every headless launch
 * reuses the clearance like a returning visitor).
 *
 * This detector owns its browser: the shared plain-headless one in
 * ./browser.js is tuned for ZeroGPT and cannot pass Cloudflare. A reappearing
 * challenge (expired clearance) raises an error whose message says to
 * re-bake — the detector is then recorded as "N/A" in the Discord field, like
 * every other failing detector, and a COOLDOWN_MS backoff stops hammering.
 */

const fs = require('fs');
const path = require('path');
const puppeteer = require('puppeteer-extra');
const StealthPlugin = require('puppeteer-extra-plugin-stealth');

const { AiDetector } = require('./contract');

puppeteer.use(StealthPlugin());

const SESSION_FILE = path.join(__dirname, '.scribbr-session.json');
const DETECTOR_URL = 'https://www.scribbr.com/ai-detector/';
const TEXTAREA_SELECTOR = 'textarea.ai-detector-widget__textarea';
const SUBMIT_SELECTOR = '#ai-detector-widget-submit';
const SCORE_NUMBER_SELECTOR = '.ai-detector-widget__score-number';
const SCORE_CAPTION_SELECTOR = '.ai-detector-widget__score-caption';
const CHALLENGE_RE = /just a moment|verify you are human|attention required/i;
// Vendor wall signals anywhere on the page (mirrors ZeroGPT's list).
const LIMIT_RE = /captcha|verify you are human|too many requests|rate.?limit|daily limit|limit exceeded|try again later|unusual activity|suspicious activity|access denied|blocked/i;
const GOTO_TIMEOUT_MS = 30000;
const CHALLENGE_GRACE_MS = 20000; // interstitial title may clear seconds after domcontentloaded
const WIDGET_TIMEOUT_MS = 25000; // Scribbr's tool mounts its JS asynchronously (init-loader state)
const SCAN_TIMEOUT_MS = 55000; // slow backend runs land here instead of N/A; watchdog is 110s
const SCORE_SETTLE_MS = 12000; // count-up animation settle budget
const COOLDOWN_MS = 15 * 60 * 1000;
const MIN_WORDS = 40; // Scribbr requires "at least 40 words to detect AI content"
// The widget's model is NONDETERMINISTIC on long inputs (same text, same A/B
// bucket: 27/35/36/54/70/86 on a ~470-word sample) but stable on short ones
// (0/0/0/0/0/0 on the same text's first ~900 chars, across all buckets).
// Scan a deterministic excerpt inside the verified-stable regime.
const SCRIBBR_EXCERPT_CHARS = 900;
// The page runs an A/B test (`ai-tools-native`) with 3 variants drawn at
// random PER PAGE LOAD: bucket 0 renders a legacy third-party iframe tool
// (no textarea - unscannable), buckets 1/2 render the native tool. Buckets
// near-agree on stable texts (16 vs 17) so we pin one deterministically and
// answer the assignment endpoint ourselves; a slow assignment also caused
// the historic "widget never mounted" flakes (10s fetch timeout).
const PINNED_AB_VARIANT = 1;

function loadSession() {
  try {
    const raw = JSON.parse(fs.readFileSync(SESSION_FILE, 'utf8'));
    if (raw && Array.isArray(raw.cookies) && raw.cookies.length) {
      return { cookies: raw.cookies, userAgent: raw.userAgent || null };
    }
  } catch {}
  return { cookies: null, userAgent: null };
}

/**
 * Persist the LIVE session (cookie jar + user agent) after a run where the
 * tool actually mounted. This is the self-sustaining half of the saved-
 * session-cookies method: a session that passed Cloudflare's per-launch
 * verdict keeps the tool when its cookies are replayed, so every successful
 * run carries the next run's clearance forward (cookies expire — __cf_bm is
 * a ~30min token — so replaying them matters more than one good bake).
 */
async function saveSession(page) {
  try {
    const [cookies, userAgent] = await Promise.all([
      page.cookies(),
      page.evaluate(() => navigator.userAgent),
    ]);
    fs.writeFileSync(SESSION_FILE, JSON.stringify({ savedAt: new Date().toISOString(), userAgent, cookies }, null, 2));
  } catch {} // session saving is best-effort; a read-only workspace must not kill scoring
}

/** Parse ".ai-detector-widget__score-number" text ('--' while idle). */
function parseScoreNumber(text) {
  const m = String(text || '').trim().match(/^(\d{1,3})(?:([.,]\d+))?/);
  if (!m) return null;
  const value = parseFloat(m[1] + (m[2] || '').replace(',', '.'));
  return value >= 0 && value <= 100 ? value : null;
}

function countWords(text) {
  return String(text || '').split(/\s+/).filter(Boolean).length;
}

/**
 * Deterministic excerpt for the scan. The widget model goes unstable on long
 * inputs (see SCRIBBR_EXCERPT_CHARS note) — keep the head of the text, cut at
 * a word boundary.
 */
function excerptForScan(text, cap) {
  const value = String(text || '');
  const limit = cap || SCRIBBR_EXCERPT_CHARS;
  if (value.length <= limit) return value;
  let cut = value.lastIndexOf(' ', limit);
  cut = Math.max(cut, value.lastIndexOf('\n', limit));
  if (cut < limit * 0.5) cut = limit; // no boundary found: hard cut
  return value.slice(0, cut).replace(/\s+$/, ''); // keep the scan input clean
}

/**
 * Build the canned ab-variant response body for a test-assignment request.
 * The endpoint is called as `.../ab-variant?tests=<id>:<variantCount>:<sig>`
 * (possibly several comma-separated tests); pin every requested test to
 * PINNED_AB_VARIANT (fallback 0 when the count is smaller).
 */
function pinnedVariantBody(url) {
  const body = { excluded: [] };
  let requested = [];
  try {
    const q = String(url).split('?')[1] || '';
    const tests = (q.match(/tests=([^&]*)/) || [])[1];
    if (tests) requested = decodeURIComponent(tests).split(',');
  } catch {}
  const variants = {};
  for (const entry of requested.length ? requested : ['ai-tools-native:3:']) {
    const [id, countStr] = String(entry).split(':');
    if (!id) continue;
    const count = Number(countStr);
    const variant = Number.isFinite(count) && PINNED_AB_VARIANT >= count ? 0 : PINNED_AB_VARIANT;
    variants[id] = variant;
  }
  body.variants = variants;
  return JSON.stringify(body);
}

/**
 * Convert the headline gauge to AI likelihood 0-100. The gauge alternates
 * meaning through its caption ("N% of text is likely Human" / "likely AI"),
 * so the number alone is directionless.
 */
function headlineToAiLikelihood(score, caption) {
  const cap = String(caption || '');
  if (/\blikely\s+human\b/i.test(cap)) return Math.round((100 - score) * 2) / 2; // keep 0.5 steps exact
  if (/\blikely\s+ai\b/i.test(cap)) return score;
  return null;
}

// Private stealth browser, launched lazily and reused across runs (the
// baked session cookies stay warm in the resident browser, too).
let browserPromise = null;

async function getScribbrBrowser() {
  if (browserPromise) return browserPromise;
  browserPromise = puppeteer
    .launch({ headless: true, args: ['--no-sandbox'] })
    .catch((err) => { browserPromise = null; throw err; });
  const browser = await browserPromise;
  browser.on('disconnected', () => { browserPromise = null; });
  return browser;
}

function closeScribbrBrowser() {
  const p = browserPromise;
  browserPromise = null;
  if (!p) return Promise.resolve();
  return p.then((b) => b.close()).catch(() => {});
}

class ScribbrDetector extends AiDetector {
  constructor() {
    super('scribbr', 'Scribbr');
    this.ownsBrowser = true; // checked by index.js: a failure here must not drop the shared browser
    this.throttledUntil = 0;
    // Cloudflare grace + async tool mount + scan can legitimately run ~90s.
    this.timeoutMs = 110000;
  }

  /** index.js failure hook: drop the private stealth browser so the next run
   * relaunches and reloads a re-baked session file. */
  closeResources() {
    return closeScribbrBrowser();
  }

  async detect(text) {
    if (Date.now() < this.throttledUntil) {
      const mins = Math.ceil((this.throttledUntil - Date.now()) / 60000);
      throw new Error(`rate-limit cooldown (${mins}m left)`);
    }
    const words = countWords(text);
    if (words < MIN_WORDS) {
      throw new Error(`below Scribbr's ${MIN_WORDS}-word minimum (${words} words)`);
    }
    // The model is nondeterministic on long inputs; scan a stable head
    // excerpt instead (see SCRIBBR_EXCERPT_CHARS).
    const excerpt = excerptForScan(text, SCRIBBR_EXCERPT_CHARS);

    const { cookies, userAgent } = loadSession();
    const browser = await getScribbrBrowser();
    let page = null;
    try {
      // Scribbr's tool mounts its JS asynchronously and the mount is
      // intermittently slow (init-loader state) — allow one fresh reload on a
      // NEW page (a CDP page object stays bound to its closed target; every
      // page-level setting below must therefore live inside the loop).
      let mounted = false;
      for (let attempt = 1; attempt <= 2 && !mounted; attempt++) {
        if (page) await page.close().catch(() => {});
        if (attempt > 1) await new Promise((r) => setTimeout(r, 4000));
        page = await browser.newPage();

        await page.setExtraHTTPHeaders({ 'Accept-Language': 'en-US,en;q=0.9' });
        // Randomized viewport so Cloudflare cannot pin one fingerprint (blog method).
        await page.setViewport({
          width: 1024 + Math.floor(Math.random() * 100),
          height: 768 + Math.floor(Math.random() * 100),
        });
        // Cloudflare binds session verdicts to the user agent that earned
        // them, so a replayed jar must go out under its UA. Stealth's own UA
        // is the same Chrome-build string, so this stays coherent.
        if (userAgent) await page.setUserAgent(userAgent);
        if (cookies) await page.setCookie(...cookies);
        // Pin the A/B bucket (see PINNED_AB_VARIANT): answer the assignment
        // request ourselves with the preferred variant instead of drawing a
        // random bucket. Everything else passes through untouched.
        await page.setRequestInterception(true);
        page.on('request', (req) => {
          if (/ab-variant/i.test(req.url())) {
            req.respond({
              status: 200,
              contentType: 'application/json',
              body: pinnedVariantBody(req.url()),
            });
            return;
          }
          req.continue();
        });

        await page.goto(DETECTOR_URL, { waitUntil: 'domcontentloaded', timeout: GOTO_TIMEOUT_MS });
        // The interstitial title arrives FIRST and clears a few seconds later;
        // never treat "just a moment" as final until the grace window is spent
        // (the blog warning: grabbing the HTML during the challenge reads the
        // challenge page instead of the target).
        const challengeStart = Date.now();
        while (
          new RegExp(CHALLENGE_RE.source, 'i').test(await page.title()) &&
          Date.now() - challengeStart < CHALLENGE_GRACE_MS
        ) {
          await new Promise((r) => setTimeout(r, 1000));
        }
        if (new RegExp(CHALLENGE_RE.source, 'i').test(await page.title())) {
          throw new Error('cloudflare challenge - rerun detectors/bake-scribbr-session.js');
        }
        // Give the deferred tool bundles a chance to land before polling.
        await page.waitForNetworkIdle({ idleTime: 700, timeout: 8000 }).catch(() => {});
        mounted = await page
          .waitForFunction(
            (sel) => !!document.querySelector(sel),
            { timeout: WIDGET_TIMEOUT_MS, polling: 750 },
            TEXTAREA_SELECTOR
          )
          .then(() => true)
          .catch(() => false);
      }
      if (!mounted) {
        throw new Error('Scribbr widget never mounted (title: ' + (await page.title()) + ')');
      }
      // Carry this passing session forward for the next launch (saved session
      // cookies — the core of the bypass method).
      await saveSession(page);

      // No page.click here: the textarea sits under an overlay div in
      // Scribbr's layout ("Node is covered by <div>"). The native value setter
      // + input event below is how React-controlled text is committed.
      await page.evaluate((sel, value) => {
        const ta = document.querySelector(sel);
        const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, 'value').set;
        setter.call(ta, value);
        ta.dispatchEvent(new Event('input', { bubbles: true }));
        ta.dispatchEvent(new Event('change', { bubbles: true }));
      }, TEXTAREA_SELECTOR, excerpt);
      await new Promise((r) => setTimeout(r, 500));

      const submitted = await page.waitForFunction(
        (sel) => {
          const b = document.querySelector(sel);
          return b && !b.disabled && b.offsetParent !== null;
        },
        { timeout: WIDGET_TIMEOUT_MS, polling: 500 },
        SUBMIT_SELECTOR
      );
      if (!submitted) throw new Error('"Detect AI" button never enabled (word minimum not registered?)');
      await page.click(SUBMIT_SELECTOR);

      await page.waitForFunction(
        (numberSel, captionSel, limitSrc) => {
          const el = document.querySelector(numberSel);
          const caption = String((document.querySelector(captionSel) || {}).textContent || '');
          // The headline is final only when the caption switched from
          // "Add words to begin" to a "likely ..." verdict.
          if (el && /^\d{1,3}([.,]\d+)?$/.test(String(el.textContent || '').trim()) && /likely/i.test(caption)) return true;
          return new RegExp(limitSrc, 'i').test(document.body.innerText);
        },
        { timeout: SCAN_TIMEOUT_MS, polling: 1000 },
        SCORE_NUMBER_SELECTOR,
        SCORE_CAPTION_SELECTOR,
        LIMIT_RE.source
      );

      // The score can be a count-up animation; a first digit may be an
      // intermediate value (observed 38 -> 84 mid-animation). Stabilize: wait
      // for two consecutive identical readings before trusting any number.
      const readScore = async () => {
        const n = await page.evaluate((sel) => {
          const el = document.querySelector(sel);
          return el ? el.textContent : null;
        }, SCORE_NUMBER_SELECTOR);
        return parseScoreNumber(n);
      };

      let score = null;
      let prev = null;
      const settleStart = Date.now();
      while (Date.now() - settleStart < SCORE_SETTLE_MS) {
        score = await readScore();
        if (score === null) break; // '--' or replaced markup -> let limit check handle it
        if (score === prev) break;
        prev = score;
        await new Promise((r) => setTimeout(r, 1200));
      }

      const raw = await page.evaluate(
        (captionSel) => ({
          caption: (document.querySelector(captionSel) || {}).textContent || null,
          body: document.body.innerText.slice(0, 4000),
        }),
        SCORE_CAPTION_SELECTOR
      );
      if (score === null) {
        if (LIMIT_RE.test(raw.body)) {
          this.throttledUntil = Date.now() + COOLDOWN_MS;
          throw new Error('rate-limited (backing off 15m)');
        }
        throw new Error(`could not parse Scribbr result (caption: ${String(raw.caption).slice(0, 60)})`);
      }
      // Scribbr's headline gauge alternates meaning via its caption:
      // "N% of text is likely Human" vs "N% of text is likely AI".
      // The contract wants AI likelihood 0-100 in BOTH cases.
      const aiLikelihood = headlineToAiLikelihood(score, raw.caption);
      if (aiLikelihood === null) {
        throw new Error(`unrecognized Scribbr headline direction (caption: ${String(raw.caption).slice(0, 60)})`);
      }
      return aiLikelihood;
    } finally {
      if (page) await page.close().catch(() => {});
    }
  }
}

module.exports = {
  ScribbrDetector,
  loadSession,
  parseScoreNumber,
  headlineToAiLikelihood,
  excerptForScan,
  pinnedVariantBody,
  countWords,
  getScribbrBrowser,
  closeScribbrBrowser,
  MIN_WORDS,
  SCRIBBR_EXCERPT_CHARS,
  PINNED_AB_VARIANT,
};
