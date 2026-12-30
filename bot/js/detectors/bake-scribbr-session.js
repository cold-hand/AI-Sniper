'use strict';

/**
 * One-time (and refresh) Cloudflare session bake for the Scribbr detector.
 *
 * Scribbr.com sits behind an interactive Cloudflare Turnstile challenge that
 * does not clear from automated traffic (see detectors/index.js comment). The
 * fix, per the browserless "Bypass Cloudflare with Puppeteer" method, is a
 * stealth-patched browser solving the challenge ONCE in headed mode (real
 * click on "Verify you are human"), then persisting its cookies so future
 * headless launches reuse the clearance like a returning visitor.
 *
 * Run:  node detectors/bake-scribbr-session.js
 *   - opens a visible Chrome window on scribbr.com/ai-detector
 *   - waits (up to SCribbr bake MAX_WAIT_MS) for the challenge to clear
 *   - save cookies + userAgent to detectors/.scribbr-session.json (gitignored)
 *   - closes. Re-run whenever the headless detector reports `challenge` errors.
 */

const fs = require('fs');
const path = require('path');
const puppeteer = require('puppeteer-extra');
const StealthPlugin = require('puppeteer-extra-plugin-stealth');

puppeteer.use(StealthPlugin());

const SESSION_FILE = path.join(__dirname, '.scribbr-session.json');
const URL = 'https://www.scribbr.com/ai-detector/';
const MAX_WAIT_MS = 5 * 60 * 1000;
const POLL_MS = 2000;

function loadSession() {
  try {
    const raw = JSON.parse(fs.readFileSync(SESSION_FILE, 'utf8'));
    if (raw && Array.isArray(raw.cookies)) return raw;
  } catch {}
  return null;
}

async function main() {
  const prior = loadSession();
  const browser = await puppeteer.launch({ headless: false, args: ['--no-sandbox'] });
  try {
    const page = await browser.newPage();
    if (prior && prior.userAgent) {
      // Clearance is bound to the user agent that earned it.
      await page.setUserAgent(prior.userAgent);
    }
    if (prior) await page.setCookie(...prior.cookies);
    await page.goto(URL, { waitUntil: 'domcontentloaded', timeout: 45000 });

    const start = Date.now();
    while (Date.now() - start < MAX_WAIT_MS) {
      const title = await page.title();
      if (!/just a moment|attention required/i.test(title)) break;
      await new Promise((r) => setTimeout(r, POLL_MS));
    }
    const finalTitle = await page.title();
    if (/just a moment|attention required/i.test(finalTitle)) {
      throw new Error(`challenge never cleared (title: "${finalTitle}")`);
    }
    // Let the page finish hydrating so the jar gathers the site's own cookies
    // (scribbr_uid, CookieConsent, ...) alongside Cloudflare's tokens.
    await page.waitForNetworkIdle({ idleTime: 700, timeout: 15000 }).catch(() => {});
    await new Promise((r) => setTimeout(r, 5000));

    const userAgent = await page.evaluate(() => navigator.userAgent);
    const cookies = await page.cookies();
    fs.writeFileSync(SESSION_FILE, JSON.stringify({ savedAt: new Date().toISOString(), userAgent, cookies }, null, 2));
    console.log(`OK: saved ${cookies.length} cookies + userAgent -> ${SESSION_FILE}`);

    // Form probe for detector wiring (best-effort).
    try {
      const probe = await page.evaluate(() => ({
        title: document.title,
        textareas: [...document.querySelectorAll('textarea')].map((t) => ({ id: t.id, ph: (t.placeholder || '').slice(0, 60), cls: t.className.slice(0, 60) })),
        buttons: [...document.querySelectorAll('button')].slice(0, 20).map((b) => ({ txt: (b.innerText || '').trim().slice(0, 40), id: b.id, type: b.type })),
        h1: (document.querySelector('h1') || {}).innerText || null,
      }));
      console.log('FORM_PROBE ' + JSON.stringify(probe));
    } catch (e) {
      console.warn('form probe failed:', e.message);
    }
  } finally {
    await browser.close().catch(() => {});
  }
}

main().catch((err) => {
  console.error('BAKE FAILED:', err.message);
  process.exitCode = 1;
});
