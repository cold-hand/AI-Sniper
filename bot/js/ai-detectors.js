/**
 * External AI detectors via headless Chrome (puppeteer-extra + stealth).
 *
 * - ZeroGPT: https://www.zerogpt.com — free web UI, no login needed.
 *   Stealth is required: plain headless gets a fingerprinted, constant
 *   (wrong) score; stealth matches the real browser result.
 * - Copyleaks was evaluated and dropped (the web scan requires a signed-in
 *   session; anonymous scans silently no-op). Re-add as a sibling function
 *   if a logged-in profile or API key ever lands.
 *
 * Best-effort: failures never block the AI-Sniper alert — callers get an
 * {error} entry and surface "unavailable" in Discord.
 */
'use strict';

const puppeteer = require('puppeteer-extra');
const StealthPlugin = require('puppeteer-extra-plugin-stealth');

puppeteer.use(StealthPlugin());

const MAX_CHARS = 12000;
const SCAN_TIMEOUT_S = 75;

async function launchBrowser() {
  return puppeteer.launch({
    headless: true,
    args: ['--no-sandbox', '--disable-blink-features=AutomationControlled'],
  });
}

// Anchor percentage parsing to the actual result block ("Your Text is ... <n>%"),
// never to marketing stats ("Next best: 75.6% AI HUMANIZER ...") which appear earlier in the DOM.
const RESULT_RE = /Your Text is[\s\S]{0,300}?(\d+(?:\.\d+)?)\s*%/i;
const CAPTCHA_RE = /captcha|unusual activity|too many requests|try again later/i;

async function scanZeroGPT(page, text) {
  await page.goto('https://www.zerogpt.com/', { waitUntil: 'domcontentloaded', timeout: 60000 });
  await new Promise((r) => setTimeout(r, 4000)); // let React mount
  await page.click('#textArea');
  await page.evaluate((t) => {
    const ta = document.querySelector('#textArea');
    const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, 'value').set;
    setter.call(ta, t);
    ta.dispatchEvent(new Event('input', { bubbles: true }));
    ta.dispatchEvent(new Event('change', { bubbles: true }));
  }, text);
  await new Promise((r) => setTimeout(r, 1000));
  const clicked = await page.evaluate(() => {
    const b = [...document.querySelectorAll('button')].find((el) => /detect text/i.test(el.innerText || ''));
    if (!b) return false;
    b.click();
    return true;
  });
  if (!clicked) throw new Error('ZeroGPT "Detect Text" button not found');
  await page.waitForFunction(
    (resultSrc, captchaSrc) => {
      const t = document.body.innerText;
      return new RegExp(resultSrc, 'i').test(t) || new RegExp(captchaSrc, 'i').test(t);
    },
    { timeout: SCAN_TIMEOUT_S * 1000, polling: 750 },
    RESULT_RE.source,
    CAPTCHA_RE.source
  );
  const raw = await page.evaluate(() => document.body.innerText);
  if (CAPTCHA_RE.test(raw) && !RESULT_RE.test(raw)) {
    throw new Error('ZeroGPT rate-limit/captcha page');
  }
  const m = raw.match(RESULT_RE);
  if (!m) throw new Error('could not parse ZeroGPT result');
  return parseFloat(m[1]);
}

/**
 * Run external detectors on the text. Always resolves: per-detector errors
 * are captured, never thrown.
 * @returns {{zerogpt: {score?: number, error?: string}}}
 */
async function checkExternalDetectors(text) {
  const trimmed = String(text || '').slice(0, MAX_CHARS);
  let browser;
  try {
    browser = await launchBrowser();
  } catch (err) {
    return { zerogpt: { error: `browser launch failed: ${err.message}` } };
  }
  try {
    const page = await browser.newPage();
    try {
      return { zerogpt: { score: await scanZeroGPT(page, trimmed) } };
    } catch (err) {
      return { zerogpt: { error: err.message } };
    } finally {
      await page.close().catch(() => {});
    }
  } finally {
    await browser.close().catch(() => {});
  }
}

module.exports = { checkExternalDetectors };
