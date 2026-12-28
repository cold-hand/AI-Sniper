/**
 * ZeroGPT free-tier check via headless browser automation.
 *
 * NOTE: automates the free web UI, which is against ZeroGPT's intended use and
 * may break or get rate-/captcha-limited at any time. Used here as an optional,
 * best-effort second opinion next to AI-Sniper — never as the sole signal.
 * Enable with ZEROGPT_ENABLED=true (default off).
 */
'use strict';

const ZG_URL = 'https://www.zerogpt.com/';
const MAX_CHARS = 12000; // free tier allows 15,000; keep headroom
const CHECK_TIMEOUT_MS = 60000;

// Parse the score out of the page's rendered result text.
function parseZeroGptScore(text) {
  const m = text.match(/(\d+(?:\.\d+)?)\s*%\s*AI/i);
  if (!m) return null;
  const verdictMatch = text.match(/Your Text is[\s\S]{0,80}/i);
  return {
    score: parseFloat(m[1]),
    verdict: verdictMatch ? verdictMatch[0].trim() : null,
  };
}

/**
 * Run one text through ZeroGPT in the given (shared) browser.
 * Returns { score, verdict } (score is "% AI", 0-100) or throws on failure.
 */
async function checkZeroGPT(browser, text) {
  const page = await browser.newPage();
  try {
    await page.goto(ZG_URL, { waitUntil: 'networkidle2', timeout: 45000 });
    const trimmed = String(text).slice(0, MAX_CHARS);

    await page.click('#textArea');
    // React-controlled textarea: set via the native setter + input event
    await page.evaluate((t) => {
      const ta = document.querySelector('#textArea');
      const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, 'value').set;
      setter.call(ta, t);
      ta.dispatchEvent(new Event('input', { bubbles: true }));
    }, trimmed);

    const clicked = await page.evaluate(() => {
      const b = [...document.querySelectorAll('button')].find((el) => /detect text/i.test(el.innerText || ''));
      if (!b) return false;
      b.click();
      return true;
    });
    if (!clicked) throw new Error('"Detect Text" button not found');

    await page.waitForFunction(
      () => /\d+(\.\d+)?\s*%\s*AI/i.test(document.body.innerText) || /unusual activity|captcha|try again later|too many/i.test(document.body.innerText),
      { timeout: CHECK_TIMEOUT_MS, polling: 750 }
    );
    const raw = await page.evaluate(() => document.body.innerText);
    if (/captcha|unusual activity|too many/i.test(raw)) {
      throw new Error('ZeroGPT is rate-limiting or captcha-walling this session');
    }
    const parsed = parseZeroGptScore(raw);
    if (!parsed) throw new Error('could not parse ZeroGPT result text');
    return parsed;
  } finally {
    await page.close().catch(() => {});
  }
}

module.exports = { checkZeroGPT, parseZeroGptScore };
