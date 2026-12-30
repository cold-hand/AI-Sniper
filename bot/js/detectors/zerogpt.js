'use strict';

const { AiDetector } = require('./contract');

// Anchor percentage parsing to the result block ("Your Text is ... <n>%"), never
// to marketing stats ("Next best: 75.6% AI HUMANIZER ...") which appear earlier in the DOM.
const RESULT_RE = /Your Text is[\s\S]{0,300}?(\d+(?:\.\d+)?)\s*%/i;
const LIMIT_RE = /captcha|verify you are human|too many requests|rate.?limit|daily limit|limit exceeded|try again later|unusual activity|suspicious activity|access denied|blocked/i;
const SCAN_TIMEOUT_MS = 45000;
const GOTO_TIMEOUT_MS = 30000;
const COOLDOWN_MS = 10 * 60 * 1000;

class ZeroGptDetector extends AiDetector {
  constructor() {
    super('zerogpt', 'ZeroGPT');
    this.throttledUntil = 0;
  }

  async detect(text, { browser }) {
    if (Date.now() < this.throttledUntil) {
      const mins = Math.ceil((this.throttledUntil - Date.now()) / 60000);
      throw new Error(`rate-limit cooldown (${mins}m left)`);
    }
    const page = await browser.newPage();
    try {
      await page.goto('https://www.zerogpt.com/', { waitUntil: 'domcontentloaded', timeout: GOTO_TIMEOUT_MS });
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
      if (!clicked) throw new Error('"Detect Text" button not found');

      await page.waitForFunction(
        (resultSrc, limitSrc) => {
          const t = document.body.innerText;
          return new RegExp(resultSrc, 'i').test(t) || new RegExp(limitSrc, 'i').test(t);
        },
        { timeout: SCAN_TIMEOUT_MS, polling: 750 },
        RESULT_RE.source,
        LIMIT_RE.source
      );
      const raw = await page.evaluate(() => document.body.innerText);
      const m = raw.match(RESULT_RE);
      if (LIMIT_RE.test(raw) && !m) {
        this.throttledUntil = Date.now() + COOLDOWN_MS;
        throw new Error('rate-limited (backing off 10m)');
      }
      if (!m) throw new Error('could not parse result');
      return parseFloat(m[1]);
    } finally {
      await page.close().catch(() => {});
    }
  }
}

module.exports = { ZeroGptDetector };
