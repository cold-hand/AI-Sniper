'use strict';

/**
 * Contract every external AI detector implements.
 *
 * IoC: concrete detectors are registered with ./index.js (registerDetector);
 * the bot never references a specific vendor, only the contract.
 */
class AiDetector {
  /**
   * @param {string} name  machine key used in results, e.g. 'zerogpt'
   * @param {string} label human label used in output,  e.g. 'ZeroGPT'
   *
   * Optional self-declared knobs read by ./index.js:
   *   - ownsBrowser: true  -> the detector manages its own browser; a failure
   *     here must not drop the shared browser, and index.js closes it instead
   *     (closeScribbrBrowser-style export expected on the module).
   *   - timeoutMs: number  -> per-detector watchdog budget; default is
   *     WATCHDOG_MS (60s).
   */
  constructor(name, label) {
    if (new.target === AiDetector) throw new Error('AiDetector is abstract — subclass it');
    if (!name || !label) throw new Error('detector requires name and label');
    this.name = name;
    this.label = label;
  }

  /**
   * @param {string} text post text to score (already trimmed/capped)
   * @param {{ browser: import('puppeteer').Browser }} ctx shared headless browser
   * @returns {Promise<number>} AI likelihood 0-100
   * @throws on any failure (timeouts, rate-limit, parse errors) — callers convert to {error}
   */
  // eslint-disable-next-line no-unused-vars
  async detect(text, ctx) {
    throw new Error(`${this.name}: detect() not implemented`);
  }
}

module.exports = { AiDetector };
