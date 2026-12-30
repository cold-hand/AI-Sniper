'use strict';

/**
 * Detector registry (IoC). The bot asks this module for external scores;
 * it never references vendors directly. Add a detector by:
 *   1. subclassing AiDetector (see ./contract.js + ./zerogpt.js for the pattern)
 *   2. registering it below (order = display order in Discord)
 * Scribbr runs behind an interactive Cloudflare wall, so it owns a
 * stealth-patched browser + a baked session cookie (see ./scribbr.js and
 * detectors/bake-scribbr-session.js — rerun the bake when it reports
 * "cloudflare challenge").
 * Copyleaks is the OFFICIAL-API lane (its free web scan is gated by an
 * interactive Turnstile that automation cannot pass reliably). It registers
 * only when COPILEAKS_ENABLED=true AND COPILEAKS_EMAIL + COPILEAKS_API_KEY
 * are set (enabled keyless = loud error) — see ./copyleaks.js; each scan
 * consumes API credits.
 */
const { AiDetector } = require('./contract');
const { getBrowser, closeBrowser } = require('./browser');
const { ZeroGptDetector } = require('./zerogpt');
const { ScribbrDetector, closeScribbrBrowser } = require('./scribbr');
const { CopyleaksDetector, resolveCopyleaksConfig } = require('./copyleaks');

const WATCHDOG_MS = 60000;

function buildCopyleaksDetector() {
  const config = resolveCopyleaksConfig(process.env);
  return config ? new CopyleaksDetector(config) : null;
}

const copyleaksDetector = buildCopyleaksDetector();

const registry = [new ZeroGptDetector(), new ScribbrDetector(), ...(copyleaksDetector ? [copyleaksDetector] : [])];

/** Register a detector at runtime (tests, future vendors). Returns an unregister fn. */
function registerDetector(detector) {
  if (!(detector instanceof AiDetector)) throw new TypeError('registerDetector expects an AiDetector');
  registry.push(detector);
  return () => {
    const i = registry.indexOf(detector);
    if (i >= 0) registry.splice(i, 1);
  };
}

const MAX_CHARS = 12000;

/**
 * Run every registered detector on the text. Always resolves.
 * @param {string} text
 * @param {{ detectors?: AiDetector[] }} [opts]  override registry (used by tests)
 * @returns {Promise<Record<string, {score?: number, error?: string, label: string}>>}
 */
async function checkExternalDetectors(text, opts = {}) {
  const detectors = opts.detectors || registry;
  const trimmed = String(text || '').slice(0, MAX_CHARS);
  const out = {};
  let browser = null;
  let browserBroke = false;
  try {
    for (const detector of detectors) {
      let watchdog = null;
      try {
        // Only browser-owning detectors skip the shared headless browser.
        if (!detector.ownsBrowser && !browser) browser = await getBrowser();
        // Detectors may declare a longer budget (Scribbr pays Cloudflare +
        // async tool-mount waits); everyone else gets WATCHDOG_MS.
        const budgetMs = detector.timeoutMs || WATCHDOG_MS;
        const score = await Promise.race([
          detector.detect(trimmed, { browser }),
          // The watchdog timer must be cleared afterwards or its pending
          // handle keeps the event loop (and every test run) alive.
          new Promise((_, reject) => {
            watchdog = setTimeout(
              () => reject(new Error(`timed out after ${Math.round(budgetMs / 1000)}s`)),
              budgetMs
            );
          }),
        ]);
        out[detector.name] = { score, label: detector.label };
      } catch (err) {
        // Shared browser may be in a bad state — drop it so later detectors get
        // a fresh one. Browser-owning detectors clean their own resources
        // instead (Scribbr closes its private stealth browser so the next run
        // reloads a re-baked jar; Copyleaks' API lane closes nothing).
        if (!detector.ownsBrowser) {
          browserBroke = true;
          browser = null;
        } else if (detector.closeResources) {
          await detector.closeResources();
        }
        out[detector.name] = { error: (err && err.message) || String(err), label: detector.label };
      } finally {
        clearTimeout(watchdog);
      }
    }
  } finally {
    if (browserBroke) await closeBrowser();
  }
  return out;
}

module.exports = { checkExternalDetectors, registerDetector, getDetectors: () => [...registry] };
