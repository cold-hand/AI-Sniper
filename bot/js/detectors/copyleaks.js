'use strict';

/**
 * Copyleaks AI Text Detector - OFFICIAL API lane (deterministic; no browser).
 *
 * Chosen by Erica 2026-12-30 after the web-UI lane proved unreliable: the free
 * on-site scan is gated by an interactive Cloudflare Turnstile that automation
 * could not pass (1 completion in 7 attempts; full record in the skill
 * reference `web-detector-comparison.md`). The official API returns the
 * classification synchronously in the same call.
 *
 * Opt-in contract (mirrors the python ZeroGptInspector policy):
 *   - registers ONLY when COPILEAKS_ENABLED=true AND COPILEAKS_EMAIL and
 *     COPILEAKS_API_KEY are set; enabled keyless = loud error at require time
 *   - a key alone registers nothing (sending text to a third party must be a
 *     deliberate, configured decision)
 *   - every scan consumes Copyleaks credits (see scannedDocument.actualCredits
 *     in the response / console)
 *   - unit tests must never run with these env values set
 *
 * API contract (docs.copyleaks.com):
 *   POST https://id.copyleaks.com/v3/account/login/api  {email, key}
 *     -> { access_token, ".expires" }  (48h; cached until margin)
 *   POST https://api.copyleaks.com/v2/writer-detector/{scanId}/check
 *     Authorization: Bearer <token>
 *     body { text (>=255 chars), sandbox?, sensitivity? }
 *     -> { summary: { ai: 0..1, human }, results, scannedDocument {...} }
 *   summary.ai = share of the text's words classified AI-generated.
 */

const { AiDetector } = require('./contract');

const LOGIN_URL = 'https://id.copyleaks.com/v3/account/login/api';
const CHECK_URL_BASE = 'https://api.copyleaks.com/v2/writer-detector/';
const MIN_CHARS = 255; // API minimum; shorter texts are rejected before any network call
const TOKEN_MARGIN_MS = 60 * 1000; // refresh a cached token 60s before expiry

// Typed errors so the ensemble's omit-on-failure contract can distinguish causes.
class CopyleaksUnavailableError extends Error {}
class CopyleaksTextTooShortError extends CopyleaksUnavailableError {}
class CopyleaksResponseError extends CopyleaksUnavailableError {}
class CopyleaksCreditsError extends CopyleaksUnavailableError {}

/**
 * Pure env -> config resolver (unit-tested; index.js calls it with process.env).
 * Returns null when the lane is off; throws when enabled but incomplete.
 */
function resolveCopyleaksConfig(env) {
  const enabled = String(env.COPILEAKS_ENABLED || '').trim().toLowerCase() === 'true';
  if (!enabled) return null;
  const email = String(env.COPILEAKS_EMAIL || '').trim();
  const apiKey = String(env.COPILEAKS_API_KEY || '').trim();
  if (!email || !apiKey) {
    throw new Error('COPILEAKS_ENABLED=true requires COPILEAKS_EMAIL and COPILEAKS_API_KEY');
  }
  return {
    email,
    apiKey,
    sandbox: String(env.COPILEAKS_SANDBOX || '').trim().toLowerCase() === 'true',
  };
}

// 48h login token, cached at module level and reused across scans.
let auth = { token: null, expiresAtMs: 0 };

function toNumber(value) {
  const n = Number(value);
  return Number.isFinite(n) ? n : null;
}

async function login(email, apiKey, deps) {
  let res;
  try {
    res = await deps.fetch(LOGIN_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
      body: JSON.stringify({ email, key: apiKey }),
    });
  } catch (err) {
    throw new CopyleaksUnavailableError(`login transport failed: ${(err && err.message) || err}`);
  }
  if (res.status !== 200) {
    throw new CopyleaksUnavailableError(`login failed with HTTP ${res.status}`);
  }
  const payload = await res.json().catch(() => null);
  const token = payload && payload.access_token;
  const expires = payload && toNumber(new Date(payload['.expires']).getTime());
  if (!token || !expires) {
    throw new CopyleaksResponseError('login payload missing access_token/.expires');
  }
  auth = { token, expiresAtMs: expires };
  return token;
}

async function getAuthToken(email, apiKey, deps) {
  if (auth.token && deps.now() < auth.expiresAtMs - TOKEN_MARGIN_MS) {
    return auth.token;
  }
  return login(email, apiKey, deps);
}

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

/**
 * Submit the check POST. Policy mirrors the ZeroGPT inspector: two attempts,
 * retry on transport errors and 5xx only; 4xx fails immediately (402 credits /
 * 400 payload are not transient); 401 forces one token refresh round.
 */
async function postCheckWithRetry(deps, scanId, body, email, apiKey) {
  const url = `${CHECK_URL_BASE}${encodeURIComponent(scanId)}/check`;
  let refreshed = false;
  for (let attempt = 1; attempt <= 2; attempt++) {
    const token = await getAuthToken(email, apiKey, deps);
    let res;
    try {
      res = await deps.fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: 'application/json', Authorization: `Bearer ${token}` },
        body: JSON.stringify(body),
      });
    } catch (err) {
      if (attempt === 2) {
        throw new CopyleaksUnavailableError(`scan transport failed: ${(err && err.message) || err}`);
      }
      await sleep(2000);
      continue;
    }
    if (res.status === 200) return res.json();
    if (res.status === 401 && !refreshed) {
      // Token went stale mid-flight: refresh once outside the retry budget.
      refreshed = true;
      auth = { token: null, expiresAtMs: 0 };
      await login(email, apiKey, deps);
      attempt -= 1; // do not burn an attempt on the refresh round
      continue;
    }
    if (res.status === 402) {
      const text = await res.text().catch(() => '');
      throw new CopyleaksCreditsError(`copyleaks credits exhausted (HTTP 402)${text ? `: ${text.slice(0, 120)}` : ''}`);
    }
    if (res.status >= 500 && attempt === 1) {
      await sleep(2000);
      continue;
    }
    const text = await res.text().catch(() => '');
    throw new CopyleaksUnavailableError(`scan failed with HTTP ${res.status}${text ? `: ${text.slice(0, 160)}` : ''}`);
  }
  throw new CopyleaksUnavailableError('scan failed (retries exhausted)');
}

/** Parse the synchronous result into the contract's AI-likelihood 0-100. */
function extractScore(payload) {
  const summary = payload && payload.summary;
  const raw = Number(summary && summary.ai);
  if (!payload || !Number.isFinite(raw)) {
    const snippet = payload ? JSON.stringify(payload).slice(0, 160) : 'empty body';
    throw new CopyleaksResponseError(`unexpected Copyleaks payload (no summary.ai): ${snippet}`);
  }
  if (raw < 0 || raw > 1) {
    throw new CopyleaksResponseError(`summary.ai out of [0,1]: ${raw}`);
  }
  const score = Math.round(raw * 1000) / 10; // 0.372 -> 37.2, keep 0.1 steps exact
  return Math.min(100, Math.max(0, score));
}

function makeScanId(deps) {
  // 3-36 chars, unique per scan, bot-attributable: cl-<base36 time>-<rand6>
  return `cl-${deps.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`.slice(0, 36);
}

class CopyleaksDetector extends AiDetector {
  constructor(config) {
    super('copyleaks', 'Copyleaks');
    this.email = config.email;
    this.apiKey = config.apiKey;
    this.sandbox = !!config.sandbox;
    this.ownsBrowser = true; // no shared headless browser is needed or used
    // Injectable for offline tests (httpx.MockTransport pattern from the
    // python ZeroGPT client): default to the platform fetch.
    this.deps = {
      fetch: config.fetchImpl || globalThis.fetch,
      now: config.nowImpl || (() => Date.now()),
    };
  }

  async detect(text) {
    const value = String(text || '');
    if (value.length < MIN_CHARS) {
      throw new CopyleaksTextTooShortError(`below Copyleaks' ${MIN_CHARS}-character API minimum (${value.length} chars)`);
    }
    const body = { text: value };
    if (this.sandbox) body.sandbox = true; // free simulated results for wiring checks
    const scanId = makeScanId(this.deps);
    const payload = await postCheckWithRetry(this.deps, scanId, body, this.email, this.apiKey);
    return extractScore(payload);
  }
}

/** Invalidate the cached login token (tests, manual refresh). */
function resetAuthCache() {
  auth = { token: null, expiresAtMs: 0 };
}

module.exports = {
  CopyleaksDetector,
  CopyleaksUnavailableError,
  CopyleaksTextTooShortError,
  CopyleaksResponseError,
  CopyleaksCreditsError,
  resolveCopyleaksConfig,
  extractScore,
  makeScanId,
  resetAuthCache,
  MIN_CHARS,
};
