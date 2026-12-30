'use strict';
const test = require('node:test');
const assert = require('node:assert');
const {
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
} = require('./copyleaks');

/** Build a canned-fetch CopyleaksDetector; returns {detector, calls} where
 * calls holds every fetch invocation for assertions. */
function makeDetector(handler) {
  const calls = [];
  const fetchImpl = async (url, init = {}) => {
    calls.push({ url: String(url), method: init.method || 'GET', body: init.body ? JSON.parse(init.body) : null, headers: init.headers || {} });
    return handler(calls.length, url, init, calls);
  };
  const detector = new CopyleaksDetector({
    email: 'erica@ai-sniper.local',
    apiKey: '00000000-0000-0000-0000-000000000000',
    fetchImpl,
    nowImpl: () => 1000,
  });
  return { detector, calls };
}

function jsonResponse(status, body) {
  return { status, json: async () => body, text: async () => JSON.stringify(body) };
}

const LOGIN_OK = () => jsonResponse(200, { access_token: 'tok-1', '.expires': new Date(1e13).toISOString() });
const SCAN_OK = (ai) => jsonResponse(200, {
  modelVersion: 'v11.0',
  results: [{ classification: ai > 0.5 ? 2 : 1, probability: 0.8 }],
  summary: { human: 1 - ai, ai },
  scannedDocument: { totalWords: 250, actualCredits: 1 },
});

test('resolves a score: login then synchronous check, summary.ai scaled to 0-100', async () => {
  resetAuthCache();
  const { detector, calls } = makeDetector((n, url) => {
    if (url.includes('/account/login/api')) return LOGIN_OK();
    return SCAN_OK(0.372);
  });
  const text = 'x'.repeat(300);
  const score = await detector.detect(text);
  assert.strictEqual(score, 37.2);
  assert.strictEqual(calls.length, 2);
  assert.ok(calls[0].url.includes('id.copyleaks.com/v3/account/login/api'));
  assert.strictEqual(calls[0].body.key, '00000000-0000-0000-0000-000000000000');
  assert.ok(calls[1].url.includes('/v2/writer-detector/cl-') && calls[1].url.endsWith('/check'));
  assert.strictEqual(calls[1].headers.Authorization, 'Bearer tok-1');
  assert.strictEqual(calls[1].body.text, text);
  assert.ok(!('sandbox' in calls[1].body), 'sandbox not sent unless configured');
});

test('length gate fires before any network call', async () => {
  const { detector, calls } = makeDetector(() => jsonResponse(500, {}));
  await assert.rejects(() => detector.detect('too short'), CopyleaksTextTooShortError);
  assert.strictEqual(calls.length, 0);
  assert.strictEqual(MIN_CHARS, 255);
});

test('auth token is cached across detections (one login for N scans)', async () => {
  resetAuthCache();
  const { detector, calls } = makeDetector((n, url) => (url.includes('/login') ? LOGIN_OK() : SCAN_OK(0.1)));
  await detector.detect('a'.repeat(300));
  await detector.detect('b'.repeat(300));
  assert.strictEqual(calls.filter((c) => c.url.includes('/login')).length, 1);
  assert.strictEqual(calls.filter((c) => c.url.includes('/check')).length, 2);
});

test('401 refreshes the expired token once without burning a retry', async () => {
  resetAuthCache();
  let logins = 0;
  const { detector } = makeDetector((n, url) => {
    if (url.includes('/login')) { logins += 1; return jsonResponse(200, { access_token: `tok-${logins}`, '.expires': new Date(1e13).toISOString() }); }
    // first check: the stale tok-1 -> 401; afterwards accept
    return n === 2 ? jsonResponse(401, {}) : SCAN_OK(0.5);
  });
  const score = await detector.detect('c'.repeat(300));
  assert.strictEqual(score, 50);
  assert.strictEqual(logins, 2, 'one re-login after the 401');
});

test('5xx retries once and succeeds', async () => {
  resetAuthCache();
  let checks = 0;
  const { detector, calls } = makeDetector((n, url) => {
    if (url.includes('/login')) return LOGIN_OK();
    checks += 1;
    return checks === 1 ? jsonResponse(503, {}) : SCAN_OK(0.9);
  });
  const score = await detector.detect('d'.repeat(300));
  assert.strictEqual(score, 90);
  assert.strictEqual(checks, 2);
  void calls;
});

test('4xx fails immediately without retry', async () => {
  resetAuthCache();
  let checks = 0;
  const { detector } = makeDetector((n, url) => {
    if (url.includes('/login')) return LOGIN_OK();
    checks += 1;
    return jsonResponse(400, { message: 'bad request' });
  });
  await assert.rejects(() => detector.detect('e'.repeat(300)), (err) => {
    assert.ok(err instanceof CopyleaksUnavailableError);
    assert.match(err.message, /HTTP 400/);
    return true;
  });
  assert.strictEqual(checks, 1);
});

test('402 credits exhausts map to the typed credits error', async () => {
  resetAuthCache();
  const { detector, calls } = makeDetector((n, url) => (url.includes('/login') ? LOGIN_OK() : jsonResponse(402, { message: 'Not enough credits' })));
  await assert.rejects(() => detector.detect('f'.repeat(300)), (err) => {
    assert.ok(err instanceof CopyleaksCreditsError);
    assert.match(err.message, /credits/i);
    return true;
  });
  assert.strictEqual(calls.length, 2);
});

test('malformed payload (no summary.ai) is a typed response error', async () => {
  resetAuthCache();
  const { detector } = makeDetector((n, url) => (url.includes('/login') ? LOGIN_OK() : jsonResponse(200, { ok: true })));
  await assert.rejects(() => detector.detect('g'.repeat(300)), CopyleaksResponseError);
});

test('extractScore maps edge values and rejects junk', () => {
  assert.strictEqual(extractScore({ summary: { ai: 0 } }), 0);
  assert.strictEqual(extractScore({ summary: { ai: 1 } }), 100);
  assert.strictEqual(extractScore({ summary: { ai: 0.995 } }), 99.5);
  assert.throws(() => extractScore({ summary: { ai: 1.2 } }));
  assert.throws(() => extractScore({}));
  assert.throws(() => extractScore(null));
});

test('makeScanId honors the 3-36 char unique-id contract', () => {
  for (let i = 0; i < 20; i++) {
    const id = makeScanId({ now: () => Date.now() });
    assert.ok(id.length >= 3 && id.length <= 36, id);
    assert.match(id, /^cl-/);
  }
  const id = makeScanId({ now: () => Date.now() });
  assert.notStrictEqual(makeScanId({ now: () => Date.now() }), id || null);
});

test('resolveCopyleaksConfig: off -> null; enabled keyless -> loud error; complete -> config', () => {
  assert.strictEqual(resolveCopyleaksConfig({}), null);
  assert.strictEqual(resolveCopyleaksConfig({ COPILEAKS_ENABLED: 'false' }), null);
  assert.throws(
    () => resolveCopyleaksConfig({ COPILEAKS_ENABLED: 'true' }),
    /requires COPILEAKS_EMAIL and COPILEAKS_API_KEY/
  );
  assert.throws(
    () => resolveCopyleaksConfig({ COPILEAKS_ENABLED: 'true', COPILEAKS_EMAIL: 'e@x.dev' }),
    /requires COPILEAKS_EMAIL and COPILEAKS_API_KEY/
  );
  const cfg = resolveCopyleaksConfig({ COPILEAKS_ENABLED: 'true', COPILEAKS_EMAIL: 'e@x.dev', COPILEAKS_API_KEY: 'abc' });
  assert.deepStrictEqual(cfg, { email: 'e@x.dev', apiKey: 'abc', sandbox: false });
  assert.deepStrictEqual(
    resolveCopyleaksConfig({ COPILEAKS_ENABLED: 'true', COPILEAKS_EMAIL: 'e@x.dev', COPILEAKS_API_KEY: 'abc', COPILEAKS_SANDBOX: 'true' }),
    { email: 'e@x.dev', apiKey: 'abc', sandbox: true }
  );
});

test('sandbox mode passes body.sandbox=true', async () => {
  resetAuthCache();
  const calls = [];
  const fetchImpl = async (url, init = {}) => {
    calls.push({ url: String(url), body: init.body ? JSON.parse(init.body) : null });
    if (url.includes('/login')) return jsonResponse(200, { access_token: 't', '.expires': new Date(1e13).toISOString() });
    return SCAN_OK(0.2);
  };
  const detector = new CopyleaksDetector({ email: 'e', apiKey: 'k', sandbox: true, fetchImpl, nowImpl: () => 1000 });
  const score = await detector.detect('h'.repeat(300));
  assert.strictEqual(score, 20);
  assert.strictEqual(calls[1].body.sandbox, true);
});

test('transport failure retries once then degrades to a typed unavailable error', async () => {
  resetAuthCache();
  let n = 0;
  const fetchImpl = async (url) => {
    if (url.includes('/login')) return jsonResponse(200, { access_token: 't', '.expires': new Date(1e13).toISOString() });
    n += 1;
    throw new Error('ECONNRESET');
  };
  const detector = new CopyleaksDetector({ email: 'e', apiKey: 'k', fetchImpl, nowImpl: () => 1000 });
  await assert.rejects(() => detector.detect('i'.repeat(300)), (err) => {
    assert.ok(err instanceof CopyleaksUnavailableError);
    assert.match(err.message, /ECONNRESET/);
    return true;
  });
  assert.strictEqual(n, 2, 'exactly two attempts');
});
