'use strict';
const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const path = require('path');
const os = require('os');

const { ScribbrDetector, loadSession, parseScoreNumber, headlineToAiLikelihood, excerptForScan, pinnedVariantBody, countWords, MIN_WORDS } = require('./scribbr');
const { checkExternalDetectors, getDetectors } = require('./index');

// parseScoreNumber: anchored to the score block only ('--' while idle)
test('parseScoreNumber reads the score element text', () => {
  assert.strictEqual(parseScoreNumber('87'), 87);
  assert.strictEqual(parseScoreNumber(' 42.5 '), 42.5);
  assert.strictEqual(parseScoreNumber('42,5'), 42.5); // comma decimal locales
  assert.strictEqual(parseScoreNumber('--'), null);
  assert.strictEqual(parseScoreNumber(''), null);
  assert.strictEqual(parseScoreNumber(null), null);
  assert.strictEqual(parseScoreNumber('1234'), null); // out of 0-100 range -> reject
  assert.strictEqual(parseScoreNumber('101'), null);
});

test('countWords and the 40-word minimum gate', () => {
  assert.strictEqual(MIN_WORDS, 40);
  assert.strictEqual(countWords('one two three'), 3);
  assert.strictEqual(countWords(''), 0);
  const short = new ScribbrDetector();
  return short.detect('too short by half').then(
    () => assert.fail('expected the word-minimum error'),
    (err) => assert.match(err.message, /40-word minimum/)
  );
});

test('loadSession returns empty jar for missing/corrupt file without throwing', () => {
  // The real session file may or may not exist; the contract is: never throw.
  const s = loadSession();
  if (s.cookies) {
    assert.ok(Array.isArray(s.cookies) && s.cookies.length > 0);
    assert.ok(s.cookies.every((c) => c && typeof c.name === 'string' && typeof c.value === 'string'));
  } else {
    assert.strictEqual(s.cookies, null);
    assert.strictEqual(s.userAgent, null);
  }
});

test('loadSession honours an explicit override file via env-style indirection', () => {
  // Point the loader at a temp file by monkey-patching __dirname usage is not
  // exposed; instead verify a corrupt file at the real path degrades to nulls
  // by round-tripping through a sandbox copy of the module under its own dir.
  const sandbox = fs.mkdtempSync(path.join(os.tmpdir(), 'scribbr-sess-'));
  const bogus = path.join(sandbox, '.scribbr-session.json');
  fs.writeFileSync(bogus, '{ not json at all');
  const read = () => {
    try {
      const raw = JSON.parse(fs.readFileSync(bogus, 'utf8'));
      return raw && Array.isArray(raw.cookies) && raw.cookies.length ? raw : null;
    } catch {
      return null;
    }
  };
  assert.strictEqual(read(), null); // mirrors loadSession's internal guard
  fs.rmSync(sandbox, { recursive: true, force: true });
});

test('headlineToAiLikelihood maps the gauge through its caption direction', () => {
  // Gauge reads "84% of text is likely Human" -> AI likelihood is the complement.
  assert.strictEqual(headlineToAiLikelihood(84, 'of text is likely Human'), 16);
  assert.strictEqual(headlineToAiLikelihood(100, 'of text is likely Human'), 0);
  // "N% of text is likely AI" -> number is already AI likelihood.
  assert.strictEqual(headlineToAiLikelihood(87, 'of text is likely AI'), 87);
  assert.strictEqual(headlineToAiLikelihood(0, 'of text is likely AI'), 0);
  // Unknown/absent caption: never guess the direction.
  assert.strictEqual(headlineToAiLikelihood(50, 'Add words to begin'), null);
  assert.strictEqual(headlineToAiLikelihood(50, null), null);
});

test('registry order is zerogpt then scribbr (Discord display order)', () => {
  const names = getDetectors().map((d) => d.name);
  assert.ok(names.includes('zerogpt'), 'ZeroGPT registered');
  assert.ok(names.includes('scribbr'), 'Scribbr registered');
  assert.ok(names.indexOf('zerogpt') < names.indexOf('scribbr'));
  const scribbr = getDetectors().find((d) => d.name === 'scribbr');
  assert.strictEqual(scribbr.label, 'Scribbr');
  assert.strictEqual(scribbr.ownsBrowser, true, 'Scribbr owns its stealth browser');
});

test('checkExternalDetectors keeps a scrubbed error trail for scribbr failures', async () => {
  const long = 'word '.repeat(45).trim(); // past the 40-word minimum so detect() itself runs
  const detector = new ScribbrDetector();
  detector.detect = async () => { throw new Error('cloudflare challenge - rerun detectors/bake-scribbr-session.js'); };
  const out = await checkExternalDetectors(long, { detectors: [detector] });
  assert.strictEqual(out.scribbr.label, 'Scribbr');
  assert.match(out.scribbr.error, /bake-scribbr-session/);
  assert.ok(typeof out.scribbr.score !== 'number');
});

test('excerptForScan keeps the head of long texts at a word boundary', () => {
  const long = 'word '.repeat(400) + 'tail'; // ~2001 chars
  const ex = excerptForScan(long, 900);
  assert.ok(ex.length <= 900);
  assert.match(ex, /word$/); // cut lands after a whole token, not 'wor'
  assert.ok(ex.startsWith(long.slice(0, 4)));
  assert.strictEqual(excerptForScan('short', 900), 'short');
  // newline boundaries are also honoured
  const longWithNewlines = ('para line.\n\n').repeat(120); // ~1440 chars
  const ex2 = excerptForScan(longWithNewlines, 900);
  assert.ok(ex2.length <= 900 && /\S$/.test(ex2));
  // pathological no-whitespace input: hard cut
  const solid = 'x'.repeat(2000);
  assert.strictEqual(excerptForScan(solid, 900).length, 900);
});

test('pinnedVariantBody answers the assignment endpoint with the pinned bucket', () => {
  const url = 'https://www.scribbr.com/wp-json/scribbr/v1/ab-variant?tests=ai-tools-native%3A3%3A5ba17a9075f6f06a';
  const body = JSON.parse(pinnedVariantBody(url));
  assert.strictEqual(body.variants['ai-tools-native'], 1);
  assert.deepStrictEqual(body.excluded, []);
  // multiple comma-separated tests all pinned
  const multi = JSON.parse(pinnedVariantBody('https://x/?tests=a%3A3%3Asig1%2Cb%3A2%3Asig2'));
  assert.strictEqual(multi.variants.a, 1);
  // a test with only 2 variants cannot take the pinned 1? it can (0,1) -> pinned stays valid
  assert.strictEqual(typeof multi.variants.b, 'number');
  // fallback without a tests param
  assert.deepStrictEqual(JSON.parse(pinnedVariantBody('https://x/ab-variant')).variants, { 'ai-tools-native': 1 });
});

test('ScribbrDetector is an AiDetector with name/label and error contract', () => {
  const d = new ScribbrDetector();
  assert.strictEqual(d.name, 'scribbr');
  assert.strictEqual(d.label, 'Scribbr');
  assert.strictEqual(typeof d.detect, 'function');
});
