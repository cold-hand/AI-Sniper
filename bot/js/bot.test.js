const test = require('node:test');
const assert = require('node:assert');
const {
  shouldFlag,
  formatExternalResults,
  buildDiscordPayload,
  extractFirstPostHref,
  extractPostText,
  absolutize,
  loadLastPost,
  saveLastPost,
} = require('./bot');

const fs = require('fs');
const os = require('os');
const path = require('path');

test('shouldFlag flags at and above threshold', () => {
  assert.strictEqual(shouldFlag({ ai_likelihood: 70 }, 70), true);
  assert.strictEqual(shouldFlag({ ai_likelihood: 71.7 }, 70), true);
  assert.strictEqual(shouldFlag({ ai_likelihood: 69.9 }, 70), false);
});

test('formatExternalResults renders both detectors, errors included', () => {
  assert.strictEqual(
    formatExternalResults(null),
    null
  );
  assert.strictEqual(
    formatExternalResults({ zerogpt: { score: 89.4 }, copyleaks: { score: 100 } }),
    'ZeroGPT: 89.4% AI\nCopyleaks: 100.0% AI'
  );
  const mixed = formatExternalResults({ zerogpt: { score: 12.3 }, copyleaks: { error: 'login wall' } });
  assert.match(mixed, /ZeroGPT: 12\.3% AI/);
  assert.match(mixed, /Copyleaks: N\/A/);
});

test('shouldFlag rejects missing/invalid scores', () => {
  assert.strictEqual(shouldFlag({}, 50), false);
  assert.strictEqual(shouldFlag({ ai_likelihood: 'nope' }, 50), false);
  assert.strictEqual(shouldFlag(null, 50), false);
});

test('buildDiscordPayload includes score, verdict, url and truncates long text', () => {
  const longText = 'x'.repeat(500);
  const payload = buildDiscordPayload({
    postUrl: 'https://www.reddit.com/r/test/comments/abc/t/',
    postTitle: 'Hello',
    text: longText,
    result: {
      ai_likelihood: 73.25,
      verdict: 'likely',
      layer_scores: { llm_judge: 4.2, llm_judge_secondary: 3.9 },
      judge_reasoning: 'llm_judge: florid prose | llm_judge_secondary: uniform sentence lengths',
    },
  });
  const embed = payload.embeds[0];
  const byName = Object.fromEntries(embed.fields.map((f) => [f.name, f.value]));
  assert.match(embed.title, /73\.3% AI/);
  assert.strictEqual(embed.url, 'https://www.reddit.com/r/test/comments/abc/t/');
  assert.strictEqual(byName['Post'], 'Hello');
  assert.strictEqual(byName['Verdict'], 'likely');
  assert.match(byName['Judge scores'], /llm_judge: 4\.20/);
  assert.match(byName['Judge reasoning'], /uniform sentence lengths/);
  assert.strictEqual(byName['Excerpt'].length, 301); // 300 chars + ellipsis
});

test('buildDiscordPayload includes Other AI results field when external data provided', () => {
  const payload = buildDiscordPayload({
    postUrl: 'https://example.com/p',
    postTitle: 'T',
    text: 'body',
    result: { ai_likelihood: 88, verdict: 'likely' },
    external: { zerogpt: { score: 89.4 }, copyleaks: { error: 'login wall' } },
  });
  const byName = Object.fromEntries(payload.embeds[0].fields.map((f) => [f.name, f.value]));
  assert.match(byName['Other AI results'], /ZeroGPT: 89\.4% AI/);
  assert.match(byName['Other AI results'], /Copyleaks: N\/A/);
});

test('buildDiscordPayload omits Other AI results field without external data', () => {
  const payload = buildDiscordPayload({
    postUrl: 'https://example.com/p',
    postTitle: 'T',
    text: 'body',
    result: { ai_likelihood: 88, verdict: 'likely' },
  });
  const names = payload.embeds[0].fields.map((f) => f.name);
  assert.ok(!names.includes('Other AI results'));
});

test('buildDiscordPayload omits reasoning field when absent and shows n/a scores', () => {
  const payload = buildDiscordPayload({
    postUrl: 'https://example.com',
    postTitle: '',
    text: 'short',
    result: { ai_likelihood: 90, verdict: 'likely' },
  });
  const names = payload.embeds[0].fields.map((f) => f.name);
  assert.ok(!names.includes('Judge reasoning'));
  const byName = Object.fromEntries(payload.embeds[0].fields.map((f) => [f.name, f.value]));
  assert.strictEqual(byName['Judge scores'], 'n/a');
  assert.strictEqual(byName['Post'], 'https://example.com'); // falls back to url
  assert.strictEqual(byName['Excerpt'], 'short');
});

test('extractFirstPostHref reads first article link inside shreddit-feed', () => {
  const html = `<shreddit-feed>
    <article><a slot="full-post-link" href="/r/x/comments/1/a/"></a></article>
    <article><a slot="full-post-link" href="/r/x/comments/2/b/"></a></article>
  </shreddit-feed>`;
  assert.strictEqual(extractFirstPostHref(html), '/r/x/comments/1/a/');
  assert.strictEqual(extractFirstPostHref('<div>nothing</div>'), null);
});

test('extractPostText joins paragraphs from shreddit-post-text-body', () => {
  const html = `<shreddit-post-text-body><div><p> First. </p><p>Second.</p><p>  </p></div></shreddit-post-text-body>`;
  assert.strictEqual(extractPostText(html), 'First.\n\nSecond.');
  assert.strictEqual(extractPostText('<p>outside</p>'), '');
});

test('absolutize resolves relative hrefs', () => {
  assert.strictEqual(absolutize('/r/x/comments/1/a/'), 'https://www.reddit.com/r/x/comments/1/a/');
  assert.strictEqual(absolutize('https://reddit.com/abc'), 'https://reddit.com/abc');
  assert.strictEqual(absolutize(null), null);
});

test('saveLastPost/loadLastPost roundtrip', () => {
  const file = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'ais-')), '.last-post');
  assert.strictEqual(loadLastPost(file), null); // missing file -> null
  saveLastPost('https://www.reddit.com/r/test/comments/abc/x/', file);
  assert.strictEqual(loadLastPost(file), 'https://www.reddit.com/r/test/comments/abc/x/');
});

test('countWords counts whitespace-separated words', () => {
  const { countWords } = require('./bot');
  assert.strictEqual(countWords(''), 0);
  assert.strictEqual(countWords('   '), 0);
  assert.strictEqual(countWords('one two  three\nfour'), 4);
  assert.strictEqual(countWords('a '.repeat(99)), 99);
  assert.strictEqual(countWords('a '.repeat(100)), 100);
});

test('formatResultSummary keeps ai_likelihood, verdict, layer scores and reasoning', () => {
  const { formatResultSummary } = require('./bot');
  const full = {
    ai_likelihood: 71.7,
    verdict: 'likely',
    judge_reasoning: 'llm_judge: florid',
    layer_scores: { llm_judge: 0.985, llm_judge_specificity: 2.0 },
    sentence_scores: [{ text: 'long', score: 0.5 }],
    review_policy: { flag_for_review: false },
  };
  assert.deepStrictEqual(formatResultSummary(full), {
    ai_likelihood: 71.7,
    verdict: 'likely',
    layer_scores: { llm_judge: 0.985, llm_judge_specificity: 2 },
    judge_reasoning: 'llm_judge: florid',
  });
  assert.deepStrictEqual(formatResultSummary({ ai_likelihood: 20, verdict: 'unlikely' }), {
    ai_likelihood: 20,
    verdict: 'unlikely',
  });
});

test('extractPostInfo returns href and postType', () => {
  const html = `<shreddit-feed>
    <article><shreddit-post post-type="image" permalink="/r/x/comments/1/a/"></shreddit-post>
      <a slot="full-post-link" href="/r/x/comments/1/a/"></a></article>
  </shreddit-feed>`;
  const { extractPostInfo } = require('./bot');
  const info = extractPostInfo(html);
  assert.strictEqual(info.href, '/r/x/comments/1/a/');
  assert.strictEqual(info.postType, 'image');
  const noType = extractPostInfo('<shreddit-feed><article><a href="/r/x/2"></a></article></shreddit-feed>');
  assert.strictEqual(noType.postType, null);
});

test('buildEmptyPostPayload flags post for removal without AI scores', () => {
  const { buildEmptyPostPayload } = require('./bot');
  const p = buildEmptyPostPayload({ postUrl: 'https://www.reddit.com/r/x/1', postTitle: 'My title', detail: 'Post type "image" — no selftext.' });
  assert.match(p.embeds[0].title, /Empty post/);
  assert.strictEqual(p.embeds[0].url, 'https://www.reddit.com/r/x/1');
  assert.match(p.embeds[0].fields[1].value, /image/);
  assert.strictEqual(p.embeds[0].fields[0].value, 'My title');
});

test('mergeSeen dedupes, appends, and caps', () => {
  const { mergeSeen } = require('./bot');
  const merged = mergeSeen(['a', 'b'], ['b', 'c', 'a', 'd']);
  assert.deepStrictEqual(merged, ['a', 'b', 'c', 'd']);
  const capped = mergeSeen(['1', '2', '3'], ['4', '5'], 3);
  assert.deepStrictEqual(capped, ['3', '4', '5']);
});

test('loadSeen returns [] for missing or corrupt files', () => {
  const { loadSeen } = require('./bot');
  const os = require('os');
  const tmp = require('path').join(os.tmpdir(), 'seen-test-' + Date.now() + '.json');
  assert.deepStrictEqual(loadSeen(tmp), []);
  fs.writeFileSync(tmp, 'not json');
  assert.deepStrictEqual(loadSeen(tmp), []);
  fs.writeFileSync(tmp, JSON.stringify(['u1', 'u2']));
  assert.deepStrictEqual(loadSeen(tmp), ['u1', 'u2']);
});

test('extractPostList returns up to N posts with urls, types and titles', () => {
  const { extractPostList } = require('./bot');
  const mk = (i) => `<article><shreddit-post post-type="image" post-title="t${i}"></shreddit-post><a slot="full-post-link" href="/r/x/comments/${i}/"></a></article>`;
  const html = `<shreddit-feed>${Array.from({ length: 12 }, (_, i) => mk(i)).join('')}</shreddit-feed>`;
  const list = extractPostList(html, 10);
  assert.strictEqual(list.length, 10);
  assert.strictEqual(list[0].url, 'https://www.reddit.com/r/x/comments/0/');
  assert.strictEqual(list[0].postType, 'image');
  assert.strictEqual(list[0].postTitle, 't0');
});
