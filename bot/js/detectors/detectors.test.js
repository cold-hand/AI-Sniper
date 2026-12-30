'use strict';
const test = require('node:test');
const assert = require('node:assert');
const { AiDetector } = require('./contract');
const { checkExternalDetectors, registerDetector, getDetectors } = require('./index');

class FakeDetector extends AiDetector {
  constructor(name, fn) {
    super(name, name.toUpperCase());
    this.fn = fn;
  }
  detect(text) { return this.fn(text); }
}

test('AiDetector is abstract and requires name/label', () => {
  assert.throws(() => new AiDetector('x', 'X'), /abstract/);
  assert.throws(() => new FakeDetector('', () => 1));
});

test('checkExternalDetectors runs injected detectors and captures scores', async () => {
  const ok = new FakeDetector('fakegood', async () => 92.5);
  const bad = new FakeDetector('fakebad', async () => { throw new Error('boom'); });
  const out = await checkExternalDetectors('hello world', { detectors: [ok, bad] });
  assert.strictEqual(out.fakegood.score, 92.5);
  assert.strictEqual(out.fakegood.label, 'FAKEGOOD');
  assert.strictEqual(out.fakebad.error, 'boom');
});

test('checkExternalDetectors isolates detector failures (one bad detector does not sink others)', async () => {
  const bad = new FakeDetector('badone', async () => { throw new Error('nope'); });
  const out = await checkExternalDetectors('hello', { detectors: [bad] });
  assert.strictEqual(out.badone.label, 'BADONE');
  assert.match(out.badone.error, /nope/);
});

test('registerDetector validates type and returns unregister', () => {
  assert.throws(() => registerDetector({}), /AiDetector/);
  const fake = new FakeDetector('tempcheck', async () => 1);
  const before = getDetectors().length;
  const unregister = registerDetector(fake);
  assert.strictEqual(getDetectors().length, before + 1);
  unregister();
  assert.strictEqual(getDetectors().length, before);
});
