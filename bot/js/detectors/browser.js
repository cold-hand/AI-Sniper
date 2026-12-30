'use strict';

/** Shared headless browser, launched lazily and reused across detections. */
const puppeteer = require('puppeteer');

let browserPromise = null;

async function getBrowser() {
  if (browserPromise) return browserPromise;
  browserPromise = puppeteer
    .launch({ headless: true, args: ['--no-sandbox'] })
    .catch((err) => { browserPromise = null; throw err; });
  const browser = await browserPromise;
  browser.on('disconnected', () => { browserPromise = null; });
  return browser;
}

async function closeBrowser() {
  const p = browserPromise;
  browserPromise = null;
  if (p) {
    try { const b = await p; await b.close(); } catch {}
  }
}

module.exports = { getBrowser, closeBrowser };
