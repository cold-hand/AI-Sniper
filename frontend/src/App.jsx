import { useState } from "react";
import TargetLogo from "./components/TargetLogo.jsx";
import ScoreGauge, { MeterBar } from "./components/ScoreGauge.jsx";
import { bandColor, bandFor, formatLayerValue, formatPercent, humanizeFeature, reviewFlag } from "./lib/verdicts.js";

const ENSEMBLE_URL = "/ensemble/inspect";

// Ceiling slightly above the vite proxyTimeout (90s) so a wedged request is
// failed by the proxy's own error first, not by a silent app-side abort.
// Held in a holder so tests can shrink and restore it without fake timers.
export const REQUEST_CONFIG = { timeoutMs: 100_000 };

function LayersPanel({ layerScores }) {
  const entries = Object.entries(layerScores ?? {});
  if (entries.length === 0) return null;
  return (
    <section className="layers-panel" aria-label="Layer scores">
      <h3 className="panel-title">Feature scores</h3>
      <div className="layers" data-testid="layer-rows">
        {entries.map(([name, value]) => (
          <div className="layer-row" key={name}>
            <span className="layer-name">{humanizeFeature(name)}</span>
            <span className="layer-value">{formatLayerValue(name, value)}</span>
          </div>
        ))}
      </div>
    </section>
  );
}

export default function App() {
  const [text, setText] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);

  async function run() {
    const trimmed = text.trim();
    if (!trimmed || loading) return;
    setLoading(true);
    setError(null);
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), REQUEST_CONFIG.timeoutMs);
    try {
      const res = await fetch(ENSEMBLE_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: trimmed }),
        signal: controller.signal,
      });
      if (!res.ok) {
        let detail = `Request failed (${res.status})`;
        try {
          const body = await res.json();
          if (body?.detail) detail = body.detail;
        } catch {
          // non-JSON error body - keep the status-line detail
        }
        throw new Error(detail);
      }
      setResult(await res.json());
    } catch (err) {
      setError(
        err.name === "AbortError"
          ? `Request timed out after ${REQUEST_CONFIG.timeoutMs / 1000}s - the scoring pipeline is unresponsive.`
          : err.message,
      );
      setResult(null);
    } finally {
      clearTimeout(timeoutId);
      setLoading(false);
    }
  }

  const band = result ? bandFor(result.ai_likelihood) : null;

  return (
    <div className="page">
      <header className="header">
        <TargetLogo />
        <div>
          <h1 className="wordmark">
            AI-<span className="word-accent">SNIPER</span>
          </h1>
          <p className="subtitle">AI text detection · binoculars + desklib ensemble</p>
        </div>
      </header>

      <main className="card">
        <textarea
          data-testid="text-input"
          aria-label="Text to analyze"
          placeholder="Paste text to analyze.."
          value={text}
          maxLength={20000}
          onChange={(e) => setText(e.target.value)}
        />
        <div className="toolbar">
          <span className="count" data-testid="char-count">
            {text.length} chars
          </span>
          <button className="run" onClick={run} disabled={text.trim().length === 0 || loading} data-testid="run-button">
            {loading ? "Scoring..." : "Run detection"}
          </button>
        </div>
      </main>

      <section className="results">
        {loading && (
          <p className="loading" data-testid="loading">
            SCORING TEXT ...
          </p>
        )}
        {error && (
          <div className="error-panel" role="alert" data-testid="error-panel">
            {error}
          </div>
        )}
        {result && !loading && (
          <>
            <ScoreGauge likelihood={result.ai_likelihood} band={band} />
            {result.estimated_ai_share !== null && result.estimated_ai_share !== undefined && (
              <div className="gauge-panel">
                <div className="gauge-head" style={{ marginBottom: 12 }}>
                  <span className="layer-name">Estimated AI share</span>
                  <span className="layer-value" data-testid="ai-share-value" style={{ color: bandColor(band) }}>
                    {formatPercent(result.estimated_ai_share)}
                  </span>
                </div>
                <MeterBar value={result.estimated_ai_share} band={band} testId="ai-share-meter" />
              </div>
            )}
            <LayersPanel layerScores={result.layer_scores} />
            {reviewFlag(result.review_policy) &&
              <div className="review-flag" role="status" data-testid="review-flag">
                Review: {reviewFlag(result.review_policy)}
              </div>
            }
          </>
        )}
      </section>
    </div>
  );
}
