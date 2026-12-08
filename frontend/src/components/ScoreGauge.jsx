import { bandColor, formatPercent } from "../lib/verdicts.js";

// Horizontal 0-100 meter whose fill is tinted by the verdict band.
export function MeterBar({ value, band, testId, labelLeft, labelRight }) {
  const width = Math.max(0, Math.min(100, value ?? 0));
  return (
    <div>
      <div className="meter" role="meter" aria-valuemin={0} aria-valuemax={100} aria-valuenow={width}>
        <div
          className="meter-fill"
          style={{ width: `${width}%`, background: bandColor(band) }}
          data-testid={testId}
        />
      </div>
      {(labelLeft || labelRight) && (
        <div className="meter-label-row">
          <span>{labelLeft}</span>
          <span>{labelRight}</span>
        </div>
      )}
    </div>
  );
}

// Big headline meter for ai_likelihood, including its formatted readout.
export default function ScoreGauge({ likelihood, band }) {
  return (
    <section className="gauge-panel" aria-label="Detection result">
      <div className="gauge-head">
        <span className="gauge-value" data-testid="likelihood-value">
          {formatPercent(likelihood)}
        </span>
        <span
          className="verdict-chip"
          data-testid="verdict-chip"
          style={{ color: bandColor(band), background: "rgba(148, 163, 184, 0.08)", border: `1px solid ${bandColor(band)}` }}
        >
          {band}
        </span>
      </div>
      <MeterBar value={likelihood} band={band} testId="likelihood-meter" labelLeft="human" labelRight="AI" />
    </section>
  );
}
