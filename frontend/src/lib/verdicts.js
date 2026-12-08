// Pure presentation logic for the ensemble verdict. No React, no DOM - the
// unit tests exercise these functions directly.

const UNLIKELY_MAX = 35;
const UNCERTAIN_MAX = 65;

const BANDS = {
  unlikely: { color: "var(--good)", bg: "rgba(52, 211, 153, 0.12)" },
  uncertain: { color: "var(--warn)", bg: "rgba(251, 191, 36, 0.12)" },
  likely: { color: "var(--bad)", bg: "rgba(248, 113, 113, 0.12)" },
};

// The server sends ai_likelihood on a 0-100 scale with the same 35/65 cut.
export function bandFor(likelihood) {
  if (likelihood < UNLIKELY_MAX) return "unlikely";
  if (likelihood < UNCERTAIN_MAX) return "uncertain";
  return "likely";
}

export function bandColor(band) {
  return BANDS[band].color;
}

export function bandChipStyle(band) {
  const bandStyle = BANDS[band];
  return { color: bandStyle.color, background: bandStyle.bg };
}

// ai_likelihood / estimated_ai_share arrive as 0-100 floats; share may be
// absent on a classic (layer-4-less) build. The document fit is a near-razor
// (bias -14.18), so true likelihoods of 0.000001% and 0.04% both round to
// "0.0%" - which reads as a broken meter. Show an explicit bound instead.
export function formatPercent(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "—";
  }
  const numeric = Number(value);
  if (numeric > 0 && numeric < 0.05) return "<0.1%";
  if (numeric > 99.95 && numeric < 100) return ">99.9%";
  return `${numeric.toFixed(1)}%`;
}

// Layer-4 fields (estimated_ai_share) are 0-100 percentages; everything
// else (binoculars ~0.5-2, logits, stylometry 0-10, judge 1-5) stays raw.
export function formatLayerValue(name, value) {
  if (name.includes("share")) return formatPercent(value);
  return (Math.round(value * 1000) / 1000).toString();
}

export function humanizeFeature(name) {
  const ACRONYMS = ["llm", "ai"];
  return name
    .split("_")
    .map((part) => {
      if (!/^[a-z]+$/.test(part) || ACRONYMS.includes(part)) return part.toUpperCase();
      return part[0].toUpperCase() + part.slice(1);
    })
    .join(" ");
}

// review_policy: {flag_for_review, rule, share_review_threshold,
// likelihood_review_threshold} - the UI surfaces the flag verbatim.
export function reviewFlag(policy) {
  if (!policy || !policy.flag_for_review) return null;
  return policy.rule || "Document flagged for review.";
}
