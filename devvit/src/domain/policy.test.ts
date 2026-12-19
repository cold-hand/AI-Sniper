import { describe, expect, it } from "vitest";
import {
  DEFAULT_ALERT_THRESHOLD,
  evaluateScore,
  extractScannableText,
  MAX_ALERT_THRESHOLD,
  MAX_TEXT_LENGTH,
  MIN_ALERT_THRESHOLD,
  resolveAlertThreshold,
  validateAlertThreshold,
} from "./policy.js";

describe("extractScannableText", () => {
  it("returns null for empty, null, undefined, or whitespace-only bodies", () => {
    expect(extractScannableText(null)).toBeNull();
    expect(extractScannableText(undefined)).toBeNull();
    expect(extractScannableText("")).toBeNull();
    expect(extractScannableText("   \n\t  ")).toBeNull();
  });

  it("trims surrounding whitespace from non-empty text", () => {
    expect(extractScannableText("  Hello world! \n")).toBe("Hello world!");
  });

  it("truncates text longer than MAX_TEXT_LENGTH", () => {
    const oversized = "a".repeat(MAX_TEXT_LENGTH + 500);
    const result = extractScannableText(oversized);
    expect(result).toHaveLength(MAX_TEXT_LENGTH);
  });
});

describe("evaluateScore", () => {
  it("uses 50% as the default threshold", () => {
    expect(DEFAULT_ALERT_THRESHOLD).toBe(50);
  });

  it("alerts when overall aiLikelihood is exactly 50%", () => {
    const decision = evaluateScore({
      aiLikelihood: 50,
      estimatedAiShare: 10,
      verdict: "uncertain",
    });
    expect(decision.shouldAlert).toBe(true);
    expect(decision.reasons).toEqual(["overall_likelihood"]);
  });

  it("alerts when estimatedAiShare is >= 50% even if overall aiLikelihood is below 50%", () => {
    const decision = evaluateScore({
      aiLikelihood: 42.3,
      estimatedAiShare: 50.0,
      verdict: "uncertain",
    });
    expect(decision.shouldAlert).toBe(true);
    expect(decision.reasons).toEqual(["estimated_ai_share"]);
  });

  it("records both reasons when both overall and estimatedAiShare are >= 50%", () => {
    const decision = evaluateScore({
      aiLikelihood: 88.4,
      estimatedAiShare: 76.2,
      verdict: "likely",
    });
    expect(decision.shouldAlert).toBe(true);
    expect(decision.reasons).toEqual(["overall_likelihood", "estimated_ai_share"]);
  });

  it("does not alert when both scores are strictly below 50%", () => {
    const decision = evaluateScore({
      aiLikelihood: 49.9,
      estimatedAiShare: 49.99,
      verdict: "unlikely",
    });
    expect(decision.shouldAlert).toBe(false);
    expect(decision.reasons).toEqual([]);
  });

  it("handles null estimatedAiShare cleanly", () => {
    const below = evaluateScore({ aiLikelihood: 30, estimatedAiShare: null, verdict: "unlikely" });
    expect(below.shouldAlert).toBe(false);

    const above = evaluateScore({ aiLikelihood: 65, estimatedAiShare: null, verdict: "likely" });
    expect(above.shouldAlert).toBe(true);
    expect(above.reasons).toEqual(["overall_likelihood"]);
  });

  it("respects custom threshold overrides", () => {
    const decision = evaluateScore(
      { aiLikelihood: 60, estimatedAiShare: 55, verdict: "uncertain" },
      70,
    );
    expect(decision.shouldAlert).toBe(false);
    expect(decision.threshold).toBe(70);
  });
});

describe("validateAlertThreshold & resolveAlertThreshold", () => {
  it("accepts values within 1-100 inclusive", () => {
    expect(validateAlertThreshold(MIN_ALERT_THRESHOLD)).toBeUndefined();
    expect(validateAlertThreshold(50)).toBeUndefined();
    expect(validateAlertThreshold(MAX_ALERT_THRESHOLD)).toBeUndefined();
  });

  it("rejects out-of-range or non-numeric values", () => {
    expect(validateAlertThreshold(0)).toBeTypeOf("string");
    expect(validateAlertThreshold(-10)).toBeTypeOf("string");
    expect(validateAlertThreshold(101)).toBeTypeOf("string");
    expect(validateAlertThreshold(Number.NaN)).toBeTypeOf("string");
    expect(validateAlertThreshold(undefined)).toBeTypeOf("string");
  });

  it("resolves valid values as-is and falls back to 50% for invalid values", () => {
    expect(resolveAlertThreshold(75)).toBe(75);
    expect(resolveAlertThreshold(undefined)).toBe(50);
    expect(resolveAlertThreshold(0)).toBe(50);
    expect(resolveAlertThreshold(150)).toBe(50);
  });
});
