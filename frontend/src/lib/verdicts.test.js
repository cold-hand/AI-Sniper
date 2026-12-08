import { describe, expect, it } from "vitest";
import { bandFor, bandColor, bandChipStyle, formatLayerValue, formatPercent, humanizeFeature, reviewFlag } from "./verdicts.js";

describe("bandFor", () => {
  // Server rule: unlikely <35, uncertain 35-65, likely >65
  it.each([
    [0, "unlikely"],
    [9.45, "unlikely"],
    [34.99, "unlikely"],
    [35, "uncertain"],
    [50, "uncertain"],
    [64.99, "uncertain"],
    [65, "likely"],
    [80, "likely"],
    [100, "likely"],
  ])("%.2f -> %s", (likelihood, expected) => {
    expect(bandFor(likelihood)).toBe(expected);
  });
});

describe("band colors", () => {
  it("each band has a color and chip style", () => {
    for (const band of ["unlikely", "uncertain", "likely"]) {
      expect(bandColor(band)).toMatch(/^var\(--/);
      expect(bandChipStyle(band)).toEqual(
        expect.objectContaining({ color: expect.any(String), background: expect.any(String) }),
      );
    }
  });

  it("bands disagree with each other", () => {
    expect(bandColor("unlikely")).not.toBe(bandColor("likely"));
  });
});

describe("formatPercent", () => {
  it.each([
    [9.449646170635818, "9.4%"],
    [100, "100.0%"],
    [0, "0.0%"],
    [0.000020796812240672977, "<0.1%"],
    [0.049999, "<0.1%"],
    [0.05, "0.1%"],
    [99.96637742173743, ">99.9%"],
    [null, "—"],
    [undefined, "—"],
    ["not-a-number", "—"],
  ])("%p -> %s", (value, expected) => {
    expect(formatPercent(value)).toBe(expected);
  });
});

describe("formatLayerValue", () => {
  it("renders share features as percentages", () => {
    expect(formatLayerValue("estimated_ai_share", 71.234)).toBe("71.2%");
  });

  it("renders other features raw at millisecond precision", () => {
    expect(formatLayerValue("binoculars", 0.8840907188418373)).toBe("0.884");
    expect(formatLayerValue("window_logit_std", 0.0)).toBe("0");
    expect(formatLayerValue("stylometry", 3.0)).toBe("3");
  });
});

describe("humanizeFeature", () => {
  it.each([
    ["llm_judge", "LLM Judge"],
    ["llm_judge_specificity", "LLM Judge Specificity"],
    ["window_logit_mean", "Window Logit Mean"],
    ["estimated_ai_share", "Estimated AI Share"],
    ["window_logit_p90", "Window Logit P90"],
    ["binoculars", "Binoculars"],
  ])("%s -> %s", (name, expected) => {
    expect(humanizeFeature(name)).toBe(expected);
  });
});

describe("reviewFlag", () => {
  it("returns null for absent policy or an unflagged document", () => {
    expect(reviewFlag(null)).toBeNull();
    expect(reviewFlag(undefined)).toBeNull();
    expect(reviewFlag({ flag_for_review: false })).toBeNull();
  });

  it("returns the policy rule when flagged", () => {
    expect(reviewFlag({ flag_for_review: true, rule: "flag when ai_likelihood > 65" })).toBe(
      "flag when ai_likelihood > 65",
    );
  });

  it("falls back to a default message when no rule text exists", () => {
    expect(reviewFlag({ flag_for_review: true })).toBe("Document flagged for review.");
  });
});
