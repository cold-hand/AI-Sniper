import "@testing-library/jest-dom/vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App, { REQUEST_CONFIG } from "./App.jsx";

// Fixture captured from the live POST /ensemble/inspect response on 2026-12-04
// (short committee-projection text) - real layer-4 shape, real review policy.
const LIVE_PAYLOAD = {
  ai_likelihood: 9.449646170635818,
  verdict: "unlikely",
  layer_scores: {
    window_logit_mean: 2.141671657562256,
    window_logit_p90: 2.141671657562256,
    window_logit_std: 0.0,
    estimated_ai_share: 100.0,
    binoculars: 0.8840907188418373,
    stylometry: 3.0,
    llm_judge: 1.0,
    llm_judge_specificity: 1.0,
  },
  estimated_ai_share: 100.0,
  sentence_scores: [{ text: "The committee reviewed the quarterly projections.", ai_probability: 0.757 }],
  window_config: { words: 180, stride: 90 },
  review_policy: {
    flag_for_review: false,
    rule: "flag when ai_likelihood > 65 and estimated_ai_share >= 70 (review, never auto-label)",
    share_review_threshold: 70.0,
    likelihood_review_threshold: 65.0,
  },
};

const FLAGGED_POLICY = {
  ...LIVE_PAYLOAD.review_policy,
  flag_for_review: true,
  rule: "flag when ai_likelihood > 65 and estimated_ai_share >= 70",
};

function stubFetch(payload, { ok = true, status = 200 } = {}) {
  const fetchMock = vi.fn(async () => ({
    ok,
    status,
    json: async () => payload,
  }));
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

beforeEach(() => {
  stubFetch(LIVE_PAYLOAD);
});

afterEach(() => {
  vi.unstubAllGlobals();
});

async function typeAndRun(text = "The committee reviewed the quarterly projections and approved the revised budget.") {
  render(<App />);
  const user = userEvent.setup();
  await user.type(screen.getByTestId("text-input"), text);
  await user.click(screen.getByTestId("run-button"));
}

describe("App shell", () => {
  it("renders the target logo and wordmark", () => {
    render(<App />);
    expect(screen.getByRole("img", { name: /target logo/i })).toBeVisible();
    expect(screen.getByText(/AI-/)).toContainHTML("SNIPER");
  });

  it("starts with the run button disabled and updates the char count while typing", async () => {
    const user = userEvent.setup();
    render(<App />);
    expect(screen.getByTestId("char-count")).toHaveTextContent("0 chars");
    expect(screen.getByTestId("run-button")).toBeDisabled();
    await user.type(screen.getByTestId("text-input"), "hello");
    expect(screen.getByTestId("char-count")).toHaveTextContent("5 chars");
    expect(screen.getByTestId("run-button")).toBeEnabled();
  });

  it("does not call the API while the button is disabled", async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByTestId("run-button"));
    expect(global.fetch).not.toHaveBeenCalled();
  });
});

describe("detection flow", () => {
  it("posts the text to the ensemble endpoint and renders the result", async () => {
    const fetchMock = stubFetch(LIVE_PAYLOAD);
    await typeAndRun();
    await waitFor(() => expect(screen.getByTestId("likelihood-value")).toHaveTextContent("9.4%"));
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, options] = fetchMock.mock.calls[0];
    expect(url).toBe("/ensemble/inspect");
    expect(options.method).toBe("POST");
    expect(JSON.parse(options.body).text).toContain("committee");
    expect(screen.getByTestId("verdict-chip")).toHaveTextContent("unlikely");
    expect(screen.getByTestId("ai-share-value")).toHaveTextContent("100.0%");
    expect(screen.getByTestId("layer-rows")).toHaveTextContent("LLM Judge");
    expect(screen.queryByTestId("review-flag")).not.toBeInTheDocument();
    expect(screen.queryByTestId("error-panel")).not.toBeInTheDocument();
  });
});

describe("results panels", () => {
  it("hides the loading state and shows the meter once scoring finishes", async () => {
    await typeAndRun();
    await waitFor(() => expect(screen.getByTestId("likelihood-meter")).toBeInTheDocument());
    expect(screen.queryByTestId("loading")).not.toBeInTheDocument();
  });

  it("renders no share panel on a classic (layer-4-less) payload", async () => {
    const { estimated_ai_share, sentence_scores, window_config, review_policy, ...classic } = LIVE_PAYLOAD;
    stubFetch(classic);
    await typeAndRun();
    await waitFor(() => expect(screen.getByTestId("likelihood-value")).toBeInTheDocument());
    expect(screen.queryByTestId("ai-share-value")).not.toBeInTheDocument();
    expect(screen.queryByTestId("review-flag")).not.toBeInTheDocument();
  });

  it("surfaces the review flag when the policy flags the document", async () => {
    stubFetch({ ...LIVE_PAYLOAD, review_policy: FLAGGED_POLICY });
    await typeAndRun();
    await waitFor(() => expect(screen.getByTestId("review-flag")).toHaveTextContent(FLAGGED_POLICY.rule));
  });
});

describe("error handling", () => {
  it("renders the API detail on a 422 rejection", async () => {
    stubFetch({ detail: "Text too short to inspect" }, { ok: false, status: 422 });
    await typeAndRun();
    await waitFor(() => expect(screen.getByTestId("error-panel")).toHaveTextContent("Text too short to inspect"));
    expect(screen.queryByTestId("likelihood-value")).not.toBeInTheDocument();
  });

  it("renders a generic message when the API dies without JSON", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => ({ ok: false, status: 502, json: async () => { throw new Error("no json"); } })),
    );
    await typeAndRun();
    await waitFor(() => expect(screen.getByTestId("error-panel")).toHaveTextContent("Request failed (502)"));
  });
});

describe("request timeout (AbortController)", () => {
  it("aborts a fetch that never resolves and shows a timeout error with loading cleared", async () => {
    REQUEST_CONFIG.timeoutMs = 20; // real timers: the abort fires while the stub fetch hangs on abort
    vi.stubGlobal(
      "fetch",
      vi.fn(
        (_url, options) =>
          new Promise((_, reject) => {
            options.signal.addEventListener("abort", () =>
              reject(new DOMException("The operation was aborted.", "AbortError")));
          }),
      ),
    );
    try {
      await typeAndRun();
      const error = await screen.findByTestId("error-panel");
      expect(error).toHaveTextContent(/timed out/i);
      expect(screen.queryByTestId("loading")).not.toBeInTheDocument();
    } finally {
      REQUEST_CONFIG.timeoutMs = 100_000;
      vi.unstubAllGlobals();
    }
  });

  it("passes an AbortController signal with every API call", async () => {
    const fetchMock = stubFetch(LIVE_PAYLOAD);
    await typeAndRun();
    await waitFor(() => expect(screen.getByTestId("likelihood-value")).toBeInTheDocument());
    const [, options] = fetchMock.mock.calls[0];
    expect(options.signal).toBeInstanceOf(AbortSignal);
  });
});
