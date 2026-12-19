import type { ScoringClientPort } from "../application/ports.js";
import type { InspectionScore } from "../domain/types.js";

export type FetchLike = (
  input: string,
  init?: {
    method?: string;
    headers?: Record<string, string>;
    body?: string;
  },
) => Promise<{
  ok: boolean;
  status: number;
  json(): Promise<unknown>;
  text(): Promise<string>;
}>;

export interface HttpAiSniperClientOptions {
  readonly endpointUrl: string;
  readonly apiKey: string;
  readonly fetchFn?: FetchLike;
}

interface RawInspectResponse {
  ai_likelihood?: unknown;
  estimated_ai_share?: unknown;
  verdict?: unknown;
}

/**
 * Infrastructure adapter calling the AI-Sniper GCP API Gateway over HTTP.
 */
export class HttpAiSniperClient implements ScoringClientPort {
  private readonly endpointUrl: string;
  private readonly apiKey: string;
  private readonly fetchFn: FetchLike;

  constructor(options: HttpAiSniperClientOptions) {
    if (!options.endpointUrl.trim()) {
      throw new Error("HttpAiSniperClient requires a non-empty endpointUrl");
    }
    if (!options.apiKey.trim()) {
      throw new Error("HttpAiSniperClient requires a non-empty apiKey");
    }
    this.endpointUrl = options.endpointUrl.trim();
    this.apiKey = options.apiKey.trim();
    this.fetchFn = options.fetchFn ?? (globalThis.fetch as FetchLike);
  }

  async inspect(text: string): Promise<InspectionScore | null> {
    const response = await this.fetchFn(this.endpointUrl, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "x-api-key": this.apiKey,
      },
      body: JSON.stringify({ text }),
    });

    // 422 means the post text was too short for the detector to score.
    if (response.status === 422) {
      return null;
    }

    if (!response.ok) {
      let detail = "";
      try {
        detail = await response.text();
      } catch {
        // ignore body read errors
      }
      throw new Error(
        `AI-Sniper request failed with HTTP ${response.status}${detail ? `: ${detail.slice(0, 200)}` : ""}`,
      );
    }

    const payload = (await response.json()) as RawInspectResponse;
    if (typeof payload?.ai_likelihood !== "number" || !Number.isFinite(payload.ai_likelihood)) {
      throw new Error("AI-Sniper response missing numeric ai_likelihood");
    }

    const estimatedAiShare =
      typeof payload.estimated_ai_share === "number" && Number.isFinite(payload.estimated_ai_share)
        ? payload.estimated_ai_share
        : null;

    const verdict = typeof payload.verdict === "string" && payload.verdict.trim() ? payload.verdict : "unknown";

    return {
      aiLikelihood: payload.ai_likelihood,
      estimatedAiShare,
      verdict,
    };
  }
}
