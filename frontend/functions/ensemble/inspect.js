export const DEFAULT_API_TARGET = "https://ai-sniper.mus.black";

function jsonError(status, detail) {
  return new Response(JSON.stringify({ detail }), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

/**
 * Core handler for POST /ensemble/inspect (Cloudflare Pages Function).
 * Proxies the JSON body to the AI-Sniper GCP API Gateway while keeping
 * API_KEY server-side as an encrypted Cloudflare Pages secret.
 */
export async function handleInspectPost(context, fetchFn = fetch) {
  const env = context.env ?? {};
  const apiKey = typeof env.API_KEY === "string" ? env.API_KEY.trim() : "";

  const rawTarget =
    typeof env.API_TARGET === "string" && env.API_TARGET.trim()
      ? env.API_TARGET.trim()
      : DEFAULT_API_TARGET;
  const upstreamUrl = `${rawTarget.replace(/\/+$/, "")}/ensemble/inspect`;

  let bodyText;
  try {
    bodyText = await context.request.text();
  } catch {
    return jsonError(400, "Failed to read request body.");
  }

  const headers = { "Content-Type": "application/json" };
  if (apiKey) {
    headers["x-api-key"] = apiKey;
  }

  let upstream;
  try {
    upstream = await fetchFn(upstreamUrl, {
      method: "POST",
      headers,
      body: bodyText,
    });
  } catch (err) {
    const message = err instanceof Error ? err.message : "Upstream request failed";
    return jsonError(502, `Scoring backend unreachable: ${message}`);
  }

  const responseText = await upstream.text();
  const contentType = upstream.headers?.get("content-type") || "application/json";

  return new Response(responseText, {
    status: upstream.status,
    headers: { "Content-Type": contentType },
  });
}

export async function onRequestPost(context) {
  return handleInspectPost(context);
}
