import client from "./client";
import { streamSse } from "./sse";

/**
 * One-shot chat turn.
 * @returns {Promise<{session_id: string, response: object}>}
 */
export async function chat(query, { session_id, top_k, model } = {}) {
  const { data } = await client.post("/chat", { query, session_id, top_k, model });
  return data;
}

/**
 * Stream a chat turn over Server-Sent Events.
 * Yields {type: "session"|"delta"|"done", ...} events as they arrive.
 */
export async function* chatStream(query, { session_id, top_k, model } = {}) {
  const token = localStorage.getItem("token") || "";
  const url = new URL(
    client.defaults.baseURL + "/chat/stream",
    window.location.origin
  );
  const response = await fetch(url, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${token}`,
    },
    body: JSON.stringify({ query, session_id, top_k, model }),
  });
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const body = await response.json();
      detail = body?.error?.detail || detail;
    } catch {
      /* non-JSON error body — keep the status-based message */
    }
    throw new Error(detail);
  }
  yield* streamSse(response);
}
