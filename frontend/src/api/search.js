import client from "./client";

/**
 * Retrieve chunks for a query through the configured pipeline.
 * @returns {Promise<{query: string, results: Array<{id, score, text, metadata}>}>}
 */
export async function search(query, { top_k, where } = {}) {
  const { data } = await client.post("/search", {
    query,
    top_k,
    where,
  });
  return data;
}
