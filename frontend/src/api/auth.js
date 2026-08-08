import client from "./client";

/**
 * Exchange credentials for a bearer token.
 * @returns {Promise<{access_token: string, token_type: string, expires_in: number, username: string}>}
 */
export async function login(username, password) {
  const { data } = await client.post("/auth/token", { username, password });
  return data;
}
