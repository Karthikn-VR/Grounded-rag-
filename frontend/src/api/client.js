import axios from "axios";

// The backend exposes everything under /api/v1. Default to a relative base so
// the Vite dev proxy or the nginx container can forward it; override with
// VITE_API_BASE_URL for a fully absolute endpoint.
const baseURL = import.meta.env.VITE_API_BASE_URL || "/api/v1";

const client = axios.create({ baseURL });

// Attach the bearer token to every request when one is present.
client.interceptors.request.use((config) => {
  const token = localStorage.getItem("token");
  if (token) {
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

// Normalize backend error envelopes: {error: {code, detail}}. A 401 means the
// token is missing or expired — drop it and bounce to the login screen.
client.interceptors.response.use(
  (response) => response,
  (error) => {
    if (error.response?.status === 401) {
      localStorage.removeItem("token");
      localStorage.removeItem("username");
      if (window.location.pathname !== "/login") {
        window.location.assign("/login");
      }
    }
    const payload = error.response?.data;
    const detail =
      payload?.error?.detail || error.message || "An unexpected error occurred.";
    const code = payload?.error?.code || error.response?.status || "network";
    error.message = detail;
    error.code = code;
    return Promise.reject(error);
  }
);

export default client;
