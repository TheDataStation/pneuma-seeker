// src/lib/config.ts

// Mounts every backend route under /api, so the API never collides with page routes.
export const CONFIG = {
  BACKEND_BASE_URL: `${process.env.NEXT_PUBLIC_PNEUMA_API_BASE ?? "http://localhost:8770"}/api`,
  HISTORY_CACHE_LIMIT: parseInt(process.env.NEXT_PUBLIC_HISTORY_CACHE_LIMIT || '10', 10),
};
