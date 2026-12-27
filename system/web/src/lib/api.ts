/**
 * Tiny typed fetch layer for the Aabhas inference API.
 *
 * The browser never talks to :8000 directly — requests go to `/api`, which the
 * Vite dev server (or a production reverse proxy) forwards to FastAPI. That
 * keeps the API free of CORS configuration.
 */
import type { ReplayPayload } from "./replay";
import type {
  AlertsFeedPayload,
  ExplainPayload,
  Health,
  Horizon,
  ModelInfo,
  RawPrediction,
  RiskConfig,
} from "./types";

export const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? "/api";
export const STATIC_SNAPSHOT = import.meta.env.VITE_AABHAS_STATIC_SNAPSHOT === "true";
const SNAPSHOT_BASE = `${import.meta.env.BASE_URL}data/snapshot`;

export class ApiError extends Error {
  status?: number;
  constructor(message: string, status?: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

interface RequestOptions {
  timeoutMs?: number;
  signal?: AbortSignal;
}

async function getJson<T>(path: string, opts: RequestOptions = {}): Promise<T> {
  const { timeoutMs = 8000, signal } = opts;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  const onAbort = () => controller.abort();
  signal?.addEventListener("abort", onAbort, { once: true });

  try {
    const res = await fetch(`${API_BASE}${path}`, {
      headers: { Accept: "application/json" },
      signal: controller.signal,
    });
    if (!res.ok) {
      throw new ApiError(`API ${path} responded ${res.status}`, res.status);
    }
    return (await res.json()) as T;
  } catch (err) {
    if (err instanceof ApiError) throw err;
    const message = err instanceof Error ? err.message : String(err);
    throw new ApiError(message);
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", onAbort);
  }
}

async function postJson<T>(
  path: string,
  opts: RequestOptions & { headers?: Record<string, string>; body?: unknown } = {},
): Promise<T> {
  const { timeoutMs = 10000, signal, headers = {}, body } = opts;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  const onAbort = () => controller.abort();
  signal?.addEventListener("abort", onAbort, { once: true });

  try {
    const res = await fetch(`${API_BASE}${path}`, {
      method: "POST",
      headers: {
        Accept: "application/json",
        ...(body !== undefined ? { "Content-Type": "application/json" } : {}),
        ...headers,
      },
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal: controller.signal,
    });
    if (!res.ok) {
      let detail = `API ${path} responded ${res.status}`;
      try {
        const errPayload = (await res.json()) as { detail?: string };
        if (errPayload?.detail) detail = errPayload.detail;
      } catch {
        /* ignore non-JSON error body */
      }
      throw new ApiError(detail, res.status);
    }
    return (await res.json()) as T;
  } catch (err) {
    if (err instanceof ApiError) throw err;
    const message = err instanceof Error ? err.message : String(err);
    throw new ApiError(message);
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", onAbort);
  }
}

export function fetchHealth(opts?: RequestOptions) {
  if (STATIC_SNAPSHOT) return getStatic<Health>("health.json", opts);
  return getJson<Health>("/health", { timeoutMs: 4000, ...opts });
}

export function fetchDates(opts?: RequestOptions) {
  if (STATIC_SNAPSHOT) return getStatic<{ dates: string[] }>("dates.json", opts);
  return getJson<{ dates: string[] }>("/dates", { timeoutMs: 8000, ...opts });
}

export function fetchPredictions(date: string, horizon: Horizon, opts?: RequestOptions) {
  if (STATIC_SNAPSHOT) return getStatic<Record<Horizon, RawPrediction[]>>(`predictions/${date}.json`, opts).then((all) => all[horizon]);
  return getJson<RawPrediction[]>(
    `/predict/all?date=${encodeURIComponent(date)}&horizon=${encodeURIComponent(horizon)}`,
    { timeoutMs: 12000, ...opts },
  );
}

/** Compact 90-day national summary used by the archived season replay. */
export function fetchReplay(opts?: RequestOptions) {
  return getStatic<ReplayPayload>("replay.json", opts);
}

export function fetchThresholds(opts?: RequestOptions) {
  if (STATIC_SNAPSHOT) return getStatic<RiskConfig>("thresholds.json", opts);
  return getJson<RiskConfig>("/thresholds", { timeoutMs: 5000, ...opts });
}

export function fetchModelInfo(opts?: RequestOptions) {
  if (STATIC_SNAPSHOT) return getStatic<ModelInfo>("model.json", opts);
  return getJson<ModelInfo>("/model/info", { timeoutMs: 5000, ...opts });
}

export interface TrendPayload {
  points: Array<{
    date: string;
    probability: number | null;
    band: "low" | "moderate" | "high" | "very_high" | "unknown";
    action?: string;
    threshold?: number | null;
  }>;
}

export function fetchStationTrend(stationId: number, horizon: Horizon, opts?: RequestOptions) {
  return getStatic<TrendPayload>(`trends/${horizon}/${stationId}.json`, opts);
}

/**
 * Server-side station history. One request replaces the previous 30-request
 * fan-out over /predict/all and lets the API reuse its per-date prediction
 * cache. Older deployments return 404, so callers can fall back safely.
 */
export function fetchStationTrendLive(
  stationId: number,
  dates: string[],
  horizon: Horizon,
  opts?: RequestOptions,
) {
  const query = new URLSearchParams({
    station_id: String(stationId),
    horizon,
    dates: dates.join(","),
  });
  return getJson<TrendPayload>(`/predict/trend?${query.toString()}`, {
    timeoutMs: 25_000,
    ...opts,
  });
}

export function fetchExplanation(
  stationId: number,
  date: string,
  horizon: Horizon,
  topK = 6,
  opts?: RequestOptions,
) {
  if (STATIC_SNAPSHOT) {
    return Promise.reject(new ApiError("Explanations require the live inference API.", 404));
  }
  const query = new URLSearchParams({
    station_id: String(stationId),
    date,
    horizon,
    top_k: String(topK),
  });
  return getJson<ExplainPayload>(`/explain?${query.toString()}`, {
    timeoutMs: 12_000,
    ...opts,
  });
}

export function fetchAlertsFeed(status?: string, limit = 100, opts?: RequestOptions) {
  if (STATIC_SNAPSHOT) {
    return Promise.resolve<AlertsFeedPayload>({ alerts: [], pending_count: 0, total_count: 0 });
  }
  const query = new URLSearchParams({ limit: String(limit) });
  if (status) query.set("status", status);
  return getJson<AlertsFeedPayload>(`/alerts/feed?${query.toString()}`, {
    timeoutMs: 8000,
    ...opts,
  });
}

export function approveAlertDraft(
  draftId: string,
  approver: string,
  adminKey: string,
  opts?: RequestOptions,
) {
  const query = new URLSearchParams({ approver });
  return postJson<{ draft_id: string; status: string; message: string }>(
    `/alerts/${encodeURIComponent(draftId)}/approve?${query.toString()}`,
    {
      headers: { "X-Admin-API-Key": adminKey },
      ...opts,
    },
  );
}

export function rejectAlertDraft(
  draftId: string,
  reviewer: string,
  adminKey: string,
  reason = "",
  opts?: RequestOptions,
) {
  const query = new URLSearchParams({ reviewer, reason });
  return postJson<{ draft_id: string; status: string; message: string }>(
    `/alerts/${encodeURIComponent(draftId)}/reject?${query.toString()}`,
    {
      headers: { "X-Admin-API-Key": adminKey },
      ...opts,
    },
  );
}

async function getStatic<T>(path: string, opts: RequestOptions = {}): Promise<T> {
  const res = await fetch(`${SNAPSHOT_BASE}/${path}`, { headers: { Accept: "application/json" }, signal: opts.signal });
  if (!res.ok) throw new ApiError(`Snapshot ${path} responded ${res.status}`, res.status);
  return (await res.json()) as T;
}

