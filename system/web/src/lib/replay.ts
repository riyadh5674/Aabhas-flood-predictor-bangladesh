import { SEVERITY } from "./risk";
import type { Band, Horizon } from "./types";

export interface ReplayDayStat {
  reporting: number;
  elevated: number;
  max_probability: number | null;
  worst_band: Band;
}

export interface ReplayDay {
  date: string;
  "24h"?: ReplayDayStat;
  "48h"?: ReplayDayStat;
  "72h"?: ReplayDayStat;
}

export interface ReplayPayload {
  days: ReplayDay[];
}

export const REPLAY_SPEEDS = [1, 2, 4] as const;
export type ReplaySpeed = (typeof REPLAY_SPEEDS)[number];

/** Index of the closest date at or before `date`, or -1 when outside the window. */
export function replayIndex(days: ReplayDay[], date: string): number {
  if (!date || !days.length) return -1;
  let lo = 0;
  let hi = days.length - 1;
  let found = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (days[mid].date <= date) {
      found = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return found;
}

/** Move one step through the replay window, clamped at both ends. */
export function replayStep(days: ReplayDay[], date: string, delta: number): string {
  if (!days.length) return date;
  const current = replayIndex(days, date);
  const next = Math.max(0, Math.min(days.length - 1, (current < 0 ? days.length - 1 : current) + delta));
  return days[next].date;
}

/** Strongest band in the replay strip so far, up to the selected index. */
export function replayPeakBand(
  days: ReplayDay[],
  horizon: Horizon,
  upToIndex: number,
): Band {
  let worst: Band = "unknown";
  for (let i = 0; i <= Math.min(upToIndex, days.length - 1); i += 1) {
    const band = days[i][horizon]?.worst_band ?? "unknown";
    if (SEVERITY[band] > SEVERITY[worst]) worst = band;
  }
  return worst;
}
