import { useEffect, useMemo, useState } from "react";
import { motion, useReducedMotion } from "motion/react";
import { fetchStationTrend } from "@/lib/api";
import { BAND_ORDER, BAND_META } from "@/lib/risk";
import { pctPoints, dayMonth } from "@/lib/format";
import type { Horizon } from "@/lib/types";
import type { RegionAgg } from "@/lib/aggregate";
import { DURATION, EASE } from "@/lib/motion";

interface PulsePoint {
  date: string;
  maxProbability: number | null;
}

/**
 * 30-day regional risk history built from real per-station trend files in the
 * snapshot. No synthetic series: if trend files are unavailable, nothing is drawn.
 */
export function RegionPulse({ region, horizon }: { region: RegionAgg; horizon: Horizon }) {
  const reduce = useReducedMotion();
  const [points, setPoints] = useState<PulsePoint[]>([]);
  const stationKey = region.stations.map((s) => s.stationId).slice(0, 12).join(",");

  useEffect(() => {
    const ids = stationKey.split(",").map(Number).filter(Boolean).slice(0, 12);
    if (!ids.length) return;
    let active = true;
    Promise.allSettled(ids.map((id) => fetchStationTrend(id, horizon)))
      .then((settled) => {
        if (!active) return;
        const byDate = new Map<string, number>();
        settled.forEach((res) => {
          if (res.status !== "fulfilled") return;
          for (const p of res.value.points) {
            if (p.probability == null) continue;
            byDate.set(p.date, Math.max(byDate.get(p.date) ?? 0, p.probability));
          }
        });
        const series = [...byDate.entries()]
          .sort(([a], [b]) => a.localeCompare(b))
          .slice(-30)
          .map(([date, maxProbability]) => ({ date, maxProbability }));
        setPoints(series);
      })
      .catch(() => setPoints([]));
    return () => { active = false; };
  }, [stationKey, horizon]);

  const path = useMemo(() => {
    if (points.length < 2) return "";
    const width = 240;
    const height = 54;
    const pad = 4;
    const step = width / (points.length - 1);
    return points.map((p, i) => {
      const x = i * step;
      const y = height - pad - (p.maxProbability ?? 0) * (height - pad * 2);
      return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(" ");
  }, [points]);

  const bandCounts = useMemo(() => BAND_ORDER.map((band) => ({
    band,
    count: region.stations.filter((s) => s.band === band).length,
  })), [region.stations]);

  if (!points.length) return null;
  const last = points[points.length - 1];
  const first = points[0];
  const delta = (last.maxProbability ?? 0) - (first.maxProbability ?? 0);

  return (
    <div className="region-pulse">
      <div className="region-pulse__head">
        <div><div className="micro">30-day regional risk</div><strong>{dayMonth(first.date)} → {dayMonth(last.date)}</strong></div>
        <span className="num" style={{ color: delta > 0.02 ? "var(--band-high)" : delta < -0.02 ? "var(--band-low)" : "var(--muted)" }}>
          {delta > 0 ? "+" : ""}{(delta * 100).toFixed(0)} pts
        </span>
      </div>
      <svg viewBox="0 0 240 54" className="region-pulse__chart" role="img" aria-label={`Regional peak probability over ${points.length} days, ending at ${pctPoints(last.maxProbability, 1)} percent`} preserveAspectRatio="none">
        <line x1="0" y1="50" x2="240" y2="50" stroke="var(--border)" strokeWidth="1" />
        {path ? <motion.path
          d={path} fill="none" stroke={BAND_META[region.worst].color} strokeWidth="2.2"
          strokeLinecap="round" strokeLinejoin="round"
          initial={reduce ? false : { pathLength: 0, opacity: 0.4 }}
          animate={{ pathLength: 1, opacity: 1 }}
          transition={{ duration: DURATION.slow, ease: EASE.expo }}
        /> : null}
      </svg>
      <div className="region-pulse__bands">
        {bandCounts.filter((b) => b.count > 0).map(({ band, count }) => (
          <span key={band} className="region-pulse__band"><i style={{ background: BAND_META[band].color }} />{BAND_META[band].short} {count}</span>
        ))}
      </div>
    </div>
  );
}
