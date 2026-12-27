import { useEffect, useMemo, useRef, useState } from "react";
import { motion, useReducedMotion } from "motion/react";
import { Pause, Play, RotateCcw, SkipBack, SkipForward } from "lucide-react";
import { fetchReplay } from "@/lib/api";
import { pct, shortDate } from "@/lib/format";
import { DURATION, EASE } from "@/lib/motion";
import { BAND_META } from "@/lib/risk";
import { REPLAY_SPEEDS, replayIndex, replayPeakBand, replayStep, type ReplaySpeed } from "@/lib/replay";
import type { Horizon } from "@/lib/types";
import { useApp } from "@/state/AppProvider";

/**
 * Archived Season Replay — a real-data timeline scrubber over the 90-day
 * precomputed snapshot. Playback only changes the selected date; every number
 * shown comes from the same snapshot predictions used by the map.
 */
export function SeasonReplay({ horizon }: { horizon: Horizon }) {
  const { date, setDate, dates } = useApp();
  const reduce = useReducedMotion();
  const [days, setDays] = useState<Awaited<ReturnType<typeof fetchReplay>>["days"]>([]);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState<ReplaySpeed>(1);
  const [failed, setFailed] = useState(false);
  const timer = useRef<number | null>(null);

  useEffect(() => {
    let active = true;
    fetchReplay()
      .then((payload) => {
        if (!active) return;
        setDays(payload.days ?? []);
      })
      .catch(() => {
        if (active) setFailed(true);
      });
    return () => {
      active = false;
    };
  }, []);

  const currentIndex = useMemo(() => replayIndex(days, date), [days, date]);
  const current = currentIndex >= 0 ? days[currentIndex] : null;
  const stat = current?.[horizon];

  // Stop playback when the timeline reaches its final day.
  useEffect(() => {
    if (playing && currentIndex >= days.length - 1) setPlaying(false);
  }, [playing, currentIndex, days.length]);

  useEffect(() => {
    if (!playing || !days.length) return;
    timer.current = window.setInterval(() => {
      setDate(replayStep(days, date, 1));
    }, 1050 / speed);
    return () => {
      if (timer.current !== null) window.clearInterval(timer.current);
    };
  }, [playing, speed, days, date, setDate]);

  if (failed || days.length < 2 || !dates.includes(date)) return null;

  const maxElevated = Math.max(1, ...days.map((d) => d[horizon]?.elevated ?? 0));
  const peakBand = replayPeakBand(days, horizon, currentIndex);

  const jump = (delta: number) => {
    setPlaying(false);
    setDate(replayStep(days, date, delta));
  };
  const togglePlay = () => {
    if (currentIndex >= days.length - 1) setDate(days[0].date);
    setPlaying((p) => !p);
  };
  const restart = () => {
    setDate(days[0].date);
    setPlaying(true);
  };

  return (
    <section className="replay-card" aria-label="Archived season replay">
      <div className="replay-card__head">
        <div className="replay-card__title">
          <span className="replay-pulse" aria-hidden="true" />
          <div>
            <div className="micro">Archived season replay · 90 days</div>
            <h2>Watch the archived season unfold</h2>
          </div>
        </div>
        <div className="replay-card__readout">
          <div><span className="micro">Date</span><strong className="num">{shortDate(date)}</strong></div>
          <div><span className="micro">Elevated</span><strong className="num" style={{ color: (stat?.elevated ?? 0) > 0 ? "var(--band-high)" : "var(--band-low)" }}>{stat?.elevated ?? "—"} <small>stn</small></strong></div>
          <div><span className="micro">Peak</span><strong className="num">{pct(stat?.max_probability ?? null, 0)}</strong></div>
          <div><span className="micro">Season high</span><strong style={{ color: BAND_META[peakBand].color }}>{peakBand === "unknown" ? "—" : BAND_META[peakBand].label}</strong></div>
        </div>
      </div>

      <div className="replay-strip" role="group" aria-label="Select an archived date">
        {days.map((day, index) => {
          const dayStat = day[horizon];
          const barHeight = Math.max(5, Math.round(((dayStat?.elevated ?? 0) / maxElevated) * 100));
          const color = BAND_META[dayStat?.worst_band ?? "unknown"].color;
          const active = index === currentIndex;
          const past = index <= currentIndex;
          return (
            <button
              key={day.date}
              type="button"
              className={`replay-bar ${active ? "is-active" : ""} ${past ? "is-past" : ""}`}
              onClick={() => { setPlaying(false); setDate(day.date); }}
              aria-label={`${shortDate(day.date)}: ${dayStat?.elevated ?? 0} elevated stations, peak ${pct(dayStat?.max_probability ?? null, 0)}`}
              aria-pressed={active}
              title={`${shortDate(day.date)} · ${dayStat?.elevated ?? 0} elevated · peak ${pct(dayStat?.max_probability ?? null, 0)}`}
            >
              <motion.span
                className="replay-bar__fill"
                initial={reduce ? false : { scaleY: 0 }}
                animate={{ scaleY: 1, height: `${barHeight}%`, background: color }}
                transition={{ duration: DURATION.base, ease: EASE.expo, delay: reduce ? 0 : Math.min(index * 0.006, 0.35) }}
              />
            </button>
          );
        })}
      </div>

      <div className="replay-card__foot">
        <div className="replay-controls" role="group" aria-label="Replay controls">
          <button type="button" className="replay-btn" onClick={() => jump(-1)} aria-label="Previous archived day" title="Previous day"><SkipBack size={14} /></button>
          <button type="button" className="replay-btn replay-btn--play" onClick={togglePlay} aria-label={playing ? "Pause replay" : "Play replay"}>
            {playing ? <Pause size={14} /> : <Play size={14} />} {playing ? "Pause" : "Play"}
          </button>
          <button type="button" className="replay-btn" onClick={() => jump(1)} aria-label="Next archived day" title="Next day"><SkipForward size={14} /></button>
          <button type="button" className="replay-btn" onClick={restart} aria-label="Restart replay" title="Restart from first day"><RotateCcw size={13} /></button>
          <div className="replay-speed" role="group" aria-label="Playback speed">
            {REPLAY_SPEEDS.map((s) => (
              <button key={s} type="button" className={speed === s ? "is-active" : ""} onClick={() => setSpeed(s)} aria-pressed={speed === s}>{s}×</button>
            ))}
          </div>
        </div>
        <div className="replay-card__hint">
          <span className="num">{shortDate(days[0].date)}</span>
          <span>Archived D16 output · scrub or play to explore real dates — not live river observations</span>
          <span className="num">{shortDate(days[days.length - 1].date)}</span>
        </div>
      </div>
    </section>
  );
}
