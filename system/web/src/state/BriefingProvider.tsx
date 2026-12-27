import { createContext, useCallback, useContext, useMemo, useState } from "react";
import { Check, Copy, Printer } from "lucide-react";
import { STATIC_SNAPSHOT } from "@/lib/api";
import { longDate, pctPoints, shortDate } from "@/lib/format";
import { evaluateFreshness } from "@/lib/freshness";
import { aggregateDivisions } from "@/lib/aggregate";
import { BAND_META, SEVERITY } from "@/lib/risk";
import type { Horizon, StationRisk } from "@/lib/types";
import { useHealth, useStations } from "@/lib/queries";
import { useApp } from "./AppProvider";
import { Dialog } from "@/components/ui/Dialog";

interface BriefingContextValue {
  open: (rows: StationRisk[], horizon: Horizon) => void;
  close: () => void;
}

const BriefingContext = createContext<BriefingContextValue | null>(null);

/**
 * Turns the currently selected model outlook into a truthful, shareable,
 * printable one-page briefing. Every statement is derived from the loaded rows.
 */
export function BriefingProvider({ children }: { children: React.ReactNode }) {
  const [state, setState] = useState<{ rows: StationRisk[]; horizon: Horizon } | null>(null);
  const open = useCallback((rows: StationRisk[], horizon: Horizon) => setState({ rows, horizon }), []);
  const close = useCallback(() => setState(null), []);
  const value = useMemo<BriefingContextValue>(() => ({ open, close }), [open, close]);

  return (
    <BriefingContext.Provider value={value}>
      {children}
      {state ? <BriefingSheet rows={state.rows} horizon={state.horizon} onClose={close} /> : null}
    </BriefingContext.Provider>
  );
}

export function useBriefing(): BriefingContextValue {
  const ctx = useContext(BriefingContext);
  if (!ctx) throw new Error("useBriefing must be used inside BriefingProvider");
  return ctx;
}

function buildBriefing(rows: StationRisk[], horizon: Horizon, date: string) {
  const reporting = rows.filter((r) => r.probability != null);
  const elevated = reporting.filter((r) => r.band === "high" || r.band === "very_high");
  const ranked = [...reporting].sort(
    (a, b) => SEVERITY[b.band] - SEVERITY[a.band] || (b.probability ?? 0) - (a.probability ?? 0),
  );
  const divisions = aggregateDivisions(rows).sort(
    (a, b) => SEVERITY[b.worst] - SEVERITY[a.worst] || (b.maxProbability ?? 0) - (a.maxProbability ?? 0),
  );
  const topDivisions = divisions.filter((d) => d.elevated > 0).slice(0, 3);
  const lead = ranked[0] ?? null;

  const summary =
    `${reporting.length} of ${rows.length} river stations have model guidance for this date. ` +
    (elevated.length
      ? `${elevated.length} station${elevated.length === 1 ? "" : "s"} fall in the High or Very high risk band.`
      : "No station reaches the High or Very high risk band.");

  const lines: string[] = [];
  lines.push(`Aabhas outlook briefing — ${longDate(date)} — ${horizon.toUpperCase()} lead time`);
  if (STATIC_SNAPSHOT) lines.push("ARCHIVED PRECOMPUTED D16 SNAPSHOT · NOT LIVE DATA · NOT AN OFFICIAL FLOOD WARNING");
  lines.push("");
  lines.push(summary);
  if (lead) {
    lines.push(
      `Highest station signal: ${lead.station.name} (${lead.station.district}, ${lead.station.river || "river gauge"}) ` +
      `at ${pctPoints(lead.probability, 1)}% — ${BAND_META[lead.band].label}. ${BAND_META[lead.band].guidance}`,
    );
  }
  if (topDivisions.length) {
    lines.push(
      `Divisions with elevated signals: ${topDivisions.map((d) => `${d.name} (${d.elevated})`).join(", ")}.`,
    );
  }
  lines.push("");
  lines.push("Top station signals:");
  ranked.slice(0, 5).forEach((r, i) => {
    lines.push(`${i + 1}. ${r.station.name} · ${r.station.district} · ${pctPoints(r.probability, 1)}% · ${BAND_META[r.band].label}`);
  });
  lines.push("");
  lines.push("Use this as context only. Follow FFWC and local authorities for official warnings and evacuation instructions.");
  return { reporting, elevated, ranked, topDivisions, lead, summary, text: lines.join("\n") };
}

function BriefingSheet({ rows, horizon, onClose }: { rows: StationRisk[]; horizon: Horizon; onClose: () => void }) {
  const { date } = useApp();
  const health = useHealth();
  const stations = useStations();
  const [copied, setCopied] = useState(false);
  const brief = useMemo(() => buildBriefing(rows, horizon, date), [rows, horizon, date]);
  const freshness = evaluateFreshness(health.data?.latest_feature_date ?? null);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(brief.text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2000);
    } catch {
      /* clipboard blocked by the browser */
    }
  };
  const print = () => {
    document.body.classList.add("briefing-printing");
    window.print();
    window.setTimeout(() => document.body.classList.remove("briefing-printing"), 600);
  };

  return (
    <>
      <Dialog open onClose={onClose} title="Outlook briefing" eyebrow={`${longDate(date)} · ${horizon.toUpperCase()}`} side="center" width={640}>
        <div className="briefing-body">
          {STATIC_SNAPSHOT && <div className="briefing-warning">Archived D16 snapshot · not live river data · not an official flood warning</div>}
          <p className="briefing-lead">{brief.summary}</p>
          {brief.lead ? <div className="briefing-lead-card" style={{ "--lead-color": BAND_META[brief.lead.band].color } as React.CSSProperties}>
            <div className="micro">Highest station signal</div>
            <strong>{brief.lead.station.name}</strong>
            <span>{brief.lead.station.district} · {brief.lead.station.river || "River gauge"}</span>
            <div className="briefing-lead-card__value"><b>{pctPoints(brief.lead.probability, 1)}%</b><span style={{ color: BAND_META[brief.lead.band].color }}>{BAND_META[brief.lead.band].label}</span></div>
            <p>{BAND_META[brief.lead.band].guidance}</p>
          </div> : null}

          {brief.topDivisions.length > 0 ? <div className="briefing-divisions">
            <div className="micro">Divisions with elevated signals</div>
            <div>{brief.topDivisions.map((d) => <span key={d.name} className="briefing-pill" style={{ color: BAND_META[d.worst].color }}>{d.name} · {d.elevated}</span>)}</div>
          </div> : null}

          <div className="micro briefing-table-title">Top station signals</div>
          <table className="tbl briefing-table">
            <thead><tr><th>Station</th><th>District</th><th className="text-right">Probability</th><th className="text-right">Band</th></tr></thead>
            <tbody>{brief.ranked.slice(0, 5).map((r) => <tr key={r.stationId}>
              <td>{r.station.name}</td><td>{r.station.district}</td>
              <td className="text-right num">{pctPoints(r.probability, 1)}%</td>
              <td className="text-right" style={{ color: BAND_META[r.band].color, fontWeight: 600 }}>{BAND_META[r.band].label}</td>
            </tr>)}</tbody>
          </table>

          <div className="briefing-provenance">
            <div className="micro">Provenance</div>
            <p>
              Model D16 · {horizon.toUpperCase()} lead time · {brief.reporting.length} of {stations.data?.length ?? rows.length} stations reporting.
              {health.data?.latest_feature_date ? ` Latest model features: ${shortDate(health.data.latest_feature_date)} (${freshness.label}).` : ""}
              {health.data?.timestamp ? ` Snapshot generated ${health.data.timestamp.replace("T", " ").slice(0, 16)} UTC.` : ""}
            </p>
            <p className="briefing-disclaimer">Model estimates only. They do not replace FFWC alerts, gauge observations, or local emergency instructions.</p>
          </div>

          <div className="briefing-actions no-print">
            <button type="button" className="btn btn--primary" onClick={print}><Printer size={15} /> Print / save as PDF</button>
            <button type="button" className="btn btn--soft" onClick={() => void copy()}>{copied ? <Check size={15} /> : <Copy size={15} />} {copied ? "Copied" : "Copy text summary"}</button>
          </div>
        </div>
      </Dialog>

      {/* Clean print-only sheet */}
      <div className="briefing-print-sheet">
        <div className="briefing-print-sheet__head">
          <div className="micro">AABHAS · STATION-LEVEL FLOOD OUTLOOK</div>
          <h1>Outlook briefing</h1>
          <p>{longDate(date)} · {horizon.toUpperCase()} lead time</p>
        </div>
        {STATIC_SNAPSHOT && <div className="briefing-print-warning">ARCHIVED PRECOMPUTED D16 SNAPSHOT — NOT LIVE DATA — NOT AN OFFICIAL FLOOD WARNING</div>}
        <p>{brief.summary}</p>
        {brief.lead ? <p>Highest station signal: <strong>{brief.lead.station.name}</strong> ({brief.lead.station.district}) at {pctPoints(brief.lead.probability, 1)}% — {BAND_META[brief.lead.band].label}. {BAND_META[brief.lead.band].guidance}</p> : null}
        <table className="briefing-print-table">
          <thead><tr><th>Station</th><th>District</th><th>Probability</th><th>Band</th></tr></thead>
          <tbody>{brief.ranked.slice(0, 8).map((r) => <tr key={r.stationId}><td>{r.station.name}</td><td>{r.station.district}</td><td>{pctPoints(r.probability, 1)}%</td><td>{BAND_META[r.band].label}</td></tr>)}</tbody>
        </table>
        <div className="briefing-print-foot">
          <p>Model D16 · {brief.reporting.length} stations reporting{health.data?.latest_feature_date ? ` · Latest features ${shortDate(health.data.latest_feature_date)} (${freshness.label})` : ""}.</p>
          <p><strong>Disclaimer:</strong> Model guidance only, not an official warning. Follow FFWC and local authorities for current conditions and evacuation instructions.</p>
        </div>
      </div>
    </>
  );
}
