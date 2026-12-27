import { createContext, useCallback, useContext, useMemo, useState } from "react";
import { ExternalLink, ShieldAlert, ShieldCheck } from "lucide-react";
import { API_BASE, STATIC_SNAPSHOT } from "@/lib/api";
import { shortDate } from "@/lib/format";
import { evaluateFreshness } from "@/lib/freshness";
import { useHealth, useModelInfo, useRiskConfig } from "@/lib/queries";
import { useApp } from "./AppProvider";
import { Dialog } from "@/components/ui/Dialog";
import { Skeleton } from "@/components/ui/MotionPrimitives";

interface ProvenanceValue {
  open: () => void;
  close: () => void;
  isOpen: boolean;
}

const ProvenanceContext = createContext<ProvenanceValue | null>(null);

/**
 * Inspectable data honesty: every source, its last date and SLA, the frozen
 * model identity, and the raw health endpoint — in one place.
 */
export function ProvenanceProvider({ children }: { children: React.ReactNode }) {
  const [isOpen, setOpen] = useState(false);
  const open = useCallback(() => setOpen(true), []);
  const close = useCallback(() => setOpen(false), []);
  const value = useMemo<ProvenanceValue>(() => ({ open, close, isOpen }), [open, close, isOpen]);

  return (
    <ProvenanceContext.Provider value={value}>
      {children}
      <ProvenanceDrawer open={isOpen} onClose={close} />
    </ProvenanceContext.Provider>
  );
}

export function useProvenance(): ProvenanceValue {
  const ctx = useContext(ProvenanceContext);
  if (!ctx) throw new Error("useProvenance must be used inside ProvenanceProvider");
  return ctx;
}

function ProvenanceDrawer({ open, onClose }: { open: boolean; onClose: () => void }) {
  const health = useHealth();
  const model = useModelInfo();
  const risk = useRiskConfig();
  const { dataMode, date } = useApp();
  const h = health.data;
  const freshness = evaluateFreshness(h?.latest_feature_date ?? null);
  const rawUrl = STATIC_SNAPSHOT ? `${import.meta.env.BASE_URL}data/snapshot/health.json` : `${API_BASE}/health`;

  const modeLabel = dataMode === "demo"
    ? "Synthetic demo mode"
    : STATIC_SNAPSHOT
      ? "Archived precomputed snapshot"
      : h?.status === "ok"
        ? "Live inference API"
        : "API unavailable";

  return (
    <Dialog open={open} onClose={onClose} title="Data provenance" eyebrow="Inspect the evidence" side="right" width={500}>
      <div className="provenance-intro">
        <span className="provenance-intro__icon">{h?.degraded || health.isError ? <ShieldAlert size={18} /> : <ShieldCheck size={18} />}</span>
        <div>
          <strong>{modeLabel}</strong>
          <p>{STATIC_SNAPSHOT
            ? "This public demo runs on a frozen, precomputed D16 forecast snapshot. It is not connected to live river gauges and is not an official flood warning."
            : "Numbers shown here come from the Aabhas inference API and the feature store described below. Always follow FFWC and local authorities for official warnings."}</p>
        </div>
      </div>

      {health.isLoading && !h ? <Skeleton lines={5} /> : (
        <>
          <div className="micro provenance-section">Freshness</div>
          <dl className="provenance-facts">
            <div><dt>Latest feature date</dt><dd className="num">{h?.latest_feature_date ? shortDate(h.latest_feature_date) : "—"}</dd></div>
            <div><dt>Age vs today</dt><dd style={{ color: freshness.warn ? "var(--band-high)" : "var(--band-low)" }}>{freshness.label}</dd></div>
            <div><dt>Feature-store dates</dt><dd className="num">{h?.feature_store_dates?.toLocaleString() ?? "—"}</dd></div>
            <div><dt>Report generated (UTC)</dt><dd className="num">{h?.timestamp ? h.timestamp.replace("T", " ").slice(0, 19) : "—"}</dd></div>
            <div><dt>Viewing date</dt><dd className="num">{date || "—"}</dd></div>
            {h?.latencyMs != null ? <div><dt>Health round-trip</dt><dd className="num">{h.latencyMs} ms</dd></div> : null}
          </dl>

          <div className="micro provenance-section">Model identity</div>
          <dl className="provenance-facts">
            <div><dt>Decision / version</dt><dd className="num">{model.data?.decision ?? h?.model_version ?? "D16"}</dd></div>
            <div><dt>Feature set</dt><dd className="num">{model.data?.feature_set ?? "—"}</dd></div>
            <div><dt>Feature count</dt><dd className="num">{model.data?.n_features ?? "—"}</dd></div>
            <div><dt>Per-horizon models</dt><dd className="num">{model.data?.per_horizon_family ? Object.values(model.data.per_horizon_family).join(" / ") : "—"}</dd></div>
            <div><dt>Frozen at (UTC)</dt><dd className="num">{model.data?.frozen_at_utc ? model.data.frozen_at_utc.replace("T", " ").slice(0, 19) : "—"}</dd></div>
            <div><dt>Decision cost rule</dt><dd className="num">{risk.data?.cost_ratio ?? "C_FN=10, C_FP=1"}</dd></div>
          </dl>

          {h?.sources && Object.keys(h.sources).length > 0 ? (
            <>
              <div className="micro provenance-section">Upstream sources</div>
              <div className="provenance-sources">
                {Object.entries(h.sources).map(([name, source]) => {
                  const ok = source.status === "ok";
                  return (
                    <div key={name} className="provenance-source">
                      <span className="provenance-source__dot" style={{ background: ok ? "var(--band-low)" : source.critical ? "var(--band-high)" : "var(--band-moderate)" }} />
                      <span className="provenance-source__name">{name}{source.critical ? <em>critical</em> : null}</span>
                      <span className="num provenance-source__date">{source.last_date ? shortDate(source.last_date) : "—"}</span>
                      <span className="num provenance-source__lag">{source.lag_days != null ? `${source.lag_days}d${source.max_lag_days != null ? ` / ${source.max_lag_days}d SLA` : ""}` : source.status ?? "—"}</span>
                    </div>
                  );
                })}
              </div>
            </>
          ) : null}

          <div className="provenance-foot">
            <p>Probabilities are model guidance, not official warnings. Never use archived or stale data for emergency decisions.</p>
            <a className="text-link" href={rawUrl} target="_blank" rel="noreferrer">Open raw health.json <ExternalLink size={13} /></a>
          </div>
        </>
      )}
    </Dialog>
  );
}
