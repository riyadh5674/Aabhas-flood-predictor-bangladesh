import { useMemo, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { BellRing, Check, Clock, KeyRound, ShieldAlert, X } from "lucide-react";
import { approveAlertDraft, rejectAlertDraft, STATIC_SNAPSHOT } from "@/lib/api";
import { queryKeys, useAlertsFeed, useHorizonSet } from "@/lib/queries";
import { SEVERITY, BAND_META } from "@/lib/risk";
import { pctPoints } from "@/lib/format";
import type { AlertRecordStatus, Horizon } from "@/lib/types";
import { useApp } from "@/state/AppProvider";
import { useI18n } from "@/state/i18n";
import { useToast } from "@/state/ToastProvider";
import { PageHeader } from "@/components/ui/PageHeader";
import { Card } from "@/components/ui/Card";
import { Reveal } from "@/components/ui/Reveal";
import { Segmented } from "@/components/ui/Segmented";
import { BandChip } from "@/components/ui/BandChip";
import { StatusPill } from "@/components/StatusPill";
import { EmptyState, ErrorState } from "@/components/ui/States";
import { Link } from "react-router-dom";

type AlertTab = "signals" | "queue";
type QueueFilter = "all" | AlertRecordStatus;

const SESSION_KEY_NAME = "aabhas.adminKey";
const SESSION_OFFICER_NAME = "aabhas.officerName";

export function AlertsPage() {
  const { t } = useI18n();
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const { date, horizon, setHorizon, dataMode } = useApp();

  const [tab, setTab] = useState<AlertTab>("signals");
  const [queueFilter, setQueueFilter] = useState<QueueFilter>("all");
  const [officerName, setOfficerName] = useState<string>(() => {
    try {
      return sessionStorage.getItem(SESSION_OFFICER_NAME) ?? "duty_officer";
    } catch {
      return "duty_officer";
    }
  });
  const [adminKey, setAdminKey] = useState<string>(() => {
    try {
      return sessionStorage.getItem(SESSION_KEY_NAME) ?? "";
    } catch {
      return "";
    }
  });
  const [busyId, setBusyId] = useState<string | null>(null);

  const horizons = useHorizonSet(date, dataMode);
  const feed = useAlertsFeed(queueFilter === "all" ? undefined : queueFilter, dataMode);

  const forecast = horizons[horizon];
  const rows = forecast.data?.rows ?? [];
  const elevated = useMemo(
    () =>
      [...rows]
        .filter((r) => r.band === "high" || r.band === "very_high")
        .sort((a, b) => SEVERITY[b.band] - SEVERITY[a.band] || (b.probability ?? 0) - (a.probability ?? 0)),
    [rows],
  );

  const counts = useMemo(
    () => ({
      watch: rows.filter((r) => r.band === "moderate").length,
      warning: rows.filter((r) => r.band === "high").length,
      high: rows.filter((r) => r.band === "very_high").length,
    }),
    [rows],
  );

  const saveSessionAuth = (nextOfficer: string, nextKey: string) => {
    setOfficerName(nextOfficer);
    setAdminKey(nextKey);
    try {
      sessionStorage.setItem(SESSION_OFFICER_NAME, nextOfficer);
      if (nextKey) sessionStorage.setItem(SESSION_KEY_NAME, nextKey);
      else sessionStorage.removeItem(SESSION_KEY_NAME);
    } catch {
      /* ignore sessionStorage unavailability */
    }
  };

  const handleDecision = async (draftId: string, action: "approve" | "reject") => {
    if (!adminKey.trim()) {
      toast({
        title: "Admin API key required",
        description: "Enter X-Admin-API-Key to approve or dismiss draft alerts.",
        tone: "danger",
      });
      return;
    }
    const actor = officerName.trim() || "duty_officer";
    setBusyId(draftId);
    try {
      if (action === "approve") {
        const res = await approveAlertDraft(draftId, actor, adminKey.trim());
        toast({ title: `Alert ${res.status}`, description: `Draft ${draftId} signed by ${actor}.`, tone: "success" });
      } else {
        await rejectAlertDraft(draftId, actor, adminKey.trim(), "Dismissed in duty-officer console");
        toast({ title: "Alert dismissed", description: `Draft ${draftId} logged as rejected.`, tone: "info" });
      }
      await queryClient.invalidateQueries({ queryKey: ["alerts-feed"] });
    } catch (err) {
      toast({
        title: "Action failed",
        description: err instanceof Error ? err.message : "Could not update draft alert.",
        tone: "danger",
      });
    } finally {
      setBusyId(null);
    }
  };

  const pendingCount = feed.data?.pending_count ?? 0;
  const queueRecords = feed.data?.alerts ?? [];

  return (
    <div className="space-y-6">
      <Reveal>
        <PageHeader
          eyebrow={t("alerts.title")}
          title="Signals worth checking"
          description={
            <>
              Model signals for the selected {horizon.toUpperCase()} outlook and human-in-the-loop alert queue. Follow FFWC for official warnings.
            </>
          }
          actions={
            <>
              <StatusPill compact />
              <Segmented<AlertTab>
                value={tab}
                options={[
                  { value: "signals", label: t("alerts.signalsTab") },
                  {
                    value: "queue",
                    label: pendingCount > 0 ? `${t("alerts.queueTab")} (${pendingCount})` : t("alerts.queueTab"),
                  },
                ]}
                onChange={setTab}
                ariaLabel="Alert view"
              />
              {tab === "signals" ? (
                <Segmented<Horizon>
                  value={horizon}
                  options={[
                    { value: "24h", label: "24 h" },
                    { value: "48h", label: "48 h" },
                    { value: "72h", label: "72 h" },
                  ] as { value: Horizon; label: string }[]}
                  onChange={setHorizon}
                  ariaLabel="Horizon"
                />
              ) : null}
            </>
          }
        />
      </Reveal>

      {tab === "signals" ? (
        <>
          <Reveal delay={0.06}>
            <div className="grid gap-3 md:grid-cols-3">
              <Card className="p-4">
                <div className="flex items-center justify-between">
                  <div>
                    <div className="micro mb-0.5">{t("alerts.watch")}</div>
                    <div className="text-[28px] font-semibold leading-none" style={{ color: BAND_META.moderate.color }}>
                      {forecast.isError || forecast.isLoading || !date ? "—" : counts.watch}
                    </div>
                  </div>
                  <ShieldAlert size={18} style={{ color: BAND_META.moderate.color }} />
                </div>
              </Card>
              <Card className="p-4">
                <div className="flex items-center justify-between">
                  <div>
                    <div className="micro mb-0.5">{t("alerts.warning")}</div>
                    <div className="text-[28px] font-semibold leading-none" style={{ color: BAND_META.high.color }}>
                      {forecast.isError || forecast.isLoading || !date ? "—" : counts.warning}
                    </div>
                  </div>
                  <BellRing size={18} style={{ color: BAND_META.high.color }} />
                </div>
              </Card>
              <Card className="p-4">
                <div className="flex items-center justify-between">
                  <div>
                    <div className="micro mb-0.5">{t("alerts.high")}</div>
                    <div className="text-[28px] font-semibold leading-none" style={{ color: BAND_META.very_high.color }}>
                      {forecast.isError || forecast.isLoading || !date ? "—" : counts.high}
                    </div>
                  </div>
                  <Clock size={18} style={{ color: BAND_META.very_high.color }} />
                </div>
              </Card>
            </div>
          </Reveal>

          <Reveal delay={0.1}>
            <div className="space-y-2">
              {!date ? (
                <EmptyState title="No forecast date is available" description="Connect the Aabhas API and load its available feature dates to see risk signals." />
              ) : forecast.isError ? (
                <ErrorState title="Forecasts are unavailable" description={forecast.error instanceof Error ? forecast.error.message : "Check the API connection and try again."} onRetry={() => void forecast.refetch()} />
              ) : forecast.isLoading ? (
                <EmptyState title="Loading forecast signals…" description="We’re retrieving model output for the selected date and horizon." />
              ) : elevated.length ? (
                elevated.map((row, i) => (
                  <Card key={row.stationId} className="p-4 card--hover" style={{ borderColor: `color-mix(in srgb, ${BAND_META[row.band].color} 20%, var(--border))` }}>
                    <div className="flex items-center justify-between gap-3 mb-2">
                      <div className="flex items-center gap-2">
                        <span className="num text-[11px] faint">{String(i + 1).padStart(2, "0")}</span>
                        <span className="text-[13px] font-medium">{row.station.name}</span>
                      </div>
                      <BandChip band={row.band} />
                    </div>
                    <div className="flex items-center gap-1 text-[11px]">
                      <span className="muted">{row.station.district}</span>
                      <span className="faint">·</span>
                      <span className="muted">{row.station.division}</span>
                    </div>
                    <div className="mt-1.5 flex items-end gap-2">
                      <span className="num text-[18px] font-semibold">{pctPoints(row.probability, 1)}</span>
                      <span className="text-[11px] muted">%</span>
                      <span className="num text-[11px] faint ml-auto">{row.horizon}</span>
                    </div>
                    <p className="mt-2.5 text-[11.5px] leading-relaxed text-2">{BAND_META[row.band].operational}</p>
                    <Link className="alert-open-link" to={`/stations/${row.stationId}`}>Review station outlook <span aria-hidden="true">→</span></Link>
                  </Card>
                ))
              ) : (
                <div className="p-10 text-center">
                  <EmptyState
                    title={t("alerts.none")}
                    description="No station signals are in a high or very high band for this date and outlook. Always keep an eye on official local advisories."
                  />
                </div>
              )}
            </div>
          </Reveal>
        </>
      ) : (
        <Reveal delay={0.05}>
          <div className="space-y-4">
            {STATIC_SNAPSHOT || dataMode === "demo" ? (
              <EmptyState
                title="Live API required for duty-officer queue"
                description="Draft evaluation, human sign-off, and dispatch audit logs run on the FastAPI backend."
              />
            ) : (
              <>
                <Card className="p-4">
                  <div className="flex flex-wrap items-end justify-between gap-3">
                    <div className="flex flex-wrap items-center gap-3">
                      <label className="flex flex-col gap-1 text-[11px]">
                        <span className="muted">Officer ID</span>
                        <input
                          type="text"
                          value={officerName}
                          onChange={(e) => saveSessionAuth(e.target.value, adminKey)}
                          placeholder="duty_officer"
                          className="rounded-lg border px-2.5 py-1.5 text-[12px] bg-transparent"
                          style={{ borderColor: "var(--border)" }}
                        />
                      </label>
                      <label className="flex flex-col gap-1 text-[11px]">
                        <span className="muted flex items-center gap-1">
                          <KeyRound size={11} /> Admin API Key (session only)
                        </span>
                        <input
                          type="password"
                          value={adminKey}
                          onChange={(e) => saveSessionAuth(officerName, e.target.value)}
                          placeholder="X-Admin-API-Key"
                          className="rounded-lg border px-2.5 py-1.5 text-[12px] bg-transparent"
                          style={{ borderColor: "var(--border)" }}
                        />
                      </label>
                    </div>
                    <Segmented<QueueFilter>
                      value={queueFilter}
                      options={[
                        { value: "all", label: "All" },
                        { value: "draft", label: "Draft" },
                        { value: "approved", label: "Approved" },
                        { value: "dispatched", label: "Dispatched" },
                        { value: "rejected", label: "Rejected" },
                      ]}
                      onChange={setQueueFilter}
                      ariaLabel="Queue status filter"
                    />
                  </div>
                </Card>

                {feed.isLoading ? (
                  <EmptyState title="Loading alert queue…" description="Fetching evaluated alert drafts and audit states." />
                ) : feed.isError ? (
                  <ErrorState
                    title="Could not load alert queue"
                    description={feed.error instanceof Error ? feed.error.message : "Check API status."}
                    onRetry={() => void feed.refetch()}
                  />
                ) : queueRecords.length ? (
                  <div className="space-y-2">
                    {queueRecords.map((item) => {
                      const band = BAND_META[item.risk_band] ? item.risk_band : "unknown";
                      const isDraft = item.status === "draft" && Boolean(item.draft_id);
                      const isBusy = busyId === item.draft_id;
                      return (
                        <Card key={item.draft_id ?? `${item.station_id}-${item.horizon}-${item.triggered_at}`} className="p-4">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <div className="flex items-center gap-2">
                              <span className="num text-[12px] font-semibold">Station #{item.station_id}</span>
                              <BandChip band={band} />
                              <span className="num text-[11px] muted">{item.horizon} · {item.date}</span>
                            </div>
                            <span className="num text-[11px] uppercase px-2 py-0.5 rounded-full border" style={{ borderColor: "var(--border)" }}>
                              {item.status}
                            </span>
                          </div>
                          <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-[12px]">
                            <span className="muted">
                              Level: <strong>{item.alert_level}</strong> · Probability:{" "}
                              <strong className="num">{(item.probability * 100).toFixed(1)}%</strong> · Trigger: {item.reason}
                            </span>
                            <Link className="alert-open-link" to={`/stations/${item.station_id}`}>
                              Inspect station →
                            </Link>
                          </div>
                          {isDraft ? (
                            <div className="mt-3 flex items-center gap-2">
                              <button
                                type="button"
                                disabled={isBusy}
                                onClick={() => void handleDecision(item.draft_id!, "approve")}
                                className="btn btn--sm flex items-center gap-1"
                              >
                                <Check size={13} /> {t("alerts.approve")}
                              </button>
                              <button
                                type="button"
                                disabled={isBusy}
                                onClick={() => void handleDecision(item.draft_id!, "reject")}
                                className="icon-btn px-2.5 py-1 text-[12px] flex items-center gap-1"
                              >
                                <X size={13} /> {t("alerts.reject")}
                              </button>
                            </div>
                          ) : null}
                        </Card>
                      );
                    })}
                  </div>
                ) : (
                  <EmptyState
                    title="No alert records yet"
                    description="Evaluated alert drafts appear here after the daily pipeline runs alert evaluation."
                  />
                )}
              </>
            )}
          </div>
        </Reveal>
      )}
      <div className="alert-trust-note"><ShieldAlert size={16} /><span><strong>These are model signals, not official alerts.</strong> Confirm conditions and any action with FFWC and your local authorities.</span><Link to="/map">Open map</Link></div>
    </div>
  );
}

export default AlertsPage;
