import { useMemo } from "react";
import { ArrowRight, ArrowUpRight, Compass, FileText, MapPinned, ShieldCheck, Waves } from "lucide-react";
import { Link, useNavigate } from "react-router-dom";
import { useHorizonSet, useStations } from "@/lib/queries";
import { STATIC_SNAPSHOT } from "@/lib/api";
import { aggregateDivisions } from "@/lib/aggregate";
import { BAND_META, SEVERITY } from "@/lib/risk";
import { pctPoints } from "@/lib/format";
import type { Horizon, StationRisk } from "@/lib/types";
import { useApp } from "@/state/AppProvider";
import { useI18n } from "@/state/i18n";
import { useBriefing } from "@/state/BriefingProvider";
import { Card } from "@/components/ui/Card";
import { BandChip } from "@/components/ui/BandChip";
import { CountUp } from "@/components/ui/CountUp";
import { Stagger, StaggerItem, SwapValue } from "@/components/ui/MotionPrimitives";
import { BangladeshMap } from "@/components/map/BangladeshMap";
import { StatusPill } from "@/components/StatusPill";
import { PinButton } from "@/components/ui/PinButton";
import { MyStations } from "@/components/watchlist/MyStations";
import { BrandMark } from "@/components/layout/BrandMark";

const HORIZONS: Horizon[] = ["24h", "48h", "72h"];

export function OverviewPage() {
  const { t } = useI18n();
  const { date, dataMode, setHorizon, horizon } = useApp();
  const { open: openBriefing } = useBriefing();
  const navigate = useNavigate();
  const forecast = useHorizonSet(date, dataMode);
  const stations = useStations();
  const rows = forecast["24h"].data?.rows ?? [];
  const divisions = useMemo(() => aggregateDivisions(rows), [rows]);
  const topStations = useMemo(() => [...rows].sort((a, b) => SEVERITY[b.band] - SEVERITY[a.band] || (b.probability ?? 0) - (a.probability ?? 0)).slice(0, 4), [rows]);
  const reporting = rows.filter((r) => r.probability != null).length;
  const elevated = rows.filter((r) => r.band === "high" || r.band === "very_high").length;
  const leadRow = topStations[0];
  const dateLabel = date ? new Date(`${date}T12:00:00`).toLocaleDateString("en-BD", { weekday: "long", day: "numeric", month: "long", timeZone: "Asia/Dhaka" }) : "Today";
  const source = forecast["24h"].data?.source;

  return (
    <div className="nodi-home space-y-6">
      <section className="home-hero">
        <div className="home-hero__copy">
          <div className="home-brand-line hero-enter" style={{ "--enter-delay": "0.02s" } as React.CSSProperties}><BrandMark compact size={19} /><span>AABHAS <i>·</i> BANGLADESH FLOOD OUTLOOK</span><StatusPill compact /></div>
          <p className="micro home-greeting hero-enter" style={{ "--enter-delay": "0.09s" } as React.CSSProperties}>{dateLabel} <span>·</span> {t("hero.eyebrow")}</p>
          <h1 className="display hero-enter" style={{ "--enter-delay": "0.15s" } as React.CSSProperties}>{t("home.titleA")}<br /><em>{t("home.titleB")}</em></h1>
          <p className="home-hero__description hero-enter" style={{ "--enter-delay": "0.22s" } as React.CSSProperties}>{t("home.description")}</p>
          <div className="home-hero__actions hero-enter" style={{ "--enter-delay": "0.29s" } as React.CSSProperties}><Link to="/map" className="btn btn--primary">{t("home.openMap")} <ArrowRight size={16} /></Link><Link to="/stations" className="btn btn--soft"><MapPinned size={15} /> {t("home.findStation")}</Link>{rows.length > 0 && <button type="button" className="btn btn--soft" onClick={() => openBriefing(rows, horizon)}><FileText size={15} /> Outlook briefing</button>}</div>
          {source === "demo" && <div className="home-demo-note hero-enter" style={{ "--enter-delay": "0.35s" } as React.CSSProperties}><span /> Showing illustrative sample values. These are not live forecasts.</div>}
          {source === "snapshot" && <div className="home-demo-note hero-enter" style={{ "--enter-delay": "0.35s" } as React.CSSProperties}><span /> Showing archived precomputed D16 guidance, not live river data or an official warning.</div>}
          {forecast["24h"].isError && <div className="map-request-error" role="alert"><strong>Forecast unavailable</strong><span>{forecast["24h"].error instanceof Error ? forecast["24h"].error.message : "Check the API connection or choose another date."}</span><button type="button" className="btn btn--sm" onClick={() => void forecast["24h"].refetch()}>Try again</button></div>}
        </div>
        <div className="home-hero__visual" aria-label="Bangladesh flood outlook map preview">
          <div className="home-hero__visual-label"><span className={STATIC_SNAPSHOT ? "snapshot-dot" : "live-dot"} /> {STATIC_SNAPSHOT ? "SNAPSHOT AT A GLANCE" : "BANGLADESH AT A GLANCE"} <SwapValue valueKey={date} className="num">{date}</SwapValue></div>
          <div className="home-map-preview"><BangladeshMap rows={rows} level="adm1" height={340} showStations={false} /></div>
          <div className="home-map-caption"><span><span className="home-map-caption__dot" /> River station coverage</span><Link to="/map">Open interactive map <ArrowUpRight size={13} /></Link></div>
        </div>
        <div className="home-hero__wave" aria-hidden="true"><Waves size={280} strokeWidth={0.6} /></div>
      </section>

      <Stagger as="section" className="home-metrics" ariaLabel="Forecast summary">
        <StaggerItem className="home-metric"><div className="micro">Stations reporting</div><div className="home-metric__number">{forecast["24h"].isError || forecast["24h"].isLoading || !date ? "—" : <CountUp value={reporting} />}<small> / {stations.data?.length ?? "—"}</small></div><p>Gauge outlooks available</p></StaggerItem>
        <StaggerItem className="home-metric home-metric--risk"><div className="micro">Elevated signals</div><div className="home-metric__number" style={{ color: elevated ? "var(--band-high)" : "var(--band-low)" }}>{forecast["24h"].isError || forecast["24h"].isLoading || !date ? "—" : <CountUp value={elevated} />}<small> stations</small></div><p>High or very high model risk</p></StaggerItem>
        <StaggerItem className="home-metric"><div className="micro">Forecast window</div><div className="home-metric__horizons">{HORIZONS.map((h) => <button key={h} type="button" onClick={() => { setHorizon(h); navigate(`/map?h=${h}`); }} aria-label={`View ${h} outlook`}>{h}</button>)}</div><p>Choose a lead time to explore</p></StaggerItem>
        <StaggerItem className="home-metric home-metric--source"><div className="micro">Data status</div><div className="home-metric__status"><StatusPill /></div><p>{source === "demo" ? "Sample mode · clearly labeled" : source === "snapshot" ? "Precomputed snapshot · not live data" : "Connection status updates automatically"}</p></StaggerItem>
      </Stagger>

      <MyStations rows={rows} />

      <section className="home-section-head"><div><div className="micro">{t("home.startRegion")}</div><h2>{t("home.regionTitle")}</h2><p>{t("home.regionHelp")}</p></div><Link to="/map" className="text-link">{t("home.allRegions")} <ArrowRight size={14} /></Link></section>
      <Stagger as="section" className="division-grid" ariaLabel="Flood outlook by division" step={0.045}>
        {divisions.slice(0, 8).map((division, index) => <StaggerItem key={division.name}><button type="button" className="division-card" onClick={() => navigate(`/map?region=${encodeURIComponent(division.name)}`)} style={{ "--division-color": BAND_META[division.worst].color } as React.CSSProperties}>
          <div className="division-card__top"><span className="division-card__index">{String(index + 1).padStart(2, "0")}</span><span className="division-card__risk"><span />{t(`band.${division.worst}`)}</span></div>
          <strong>{division.name}</strong><div className="division-card__bottom"><span>{division.reporting} stations reporting</span><span className="num">{division.maxProbability == null ? "—" : `${pctPoints(division.maxProbability, 1)}%`}<ArrowUpRight size={13} /></span></div>
          <span className="division-card__meter"><i style={{ width: `${Math.max(4, Math.min(100, (division.maxProbability ?? 0) * 100))}%` }} /></span>
        </button></StaggerItem>)}
        {divisions.length === 0 && <Card className="home-loading-card">{forecast["24h"].isError ? "Division outlooks are unavailable until the API returns predictions." : forecast["24h"].isLoading ? <><span className="home-loading-pulse" />Loading division outlooks…</> : "No division outlooks are available for this date."}</Card>}
      </Stagger>

      <section className="home-lower-grid">
        <Card className="home-watch-card">
          <div className="home-card-heading"><div><div className="micro">Station watch · 24 hours</div><h2>{elevated ? "Signals to keep an eye on" : "Your station outlook"}</h2></div><Link to="/stations" aria-label="See all stations"><ArrowUpRight size={17} /></Link></div>
          <p className="home-card-subtitle">The strongest station-level signals in the selected outlook.</p>
          <div className="home-station-list">{topStations.map((row, index) => <StationWatchItem key={row.stationId} row={row} rank={index + 1} onOpen={() => navigate(`/stations/${row.stationId}`)} />)}{!topStations.length && <div className="home-loading">{forecast["24h"].isError ? "Station forecasts are unavailable." : forecast["24h"].isLoading ? "Preparing your station outlook…" : "No station forecasts are available for this date."}</div>}</div>
          <Link to="/stations" className="home-card-footer">Browse all {stations.data?.length ?? "stations"} <ArrowRight size={14} /></Link>
        </Card>
        <Card className="home-ready-card">
          <div className="home-ready-card__icon"><Compass size={19} /></div><div className="micro">A useful next step</div><h2>Make a plan before you need one.</h2>
          <p>Know your nearest safe, higher ground. Keep medicines and documents together, and agree how your household will stay in touch if water rises.</p>
          <div className="home-ready-card__trust"><ShieldCheck size={16} /><span>Use forecasts as context. Follow FFWC and local authority instructions for official warnings.</span></div>
          <Link to="/about#prepare" className="home-ready-card__link">Preparedness guidance <ArrowRight size={14} /></Link>
        </Card>
      </section>
      {leadRow && <div className="sr-only">Highest current station signal: {leadRow.station.name}, {pctPoints(leadRow.probability, 1)} percent at 24 hours.</div>}
    </div>
  );
}

function StationWatchItem({ row, rank, onOpen }: { row: StationRisk; rank: number; onOpen: () => void }) {
  return <div className="home-station-row" role="button" tabIndex={0} onClick={onOpen} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onOpen(); } }}>
    <span className="home-station-row__rank">{String(rank).padStart(2, "0")}</span><span className="home-station-row__signal" style={{ background: BAND_META[row.band].color }} />
    <span className="home-station-row__identity"><strong>{row.station.name}</strong><small>{row.station.river || row.station.district} · {row.station.district}</small></span>
    <span className="home-station-row__readout"><strong style={{ color: BAND_META[row.band].color }}>{pctPoints(row.probability, 1)}%</strong><BandChip band={row.band} /></span>
    <PinButton stationId={row.stationId} label={row.station.name} compact />
    <ArrowUpRight size={15} className="home-station-row__arrow" />
  </div>;
}
