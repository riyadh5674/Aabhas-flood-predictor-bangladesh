import { useMemo } from "react";
import { ArrowUpRight, BookmarkCheck, X } from "lucide-react";
import { useNavigate } from "react-router-dom";
import { BAND_META } from "@/lib/risk";
import { pctPoints } from "@/lib/format";
import type { StationRisk } from "@/lib/types";
import { useStations } from "@/lib/queries";
import { useWatchlist } from "@/state/WatchlistProvider";
import { BandChip } from "@/components/ui/BandChip";
import { Stagger, StaggerItem } from "@/components/ui/MotionPrimitives";

/** Personal pinned stations, resolved against the currently selected outlook. */
export function MyStations({ rows }: { rows: StationRisk[] }) {
  const { ids, clear } = useWatchlist();
  const stations = useStations();
  const navigate = useNavigate();

  const items = useMemo(() => {
    const byStation = new Map(rows.map((row) => [row.stationId, row]));
    return ids.map((id) => {
      const row = byStation.get(id);
      const station = row?.station ?? stations.data?.find((s) => s.id === id);
      return station ? { id, station, row } : null;
    }).filter((item): item is NonNullable<typeof item> => item !== null);
  }, [ids, rows, stations.data]);

  if (!ids.length) return null;

  return (
    <section className="my-stations" aria-label="My stations">
      <div className="my-stations__head">
        <div className="my-stations__title"><BookmarkCheck size={16} className="accent" /><div><div className="micro">Personal watchlist · saved in this browser</div><h2>My stations</h2></div></div>
        <button type="button" className="my-stations__clear" onClick={clear}><X size={12} /> Clear all</button>
      </div>
      <Stagger className="my-stations__grid" step={0.04}>
        {items.map(({ id, station, row }) => (
          <StaggerItem key={id}>
            <button type="button" className="my-station-card" onClick={() => navigate(`/stations/${id}`)} style={{ "--pin-color": BAND_META[row?.band ?? "unknown"].color } as React.CSSProperties}>
              <div className="my-station-card__top"><span className="my-station-card__dot" /><span className="micro">{station.district}</span><ArrowUpRight size={13} /></div>
              <strong>{station.name}</strong>
              <div className="my-station-card__foot">
                {row ? <><span className="num" style={{ color: BAND_META[row.band].color }}>{pctPoints(row.probability, 1)}%</span><BandChip band={row.band} /></> : <span className="micro">Not reporting on this date</span>}
              </div>
            </button>
          </StaggerItem>
        ))}
      </Stagger>
      <p className="my-stations__hint">Pin any station from the map, directory, or detail page to keep it here.</p>
    </section>
  );
}
