import { motion, useReducedMotion } from "motion/react";
import { Bookmark, BookmarkCheck } from "lucide-react";
import { useWatchlist } from "@/state/WatchlistProvider";
import { SNAP_SPRING } from "@/lib/motion";

/** Tactile pin/unpin control for the personal station watchlist. */
export function PinButton({
  stationId,
  label,
  compact = false,
}: {
  stationId: number;
  label: string;
  compact?: boolean;
}) {
  const { isPinned, toggle } = useWatchlist();
  const active = isPinned(stationId);
  const reduce = useReducedMotion();
  return (
    <motion.button
      type="button"
      className={`pin-btn ${active ? "is-pinned" : ""} ${compact ? "pin-btn--compact" : ""}`}
      onClick={(e) => { e.stopPropagation(); toggle(stationId); }}
      aria-pressed={active}
      aria-label={active ? `Remove ${label} from My stations` : `Pin ${label} to My stations`}
      title={active ? "Remove from My stations" : "Pin to My stations"}
      whileTap={reduce ? undefined : { scale: 0.86 }}
      transition={SNAP_SPRING}
    >
      {active ? <BookmarkCheck size={compact ? 13 : 15} /> : <Bookmark size={compact ? 13 : 15} />}
      {!compact && <span>{active ? "Pinned" : "Pin station"}</span>}
    </motion.button>
  );
}
