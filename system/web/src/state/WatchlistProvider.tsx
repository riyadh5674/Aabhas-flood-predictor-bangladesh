import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";

const STORAGE_KEY = "aabhas.watchlist";
const MAX_STATIONS = 12;

interface WatchlistValue {
  ids: number[];
  isPinned: (id: number) => boolean;
  toggle: (id: number) => void;
  clear: () => void;
}

const WatchlistContext = createContext<WatchlistValue | null>(null);

function readStored(): number[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter((id): id is number => typeof id === "number" && Number.isInteger(id) && id > 0)
      .slice(0, MAX_STATIONS);
  } catch {
    return [];
  }
}

/**
 * Personal station watchlist stored only in the visitor's browser.
 * No accounts, no telemetry, no server state.
 */
export function WatchlistProvider({ children }: { children: React.ReactNode }) {
  const [ids, setIds] = useState<number[]>(readStored);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(ids));
    } catch {
      /* storage may be unavailable */
    }
  }, [ids]);

  const isPinned = useCallback((id: number) => ids.includes(id), [ids]);
  const toggle = useCallback((id: number) => {
    setIds((current) => {
      if (current.includes(id)) return current.filter((item) => item !== id);
      return [...current, id].slice(-MAX_STATIONS);
    });
  }, []);
  const clear = useCallback(() => setIds([]), []);

  const value = useMemo<WatchlistValue>(
    () => ({ ids, isPinned, toggle, clear }),
    [ids, isPinned, toggle, clear],
  );

  return <WatchlistContext.Provider value={value}>{children}</WatchlistContext.Provider>;
}

export function useWatchlist(): WatchlistValue {
  const ctx = useContext(WatchlistContext);
  if (!ctx) throw new Error("useWatchlist must be used inside WatchlistProvider");
  return ctx;
}
