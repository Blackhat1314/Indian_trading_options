/* Exchange-feed health for the header badges (Pro and Basic). The analytics worker flags STALLED (no packet for 30 s,
 * or almost no stock traded in the last minute); live mode also treats a market clock that stops moving during the
 * session as a stall — that is the ingestor or analytics itself having stopped, which no packet can report. */
import { useEffect, useState } from "react";
import { useLive } from "./store";

export interface FeedView {
  stalled: boolean;
  label: string;          // "STALLED 42s"
  title: string;          // the reason, for the tooltip / screen readers
  active?: number;        // stocks that traded in the last minute
  of?: number;
  quiet?: number;         // stocks with no trade for 2+ minutes
}

export function dur(s: number): string {
  s = Math.max(0, Math.round(s));
  if (s < 90) return `${s}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, "0")}s`;
  return `${Math.floor(s / 3600)}h ${String(Math.floor((s % 3600) / 60)).padStart(2, "0")}m`;
}

export function useFeedView(): FeedView {
  const clock = useLive((s) => s.clock);
  const [now, setNow] = useState(Date.now() / 1000);
  useEffect(() => {
    const id = window.setInterval(() => setNow(Date.now() / 1000), 1000);
    return () => window.clearInterval(id);
  }, []);
  const f = clock?.feed;
  const lag = clock && clock.source !== "sim" && clock.phase === "OPEN" ? now - clock.ts : 0;
  const base = { active: f?.active, of: f?.of, quiet: f?.quiet };
  if (clock && lag > 45) {
    return {
      ...base, stalled: true, label: `STALLED ${dur(lag)}`,
      title: `The market clock has not moved for ${dur(lag)} during market hours: the data service has stopped or `
        + "cannot reach the exchange. Prices on screen are the last ones received.",
    };
  }
  if (clock && f?.state === "stalled") {
    const since = f.since ? clock.ts - f.since : f.age ?? 0;
    return {
      ...base, stalled: true, label: `STALLED ${dur(since)}`,
      title: `Exchange feed stalled: ${f.reason ?? "no market data"}. Prices on screen are the last ones received; `
        + `the connection is retried automatically${f.silent_reconnects ? ` (${f.silent_reconnects} silent-feed reconnects today)` : ""}.`
        + (f.note ? ` Last error: ${f.note}` : ""),
    };
  }
  return { ...base, stalled: false, label: "FEED OK", title: "" };
}
