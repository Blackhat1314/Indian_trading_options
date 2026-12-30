/* Today's order flow for one stock, from the tape (GET /api/tape/{symbol}): bought vs sold volume, buy share, CVD and
 * the volume-at-price ladder with its point of control and 70% value area. An estimate (tick rule on Dhan's quote
 * snapshots) and not a tested signal — the EDGE desk measures whether it helps. */
import { useEffect, useState } from "react";
import { api } from "../lib/api";
import { compact, fx, px, timeIST } from "../lib/format";
import type { TapeSnap } from "../lib/types";
import { Empty, Spark } from "./ui";

export function useTape(symbol: string, every = 5000): TapeSnap | null {
  const [t, setT] = useState<TapeSnap | null>(null);
  useEffect(() => {
    if (!symbol) return;
    let alive = true;
    setT(null);
    const load = () => api<TapeSnap>(`/api/tape/${encodeURIComponent(symbol)}`).then((x) => alive && setT(x)).catch(() => {});
    load();
    const id = window.setInterval(load, every);
    return () => {
      alive = false;
      window.clearInterval(id);
    };
  }, [symbol, every]);
  return t;
}

export function TapeLadder({ symbol, rows = 28 }: { symbol: string; rows?: number }) {
  const t = useTape(symbol);
  if (!t) return <Empty>Loading the tape…</Empty>;
  const s = t.summary;
  if (!s || !t.profile.length) return <Empty>No classified trades yet today for {symbol}.</Empty>;
  // the ladder around the busiest prices: keep the `rows` levels nearest the point of control
  let prof = t.profile;
  if (prof.length > rows && s.poc !== null) {
    const i = prof.findIndex((r) => Math.abs(r[0] - (s.poc as number)) < 1e-6);
    const from = Math.max(0, Math.min(prof.length - rows, i - Math.floor(rows / 2)));
    prof = prof.slice(from, from + rows);
  }
  const max = Math.max(1, ...prof.map((r) => r[1] + r[2] + r[3]));
  const bp = s.buy_pct;
  return (
    <div className="tape">
      <div className="tape-head">
        <span title="Share of the classified volume that was bought (traded on an uptick)">
          BUY <b className={bp === null ? "muted" : bp >= 55 ? "up" : bp <= 45 ? "down" : ""}>{bp === null ? "—" : `${fx(bp, 0)}%`}</b>
        </span>
        <span title="Cumulative volume delta: bought minus sold shares">CVD <b className={s.cvd >= 0 ? "up" : "down"}>{s.cvd >= 0 ? "+" : "−"}{compact(Math.abs(s.cvd))}</b></span>
        <span title="Share of today's volume this estimate covers (the rest traded before the feed saw it, or on an unknown side)">cov {fx(s.cov, 0)}%</span>
        {t.cvd.length > 2 && <Spark data={t.cvd.map((c) => c[1])} width={64} height={16} />}
      </div>
      <div className="tape-rows" role="table" aria-label={`Volume at price for ${symbol}`}>
        {prof.map(([p, b, sd, u]) => {
          const tot = b + sd + u;
          const inVa = s.val !== null && s.vah !== null && p >= s.val - 1e-6 && p <= s.vah + 1e-6;
          const poc = s.poc !== null && Math.abs(p - s.poc) < 1e-6;
          return (
            <div key={p} role="row" className={`tape-row ${inVa ? "va" : ""} ${poc ? "poc" : ""}`}
              title={`₹${px(p)} · ${compact(tot)} traded · bought ${compact(b)} · sold ${compact(sd)}${u ? ` · unknown ${compact(u)}` : ""}${poc ? " · point of control (busiest price)" : ""}`}>
              <span className="tape-px">{px(p)}</span>
              <span className="tape-bar" style={{ width: `${(tot / max) * 100}%` }}>
                <i className="b" style={{ width: `${tot ? (b / tot) * 100 : 0}%` }} />
                <i className="s" style={{ width: `${tot ? (sd / tot) * 100 : 0}%` }} />
              </span>
              {poc && <span className="tape-tag">POC</span>}
            </div>
          );
        })}
      </div>
      <div className="tape-foot tiny muted">
        Estimate from the tick rule on Dhan's quote snapshots{t.since ? ` since ${timeIST(t.since)}` : ""} · green bought · red sold ·
        bright rows = 70% value area · not a tested signal
      </div>
    </div>
  );
}
