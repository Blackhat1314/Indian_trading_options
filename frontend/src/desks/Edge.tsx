/* EDGE desk — the outcome ledger: what the price did after every idea the system showed (the 09:30 picks and each
 * Ideas scan), against a CONTROL entered at a random later minute of the same session on the same stock and side.
 * An idea earns trust only by beating that control, net of costs, consistently — and the decay verdict says whether
 * it still does. Data: GET /api/edge (td.analytics.ledger), polled. */
import { useEffect, useMemo, useState } from "react";
import { Empty, Kpi, Panel, Seg, Spark } from "../components/ui";
import { api } from "../lib/api";
import { cls, fx, px, signed, timeIST } from "../lib/format";
import { useLive } from "../lib/store";
import type { EdgeKind, EdgeSnap, EdgeStats, LedgerSignal, Verdict } from "../lib/types";
import "./edge.css";

const VCLS: Record<Verdict, string> = {
  holding: "up", weakening: "warn", fading: "down", "no edge": "down", unclear: "", collecting: "muted-chip",
};

const sp = (v: number | null | undefined, d = 2) => (v === null || v === undefined ? "—" : `${signed(v, d)}%`);

function VerdictChip({ v, text }: { v: Verdict; text?: string }) {
  return <span className={`chip verdict ${VCLS[v]}`} title={text}>{v.toUpperCase()}</span>;
}

function EdgeCell({ s }: { s: EdgeStats }) {
  if (s.edge === null) return <span className="muted">—</span>;
  return (
    <span title={s.se ? `${signed(s.edge, 3)}% ± ${fx(s.se, 3)} (t ${fx(s.t, 1)}, ${s.pair_days} days)` : "one day: no error yet"}>
      <span className={cls(s.edge, 0.005)}>{sp(s.edge, 2)}</span>
      {s.se ? <small className="muted"> ±{fx(s.se, 2)}</small> : null}
    </span>
  );
}

/** Weekly edge bars: above the line = beat random timing that week; hollow = under 30 ideas. */
function WeeklyBars({ k, height = 110 }: { k: EdgeKind; height?: number }) {
  const w = k.weekly.filter((x) => x.edge !== null);
  if (!w.length) return <Empty>No finished weeks yet.</Empty>;
  const max = Math.max(0.2, ...w.map((x) => Math.abs(x.edge as number)));
  const bw = Math.max(6, Math.min(26, Math.floor(560 / w.length) - 3));
  const width = w.length * (bw + 3) + 40;
  const mid = height / 2;
  const recentFrom = w.length - 4;
  return (
    <svg className="weekly" width="100%" viewBox={`0 0 ${width} ${height + 18}`} role="img"
      aria-label={`Weekly edge over random timing for ${k.name}`}>
      <line x1="34" x2={width} y1={mid} y2={mid} className="axis" />
      <text x="30" y={10} className="lbl" textAnchor="end">+{fx(max, 2)}%</text>
      <text x="30" y={height - 2} className="lbl" textAnchor="end">−{fx(max, 2)}%</text>
      {w.map((x, i) => {
        const v = x.edge as number;
        const h = (Math.abs(v) / max) * (mid - 6);
        const xx = 40 + i * (bw + 3);
        return (
          <g key={x.week}>
            {i >= recentFrom && <rect x={xx - 1.5} y={0} width={bw + 3} height={height} className="recent" />}
            <rect x={xx} y={v >= 0 ? mid - h : mid} width={bw} height={Math.max(1, h)}
              className={`${v >= 0 ? "pos" : "neg"} ${x.n < 30 ? "thin" : ""}`}>
              <title>{`Week of ${x.week}: edge ${signed(v, 3)}% · net to close ${sp(x.net_close)} · ${x.n} ideas over ${x.days} days`}</title>
            </rect>
            {(i === 0 || i === w.length - 1 || i % 4 === 0) && <text x={xx + bw / 2} y={height + 14} className="lbl" textAnchor="middle">{x.week.slice(5)}</text>}
          </g>
        );
      })}
    </svg>
  );
}

function BreakTable({ title, rows }: { title: string; rows: Record<string, EdgeStats> }) {
  const keys = Object.keys(rows);
  if (!keys.length) return null;
  return (
    <table className="tbl edge-break">
      <caption className="tiny muted">{title}</caption>
      <thead><tr><th className="l">Group</th><th>Ideas</th><th>Net to close</th><th>Random</th><th>Edge</th><th>Target first</th></tr></thead>
      <tbody>
        {keys.map((g) => {
          const s = rows[g];
          return (
            <tr key={g}>
              <td className="l">{g}</td><td>{s.n}</td>
              <td className={cls(s.net_close, 0.005)}>{sp(s.net_close)}</td>
              <td className={cls(s.ctl_net_close, 0.005)}>{sp(s.ctl_net_close)}</td>
              <td><EdgeCell s={s} /></td>
              <td>{s.t1 === null ? "—" : `${fx(s.t1, 0)}%`}</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

function Detail({ k, cost }: { k: EdgeKind; cost: number }) {
  const s = k.whole;
  const r = k.recent;
  return (
    <div className="edge-detail">
      <div className="edge-verdict">
        <VerdictChip v={k.verdict} />
        <span>{k.verdict_text}</span>
      </div>
      {k.note && <p className="tiny muted" style={{ margin: "2px 0 6px" }}>Note: {k.note}.</p>}
      <div className="kpis">
        <Kpi label="Ideas" value={s.n} sub={`${s.days} days`} />
        <Kpi label="Net to close" value={sp(s.net_close)} tone={cls(s.net_close, 0.005)} sub={`after ${fx(cost, 2)}% costs`} />
        <Kpi label="Random timing" value={sp(s.ctl_net_close)} tone={cls(s.ctl_net_close, 0.005)} sub="same stock & side" />
        <Kpi label="Edge" value={s.edge === null ? "—" : sp(s.edge)} tone={cls(s.edge, 0.005)}
          sub={s.se ? `± ${fx(s.se, 2)} · t ${fx(s.t, 1)}` : "needs 2+ days"} />
        <Kpi label="Last 4 weeks" value={r.edge === null ? "—" : sp(r.edge)} tone={cls(r.edge, 0.005)}
          sub={r.se ? `± ${fx(r.se, 2)} · ${r.pair_days} days` : `${r.pair_days} days`} />
        <Kpi label="Target / stop first" value={s.t1 === null ? "—" : `${fx(s.t1, 0)}% / ${fx(s.stop, 0)}%`} sub="the rest: neither by 15:30" />
        <Kpi label="An hour later" value={sp(s.net_60)} tone={cls(s.net_60, 0.005)} sub={`+15 min: ${sp(s.net_15)} · net, average`} />
        <Kpi label="Best / worst move" value={`${s.mfe === null ? "—" : signed(s.mfe, 1)} / ${sp(s.mae, 1)}`} sub="average, before the close" />
      </div>
      <div className="tiny muted" style={{ margin: "8px 0 2px" }}>EDGE OVER RANDOM TIMING, WEEK BY WEEK (shaded: the last 4 weeks · hollow: under 30 ideas)</div>
      <WeeklyBars k={k} />
      <div className="edge-breaks">
        <BreakTable title="By time of day" rows={k.by_time} />
        <BreakTable title="By tape order flow at the signal (is flow worth adding?)" rows={k.by_flow} />
      </div>
    </div>
  );
}

function Today({ signals, ideas, kind, minute }: { signals: LedgerSignal[]; ideas: EdgeSnap["ideas"]; kind: string; minute: number }) {
  const select = useLive((s) => s.select);
  const setDesk = useLive((s) => s.setDesk);
  const rows = useMemo(() => [...signals].filter((s) => !kind || s.kind === kind).sort((a, b) => b.ts - a.ts).slice(0, 400),
    [signals, kind]);
  if (!rows.length) return <Empty>{kind ? "This idea has not fired today." : "No ideas logged yet today — they are logged from 09:15 while the market is open."}</Empty>;
  return (
    <table className="tbl">
      <thead>
        <tr>
          <th className="l">Time</th><th className="l">Idea</th><th className="l">Symbol</th><th>Side</th><th>Entry</th>
          <th title="So far today, or at the close">Now</th><th>+15m</th><th>+60m</th><th title="Which reference level traded first">First</th>
          <th title="The control: same stock and side, entered at a random later minute">Random</th>
          <th title="Tape order flow at the signal: did buyers / sellers lean the idea's way?">Flow</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((s) => {
          const now = s.ret_close ?? s.last ?? null;
          return (
            <tr key={s.id} onClick={() => { select(s.symbol); setDesk("intraday"); }} title="Open on the INTRADAY desk">
              <td className="l mono">{timeIST(s.ts)}</td>
              <td className="l">{ideas[s.kind]?.name ?? s.kind}</td>
              <td className="sym">{s.symbol}<small>{s.sector}</small></td>
              <td className={s.side > 0 ? "up" : "down"}>{s.side > 0 ? "▲ long" : "▼ short"}</td>
              <td>{px(s.entry)}</td>
              <td className={cls(now, 0.005)}>{sp(now)}</td>
              <td className={cls(s.ret_15, 0.005)}>{s.m + 15 > minute && s.ret_15 === null ? <span className="muted">…</span> : sp(s.ret_15)}</td>
              <td className={cls(s.ret_60, 0.005)}>{s.m + 60 > minute && s.ret_60 === null ? <span className="muted">…</span> : sp(s.ret_60)}</td>
              <td>{s.first === "T1" ? <span className="chip up">TARGET</span> : s.first === "STOP" ? <span className="chip down">STOP</span> : <span className="muted">—</span>}</td>
              <td className={cls(s.ctl_close, 0.005)}>{s.ctl_close !== null && s.ctl_close !== undefined ? sp(s.ctl_close)
                : s.ctl_m !== null && s.ctl_m > minute ? <span className="muted" title="the control has not entered yet">later</span> : <span className="muted">—</span>}</td>
              <td>{s.flow === 1 ? <span className="up" title={`buy ${fx(s.buy_pct, 0)}%`}>agreed</span>
                : s.flow === -1 ? <span className="down" title={`buy ${fx(s.buy_pct, 0)}%`}>against</span>
                  : s.flow === 0 ? <span className="muted">balanced</span> : <span className="muted">—</span>}</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

export default function EdgeDesk() {
  const [d, setD] = useState<EdgeSnap | null>(null);
  const [err, setErr] = useState("");
  const [win, setWin] = useState<"whole" | "recent">("whole");
  const [sel, setSel] = useState("");
  const [todayAll, setTodayAll] = useState(true);
  useEffect(() => {
    let alive = true;
    const load = () => api<EdgeSnap>("/api/edge").then((x) => { if (alive) { setD(x); setErr(""); } })
      .catch((e) => alive && setErr(String(e?.message ?? e)));
    load();
    const id = window.setInterval(load, 15000);
    return () => { alive = false; window.clearInterval(id); };
  }, []);
  const rep = d?.report ?? null;
  const ids = useMemo(() => Object.keys(d?.ideas ?? {}), [d?.ideas]);
  const counts = useMemo(() => {
    const c: Record<string, number> = {};
    for (const s of d?.today?.signals ?? []) c[s.kind] = (c[s.kind] ?? 0) + 1;
    return c;
  }, [d?.today]);
  const selected = sel || ids[0] || "";
  const kind = rep?.kinds[selected];
  if (!d) return <div className="desk desk-edge"><Panel code="EDGE" title="Ideas vs random timing" area="table">{err ? <Empty>Could not load the ledger: {err}</Empty> : <Empty>Loading the outcome ledger…</Empty>}</Panel></div>;
  return (
    <div className="desk desk-edge">
      <Panel code="EDGE" title="Ideas vs random timing" area="table" id="edge"
        sub={rep ? `${rep.days} finished days${rep.first_day ? ` · ${rep.first_day} → ${rep.last_day}` : ""} · net of ${fx(rep.cost_pct, 2)}% costs · errors clustered by day${rep.sources.includes("backfill") ? " · includes history replay" : ""}`
          : "the first report appears after the first logged session closes"}
        actions={<Seg label="Window" value={win} onChange={setWin} options={[{ v: "whole", label: "WHOLE RECORD" }, { v: "recent", label: `LAST ${rep?.recent_weeks ?? 4} WEEKS` }]} />}
        foot={<span>Each idea is entered at its price when it first appears; the control enters the same stock and side at the open of a random later minute. <b>Edge</b> = idea − control, to the close. Verdicts compare the last 4 weeks with the whole record.</span>}>
        <table className="tbl edge-tbl">
          <thead>
            <tr>
              <th className="l">Idea</th><th className="l">Verdict</th><th>Ideas</th><th>Days</th><th>Net to close</th>
              <th title="The control: same stock and side at a random later minute">Random</th><th>Edge ± SE</th>
              <th title="The reference target traded before the stop">Target 1st</th><th>Stop 1st</th><th>+15m</th><th>+60m</th>
              <th title="Edge per week">Trend</th><th title="Logged today so far">Today</th>
            </tr>
          </thead>
          <tbody>
            {ids.map((id) => {
              const k = rep?.kinds[id];
              const s = k ? k[win] : null;
              const meta = d.ideas[id];
              const trend = (k?.weekly ?? []).map((w) => w.edge ?? 0);
              return (
                <tr key={id} className={id === selected ? "sel" : ""} onClick={() => setSel(id)} aria-selected={id === selected}>
                  <td className="l"><b>{meta.name}</b>{meta.group === "picks" ? <small className="muted"> pick</small> : null}</td>
                  <td className="l">{k ? <VerdictChip v={k.verdict} text={k.verdict_text} /> : <span className="chip muted-chip">COLLECTING</span>}</td>
                  <td>{s?.n ?? 0}</td><td>{s?.days ?? 0}</td>
                  <td className={cls(s?.net_close, 0.005)}>{sp(s?.net_close)}</td>
                  <td className={cls(s?.ctl_net_close, 0.005)}>{sp(s?.ctl_net_close)}</td>
                  <td>{s ? <EdgeCell s={s} /> : "—"}</td>
                  <td>{s?.t1 === null || s?.t1 === undefined ? "—" : `${fx(s.t1, 0)}%`}</td>
                  <td>{s?.stop === null || s?.stop === undefined ? "—" : `${fx(s.stop, 0)}%`}</td>
                  <td className={cls(s?.net_15, 0.005)}>{sp(s?.net_15)}</td>
                  <td className={cls(s?.net_60, 0.005)}>{sp(s?.net_60)}</td>
                  <td>{trend.length > 1 ? <Spark data={trend} width={70} height={18} /> : <span className="muted">—</span>}</td>
                  <td className="muted">{counts[id] ?? 0}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </Panel>
      <Panel code="WHY" title={kind ? d.ideas[selected]?.name ?? selected : "Idea"} area="detail" id="edge-detail" pad>
        {kind && rep ? <Detail k={kind} cost={rep.cost_pct} />
          : <Empty>No finished days yet. Every idea is being logged today; after 15:30 its outcome joins the report. For a head
            start on history, run <code>python research/ledger_backfill.py</code> (see the README).</Empty>}
      </Panel>
      <Panel code="LOG" title="Today's ideas" area="today" id="edge-today"
        sub={d.today ? `${d.today.signals.length} logged · ${d.today.day}` : "nothing logged yet today"}
        actions={<Seg label="Which ideas" value={todayAll ? "all" : "one"} onChange={(v) => setTodayAll(v === "all")}
          options={[{ v: "all", label: "ALL" }, { v: "one", label: "SELECTED IDEA" }]} />}>
        <Today signals={d.today?.signals ?? []} ideas={d.ideas} kind={todayAll ? "" : selected} minute={d.today?.minute ?? 0} />
      </Panel>
    </div>
  );
}
