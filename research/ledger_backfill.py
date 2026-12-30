#!/usr/bin/env python3
"""Replay history into the outcome ledger, so the EDGE desk has months of evidence from day one.

For every past day with 1-minute bars in the lake, minute by minute, it rebuilds what the live analytics would have
seen (the same pre-open context as research/evaluate_intraday.py: ATR, beta, ADV and the 14-session volume curve, all
from data before that day), runs the live ranker (td.analytics.intraday.rank) and the live idea rules
(td.analytics.ledger.scan_sides), logs each idea the first time it fires, the 09:30 TOP5 picks at the lock, and then
scores every idea on the rest of the day with the live outcome code — random-timing control included. The day files
go to DATA_DIR/ledger/ marked "backfill"; the analytics worker folds them into the report.

What history cannot replay, and so is missing from these days:
  * "In the news" and the futures ideas ("bets on a rise / fall"): the lake has no headlines or OI history
  * the OI, news and order-book factors of the TOP5 ranker (zero here, as in evaluate_intraday)
  * tape order flow (no tick history): every replayed idea has "no flow reading"
  * the 09:30 neural picks
Live ideas are detected every second, replayed ones at each minute's close, so live entries can be a little earlier.

A day that already has a live ledger file is never touched. Re-running replaces earlier replayed days.

  python research/ledger_backfill.py                       # last 120 days of the lake from .env
  python research/ledger_backfill.py --days 250 --lake data/lake/dhan
  docker compose run --rm tools python /app/research/ledger_backfill.py --days 120
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_intraday import context_for, load_symbol  # noqa: E402

from td.analytics import intraday  # noqa: E402
from td.analytics import ledger as lg  # noqa: E402
from td.analytics.state import SESSION, InstState  # noqa: E402
from td.config import settings  # noqa: E402
from td.lake import Lake  # noqa: E402
from td.timeutil import IST, parse_hms  # noqa: E402
from td.universe_data import FNO_STOCKS  # noqa: E402

TARGET_ATR, STOP_ATR = 1.0, 0.6          # the live pick's target / stop (td.services.analytics)


def day_arrays(x, day):
    """(375, 5) OHLCV for one stock and day, NaN where a minute has no bar; None without enough bars."""
    if day not in x.m_days:
        return None
    mins, arr = x.m_days[day]
    if len(mins) < SESSION * 0.6:
        return None
    a = np.full((SESSION, 5), np.nan)
    a[mins] = arr
    return a


def pick_view(r: dict, side: str) -> dict:
    """The live pick's entry / stop / target (Engine._pick_view)."""
    atr = r["atr"] or r["ltp"] * 0.02
    entry = r["ltp"]
    if side == "long":
        cap = entry - STOP_ATR * atr
        inval = max(r["orl"], cap) if r["orl"] and r["orl"] < entry else cap
        tgt = entry + TARGET_ATR * atr
    else:
        cap = entry + STOP_ATR * atr
        inval = min(r["orh"], cap) if r["orh"] and r["orh"] > entry else cap
        tgt = entry - TARGET_ATR * atr
    return {"symbol": r["symbol"], "sector": r["sector"], "entry": entry, "invalidation": round(inval, 2),
            "target": round(tgt, 2), "rvol": r["rvol"], "chg": r["chg"]}


def replay_day(day, data, ref, cfg, lock_m: int, or_m: int, led: lg.Ledger) -> int:
    syms, states, arrs = [], [], []
    for x in data:
        ctx = context_for(x, day, ref)
        if ctx is None or not ctx.pdc:
            continue
        a = day_arrays(x, day)
        if a is None:
            continue
        first = np.flatnonzero(np.isfinite(a[:, 3]))
        if not len(first) or abs(a[first[0], 0] / ctx.pdc - 1) > 0.25:     # a split / bonus the bars don't adjust
            continue
        st = InstState(len(states) + 1, "NSE_EQ", x.symbol, "EQ", x.symbol, x.sector)
        st.ctx, st.pc = ctx, ctx.pdc
        syms.append(x.symbol)
        states.append(st)
        arrs.append(a)
    if len(states) < 20:
        return 0
    A = np.stack(arrs)                                    # (n, 375, 5)
    close = A[:, :, 3]
    vol = np.nan_to_num(A[:, :, 4])
    typ = np.nan_to_num((A[:, :, 1] + A[:, :, 2] + A[:, :, 3]) / 3)
    cumv, cumpv = np.cumsum(vol, 1), np.cumsum(typ * vol, 1)
    hi = np.fmax.accumulate(np.where(np.isfinite(A[:, :, 1]), A[:, :, 1], -np.inf), axis=1)
    lo = np.fmin.accumulate(np.where(np.isfinite(A[:, :, 2]), A[:, :, 2], np.inf), axis=1)
    ltp = close.copy()
    for k in range(1, SESSION):                            # last traded price: carry a quiet minute forward
        miss = ~np.isfinite(ltp[:, k])
        ltp[miss, k] = ltp[miss, k - 1]
    opens = np.array([a[np.flatnonzero(np.isfinite(a[:, 0]))[0], 0] for a in arrs])
    orw = slice(0, or_m)
    orh = np.nanmax(A[:, orw, 1], axis=1)
    orl = np.nanmin(A[:, orw, 2], axis=1)
    nref = day_arrays(ref, day) if ref is not None else None
    rctx = context_for(ref, day, None) if ref is not None else None
    nifty = None
    if nref is not None and rctx is not None and rctx.pdc:
        nc = nref[:, 3].copy()
        for k in range(1, SESSION):
            if not np.isfinite(nc[k]):
                nc[k] = nc[k - 1]
        nifty = (nc / rctx.pdc - 1) * 100
    led.signals, led.seen = [], set()
    clock0 = datetime.combine(day.astype(object), parse_hms("09:15:00"), tzinfo=IST).timestamp()
    for m in range(SESSION):
        live = np.isfinite(ltp[:, m])
        for i, st in enumerate(states):
            if not live[i]:
                st.ltp = 0.0
                continue
            st.ltp = float(ltp[i, m])
            st.open = float(opens[i])
            st.high, st.low = float(hi[i, m]), float(lo[i, m])
            st.vol = int(cumv[i, m])
            st.atp = float(cumpv[i, m] / cumv[i, m]) if cumv[i, m] > 0 else st.ltp
            if m >= or_m:
                st.orh, st.orl = float(orh[i]), float(orl[i])
            else:
                st.orh, st.orl = st.high, st.low
        minute = m + 1.0                                   # the close of bar m
        nchg = float(nifty[m]) if nifty is not None and np.isfinite(nifty[m]) else 0.0
        rows = intraday.rank([s for s, ok in zip(states, live) if ok], {}, nchg, minute, {}, cfg, or_m)
        clock = clock0 + minute * 60
        if minute == lock_m:
            for side in ("long", "short"):
                led.add_picks("top5", [pick_view(r, side) for r in intraday.pick(rows, cfg, side)], side, clock,
                              minute, {})
        led.detect(rows, minute, clock, {}, or_m)
    bars = {sym: {k: list(arr[k]) for k in range(SESSION) if np.isfinite(arr[k, 3])} for sym, arr in zip(syms, arrs)}
    led.update(bars, float(SESSION), closed=True)
    led.dirty = True
    led.save()
    return len(led.signals)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lake", type=Path, default=None, help="lake root (default: from .env DATA_SOURCE)")
    ap.add_argument("--days", type=int, default=120, help="most recent N days with 1-minute data")
    ap.add_argument("--out", type=Path, default=Path(settings.data_dir) / "ledger", help="ledger folder")
    ap.add_argument("--weights", type=Path, default=Path(settings.data_dir) / "config" / "ranker_weights.json")
    a = ap.parse_args()

    lake = Lake(a.lake) if a.lake else Lake()
    t0 = time.time()
    syms_1m = set(lake.symbols("1m"))
    universe = [s for s, *_ in FNO_STOCKS if s in syms_1m]
    if not universe:
        print(f"No 1-minute data in {lake.root}. Run: python backfill/backfill.py run --intervals D,1 --years 1")
        return 1
    rows_needed = (a.days + 20) * SESSION
    ref = load_symbol(lake, "NIFTY", rows_needed)
    data = [x for x in (load_symbol(lake, s, rows_needed) for s in universe) if x]
    days = sorted({d for x in data for d in x.m_days})[-a.days:]
    weights = dict(intraday.DEFAULT_WEIGHTS)
    if a.weights.exists():
        try:
            weights.update({k: float(v) for k, v in json.loads(a.weights.read_text()).items() if k in weights})
        except (ValueError, OSError):
            pass
    cfg = intraday.RankConfig(weights=weights, top_n=settings.top_n, min_turnover_cr=settings.min_turnover_cr)
    lock = parse_hms(settings.lock_time)
    lock_m = (lock.hour * 60 + lock.minute) - (9 * 60 + 15)
    print(f"lake {lake.root} · {len(data)} stocks · {len(days)} days "
          f"{days[0] if days else ''} → {days[-1] if days else ''} · into {a.out}  (loaded in {time.time() - t0:.1f}s)")
    led = lg.Ledger(a.out, src="backfill")
    done = skipped = total = 0
    for day in days:
        iso = str(day)
        existing = lg.load_day(a.out, iso)
        if any(s.get("src", "live") == "live" for s in existing):
            skipped += 1
            continue
        led.day = iso
        t1 = time.time()
        n = replay_day(day, data, ref, cfg, lock_m, settings.or_minutes, led)
        if n:
            done += 1
            total += n
            print(f"  {iso}  {n:4d} ideas  ({time.time() - t1:.1f}s)")
    print(f"\nreplayed {done} days, {total} ideas; {skipped} days kept (they have live files)  ({time.time() - t0:.0f}s)")
    if not done:
        return 0
    end = days[-1].astype(object)
    rep = lg.report(lg.load_history(a.out, end, days=400, include_end=True), end)
    print(f"\n{'idea':26s} {'verdict':11s} {'ideas':>6s} {'days':>5s} {'net→close':>10s} {'random':>8s} {'edge ± se':>16s}")
    for k, v in rep["kinds"].items():
        w = v["whole"]
        if not w["n"]:
            continue
        f = (lambda x: "—" if x is None else f"{x:+.3f}%")
        se = f" ± {w['se']:.3f}" if w["se"] else ""
        print(f"{v['name']:26s} {v['verdict']:11s} {w['n']:6d} {w['days']:5d} {f(w['net_close']):>10s} "
              f"{f(w['ctl_net_close']):>8s} {f(w['edge']) + se:>16s}")
    print("\nThe analytics worker picks these up within 15 minutes (or on restart): EDGE desk (Alt+E).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
