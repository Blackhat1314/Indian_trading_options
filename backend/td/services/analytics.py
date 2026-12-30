"""ANALYTICS WORKER — turns the tick stream into desk views.

Consumes td:ticks / td:news / td:events and publishes (SET td:snap:<topic> + PUBLISH td:pub:<topic>):
  clock     market time & phase
  market    indices, breadth, sector heatmap, movers
  rank      live intraday factor ranking (every F&O stock)
  top       09:30 locked top-N long/short picks + live tracking (provisional before lock), and the 09:30 neural
            model's picks next to them when a trained model with a measured edge is installed (td.neural.live)
  fno       futures OI build-up board (LB / SB / SC / LU)
  chain:<X> option-chain analytics (PCR, max pain, GEX, walls, IV, skew)
  swing     swing scanner + historical setup statistics
  news      classified headline feed with catalyst scores
  quotes    compact last-price map for every instrument
  scorecard daily accuracy record of the locked picks (the system's own receipts)
  edge      the outcome ledger (td.analytics.ledger): what the price did after every idea — the picks and each Ideas
            scan — against a random-timing control, with a decay verdict per idea (Redis td:edge:*, served by
            GET /api/edge; the day files are in DATA_DIR/ledger)
The clock topic also carries feed health: STALLED when no packet arrived for STALL_S seconds or when almost no stock
traded in the last minute, and how many stocks have not traded for QUIET_S seconds.
Run:  python -m td.services.analytics
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .. import bus
from ..config import settings
from ..dhan.instruments import Universe
from ..lake import Lake
from ..holidays import holiday_name
from ..timeutil import IST, MARKET_CLOSE, MARKET_OPEN, at, from_epoch, minute_of_session, parse_hms, phase
from ..universe_data import SECTOR_OF
from ..analytics import alerts as alerts_mod
from ..analytics import intraday, market, optmath, swing
from ..analytics import ledger as ledger_mod
from ..analytics.tape import Tape
from ..analytics.context import load_context
from ..analytics.news import NewsEngine
from ..analytics.state import InstState, safe
from ..neural.live import LiveIntraday, overnight_news

log = logging.getLogger("td.analytics")
LOCK_GRACE_S = 600      # picks may lock up to 10 minutes after LOCK_TIME (e.g. a slow start), never later
NO_TRADING_FRACTION = 0.2   # fewer stocks than this moved → nothing traded (closure or dead feed): no lock, no card
TARGET_ATR = 1.0        # pick target, in 14-day ATRs from the entry
STOP_ATR = 0.6          # the stop (opening-range low/high) is never further than this
STALL_S = 30.0          # no packet at all for this long while NSE is open: the feed is STALLED
QUIET_S = 120.0         # a stock that has not traded for this long gets a NO TRADE badge
BREADTH_DEAD = 0.10     # fewer than this share of the priced stocks traded in the last minute: STALLED too
KEY_EDGE_REPORT = "td:edge:report"
KEY_EDGE_TODAY = "td:edge:today"
EDGE_EVERY_S = 900      # recompute the edge report this often during the day (and after the close)
LEDGER_EVERY_S = 15     # follow the logged ideas' outcomes this often


def dt_time(dt):
    return dt.timetz().replace(tzinfo=None)


def _hm(minute: int) -> str:
    """Session minute (0 = 09:15) → 'HH:MM' IST."""
    t = 9 * 60 + 15 + int(minute)
    return f"{t // 60:02d}:{t % 60:02d}"


class Engine:
    def __init__(self, r):
        self.r = r
        self.lake = Lake()
        self.states: dict[int, InstState] = {}
        self.eqs: list[InstState] = []
        self.futs_by_symbol: dict[str, InstState] = {}
        self.eq_by_symbol: dict[str, InstState] = {}
        self.idx: dict[str, InstState] = {}
        self.universe: Universe | None = None
        self.clock = time.time()
        self.day = None
        self.cfg = intraday.RankConfig(min_turnover_cr=settings.min_turnover_cr, top_n=settings.top_n)
        self._load_weights()
        self.news = NewsEngine(SECTOR_OF)
        self.alerts = alerts_mod.AlertEngine()
        self.rows: list[dict] = []
        self.top: dict = {"locked": False}
        self.scorecard_done = False
        self.swing_rows: list[dict] = []
        self.swing_stats: dict = {}
        self.daily: dict[str, pd.DataFrame] = {}
        self.chain_cache: dict[str, dict] = {}
        self.last_bars_push = 0.0
        self.new_news_symbols: set[str] = set()
        self.ticks_seen = 0
        self.lock_t = parse_hms(settings.lock_time)
        self.nn = LiveIntraday()
        self.futs2_by_symbol: dict[str, InstState] = {}
        self.last_packet_clock = 0.0          # market time of the last batch that carried packets
        self.ingestor_feed: dict = {}         # the ingestor's websocket stats (silent reconnects, last error)
        self.feed: dict = {"state": "idle"}
        self.stall_from = 0.0
        self.stalled_s = 0.0                  # seconds the feed was stalled today (written on the scorecard)
        self._stall_t = 0.0
        self.tapes: dict[str, dict] = {}      # symbol -> Tape.summary, refreshed with the ranking
        self.ledger = ledger_mod.Ledger(Path(settings.data_dir) / "ledger")
        self._ledger_t = 0.0
        self._ledger_busy = False
        self._ledger_saved = 0.0
        self._ledger_final = ""
        self._edge_t = 0.0
        self._edge_busy = False

    def _load_weights(self):
        p = Path(settings.data_dir) / "config" / "ranker_weights.json"
        if p.exists():
            try:
                w = json.loads(p.read_text())
                self.cfg.weights.update({k: float(v) for k, v in w.items() if k in self.cfg.weights})
                log.info("ranker weights loaded from %s", p)
            except Exception:
                log.exception("bad ranker weights file")

    # ------------------------------------------------------------------ setup
    async def setup(self):
        raw = None
        for _ in range(120):
            raw = await self.r.get(bus.KEY_UNIVERSE)
            if raw:
                break
            log.info("waiting for ingestor to publish the universe ...")
            await asyncio.sleep(1)
        if not raw:
            raise RuntimeError("universe not available — is the ingestor running?")
        self.universe = Universe.from_json(bus.loads(raw))
        for i in self.universe.instruments:
            # keyed by the unique instrument key: Dhan ids repeat across segments (IDX_I 13 = NIFTY, NSE_EQ 13 = ABB)
            s = InstState(i.key, i.seg, i.symbol, i.kind, i.underlying, i.sector, i.lot)
            self.states[i.key] = s
            if i.kind == "EQ":
                self.eqs.append(s)
                self.eq_by_symbol[i.symbol] = s
            elif i.kind == "FUT":
                self.futs_by_symbol[i.underlying] = s
            elif i.kind == "FUT2":
                self.futs2_by_symbol[i.underlying] = s
            elif i.kind == "IDX":
                self.idx[i.symbol] = s
        for und, f2 in self.futs2_by_symbol.items():      # OI build-up reads near + next month (rollover week)
            if und in self.futs_by_symbol:
                self.futs_by_symbol[und].nxt = f2
        log.info("engine: %d eq, %d fut (+%d next-month), %d idx", len(self.eqs), len(self.futs_by_symbol),
                 len(self.futs2_by_symbol), len(self.idx))

    async def _apply_history(self, day) -> int:
        """Load pre-open context (ATR, beta, RVOL curve, daily bars) from the lake. Returns #series with data."""
        syms = [s.symbol for s in self.eqs] + list(self.idx)
        ctx, daily = await asyncio.to_thread(load_context, self.lake, syms, day)
        for s in self.eqs:
            if s.symbol in ctx:
                s.ctx = ctx[s.symbol]
        for name, s in self.idx.items():
            if name in ctx:
                s.ctx = ctx[name]
        self.daily = daily
        return sum(1 for d in daily.values() if d is not None and len(d))

    async def _wait_for_lake(self, day):
        """Lake empty (first sim run still generating it, or backfill not run yet): retry until it appears."""
        while self.day == day:
            await asyncio.sleep(15)
            n = await self._apply_history(day)
            if n:
                for s in list(self.eqs) + list(self.idx.values()):
                    if not s.pc and s.ctx.pdc:
                        s.pc = s.ctx.pdc
                log.info("history now available: %d daily series — context reloaded", n)
                await self.refresh_swing(initial=True)
                return

    async def load_day_context(self, day):
        self.day = day
        n_hist = await self._apply_history(day)
        if not n_hist:
            log.warning("no history in %s yet — RVOL/ATR/swing need it; the ingestor's auto-history "
                        "(AUTO_HISTORY) or backfill/backfill.py fills it — checking every 15 s", self.lake.root)
            asyncio.create_task(self._wait_for_lake(day))
        # previous close / previous OI: from the feed's prev-close packets, else the lake
        prev = await self.r.hgetall(bus.KEY_PREV)
        for k, v in prev.items():
            st = self.states.get(int(k))
            if st:
                pc, poi = bus.loads(v)
                st.pc = pc or st.pc
                st.poi = poi or st.poi
        for s in list(self.eqs) + list(self.idx.values()):
            if not s.pc and s.ctx.pdc:
                s.pc = s.ctx.pdc
        # restore today's lock if analytics restarted after 09:30
        raw = await self.r.get(bus.k_top(day.isoformat()))
        if raw:
            self.top = bus.loads(raw)
            for sid, px in (self.top.get("lock_px") or {}).items():
                st = self.states.get(int(sid))
                if st:
                    st.lock_px = px
                    st.max_since_lock = st.min_since_lock = px
        self.scorecard_done = bool(await self.r.get(f"td:scorecard:done:{day.isoformat()}"))
        # restore today's minute bars (analytics restart mid-session)
        pipe = self.r.pipeline(transaction=False)
        for s in self.eqs:
            pipe.get(bus.k_bars(s.sid))
        for s, raw in zip(self.eqs, await pipe.execute()):
            if raw:
                d = bus.loads(raw)
                if d.get("day") == day.isoformat():
                    s.bars = {int(b[0]): list(b[1:]) for b in d.get("bars", [])}
                    # rebuild opening range and since-lock extremes from the restored bars
                    orb = [b for m, b in s.bars.items() if m < settings.or_minutes]
                    if orb:
                        s.orh = max(b[1] for b in orb)
                        s.orl = min(b[2] for b in orb)
                    if s.lock_px:
                        lock_m = minute_of_session(at(day, parse_hms(settings.lock_time)))
                        after = [b for m, b in s.bars.items() if m >= lock_m]
                        if after:
                            s.max_since_lock = max(s.lock_px, *(b[1] for b in after))
                            s.min_since_lock = min(s.lock_px, *(b[2] for b in after))
        await self._merge_seed_bars(day)
        # today's tape order flow (analytics restart mid-session)
        pipe = self.r.pipeline(transaction=False)
        for s in self.eqs:
            pipe.get(k_flow(s.sid))
        for s, raw in zip(self.eqs, await pipe.execute()):
            d = bus.loads(raw) if raw else None
            if d and d.get("day") == day.isoformat():
                s.tape = Tape.from_state(d.get("tape"))
        self.ledger.start_day(day.isoformat())
        self.stalled_s = 0.0
        self.stall_from = 0.0
        asyncio.create_task(self.refresh_edge())
        asyncio.create_task(self.refresh_swing(initial=True))
        if n_hist:
            asyncio.create_task(self.nn.prepare(day))     # the 09:30 model's daily context, in a worker process
        log.info("context loaded for %s (%d daily series with history)", day, n_hist)

    async def _merge_seed_bars(self, day) -> int:
        """Today's 1-minute bars fetched by the ingestor's history bootstrap (late start): fill the minutes
        this process never saw, then rebuild the opening range from them."""
        from .bootstrap import k_seed
        pipe = self.r.pipeline(transaction=False)
        for s in self.eqs:
            pipe.get(k_seed(s.sid))
        n = 0
        for s, raw in zip(self.eqs, await pipe.execute()):
            d = bus.loads(raw) if raw else None
            if not d or d.get("day") != day.isoformat():
                continue
            for m, o, h, l, c, v in d.get("bars", []):
                s.bars.setdefault(int(m), [o, h, l, c, v])
            orb = [b for m, b in s.bars.items() if m < settings.or_minutes]
            if orb:
                s.orh = max(b[1] for b in orb)
                s.orl = min(b[2] for b in orb)
            if not s.open and s.bars:
                s.open = s.bars[min(s.bars)][0]
            n += 1
        return n

    async def reload_history(self, what: str):
        """The ingestor finished a history stage (live mode): reload context, previous closes and seed bars."""
        if self.day is None:
            return
        n_hist = await self._apply_history(self.day)
        for s in list(self.eqs) + list(self.idx.values()):
            if not s.pc and s.ctx.pdc:
                s.pc = s.ctx.pdc
        seeded = await self._merge_seed_bars(self.day)
        if what in ("daily", "minutes"):
            asyncio.create_task(self.refresh_swing(initial=True))
        log.info("history reloaded after '%s': %d daily series, %d stocks with today's bars", what, n_hist, seeded)

    # -------------------------------------------------------------- consumers
    async def consume_ticks(self):
        last_id = "$"
        while True:
            resp = await self.r.xread({bus.STREAM_TICKS: last_id}, count=200, block=1000)
            if not resp:
                continue
            for _, entries in resp:
                for eid, fields in entries:
                    last_id = eid
                    batch = bus.loads(fields[b"b"])
                    clock = batch["ts"]
                    day = from_epoch(clock).date()
                    if self.day != day:
                        await self.new_day(day)
                    self.clock = clock
                    if batch["p"]:
                        self.last_packet_clock = clock
                    for p in batch["p"]:
                        st = self.states.get(p.get("sid"))
                        if st is not None:
                            st.apply(p, clock, settings.or_minutes)
                    self.ticks_seen += len(batch["p"])

    async def new_day(self, day):
        log.info("new trading day %s", day)
        if self.ledger.day:
            self.ledger.save()
        for s in self.states.values():
            s.bars.clear()
            s.orh = s.orl = 0.0
            s.lock_px = 0.0
            s.open = s.high = s.low = 0.0
            s.trade_ts = 0.0
            if s.tape is not None:
                s.tape.reset()
        self.top = {"locked": False}
        self.scorecard_done = False
        await self.load_day_context(day)

    async def consume_news(self):
        last_id = "0"
        while True:
            resp = await self.r.xread({bus.STREAM_NEWS: last_id}, count=100, block=2000)
            if not resp:
                continue
            changed = False
            for _, entries in resp:
                for eid, fields in entries:
                    last_id = eid
                    ev = self.news.add(bus.loads(fields[b"j"]))
                    if ev:
                        changed = True
                        self.new_news_symbols.update(ev["symbols"])
            if changed:
                await bus.publish_snapshot(self.r, "news", {"items": self.news.latest(150)})

    async def consume_events(self):
        last_id = "$"
        while True:
            resp = await self.r.xread({bus.STREAM_EVENTS: last_id}, count=50, block=2000)
            if not resp:
                continue
            for _, entries in resp:
                for eid, fields in entries:
                    last_id = eid
                    ev = bus.loads(fields[b"j"])
                    if ev.get("type") == "chain":
                        await self.update_chain(ev["name"])
                    elif ev.get("type") == "history":
                        asyncio.create_task(self.reload_history(ev.get("what", "")))

    async def update_chain(self, name: str):
        raw = await self.r.get(bus.k_chain_raw(name))
        if not raw:
            return
        d = bus.loads(raw)
        lot = self.futs_by_symbol.get(name).lot if name in self.futs_by_symbol else 1
        a = optmath.chain_analytics(d["raw"], lot=lot, name=name, expiry=d.get("expiry"))
        a.update({"expiry": d.get("expiry"), "expiries": d.get("expiries", []), "ts": d.get("ts")})
        prev = self.chain_cache.get(name)
        a["pcr_hist"] = ((prev or {}).get("pcr_hist") or [])[-240:] + [[d.get("ts"), a.get("pcr_oi")]]
        self.chain_cache[name] = a
        await bus.publish_snapshot(self.r, f"chain:{name}", a)

    # ------------------------------------------------------------------ views
    def minute(self) -> float:
        dt = from_epoch(self.clock)
        return (dt - at(dt.date(), MARKET_OPEN)).total_seconds() / 60.0

    def nifty_chg(self) -> float:
        n = self.idx.get("NIFTY")
        return n.chg if n and n.ltp and n.pc else 0.0

    def compute_rank(self) -> list[dict]:
        m = self.minute()
        session_open = at(from_epoch(self.clock).date(), MARKET_OPEN).timestamp()
        scores = {s.symbol: self.news.score(s.symbol, self.clock, session_open) for s in self.eqs}
        rows = intraday.rank(self.eqs, self.futs_by_symbol, self.nifty_chg(), m, scores, self.cfg,
                             settings.or_minutes)
        # tape order flow and "no trade for N s" next to each stock (shown, not ranked on: flow is untested)
        self.tapes = {s.symbol: s.tape.summary(s.vol) for s in self.eqs if s.tape is not None}
        live = phase(from_epoch(self.clock)) == "OPEN"
        for r in rows:
            st = self.eq_by_symbol.get(r["symbol"])
            t = self.tapes.get(r["symbol"]) or {}
            r["buy_pct"], r["cvd_pct"], r["flow_cov"] = t.get("buy_pct"), t.get("cvd_pct"), t.get("cov")
            r["poc"] = t.get("poc")
            r["quiet_s"] = int(st.quiet_s(self.clock, session_open)) if live and st else 0
        return rows

    async def maybe_lock(self):
        dt = from_epoch(self.clock)
        if self.top.get("locked") or self.top.get("missed") or self.top.get("closed") or phase(dt) != "OPEN" \
                or dt.timetz().replace(tzinfo=None) < self.lock_t:
            return
        # a lock taken long after LOCK_TIME would not be the 09:30 strategy — skip the day instead
        late = (datetime.combine(dt.date(), dt.timetz().replace(tzinfo=None))
                - datetime.combine(dt.date(), self.lock_t)).total_seconds()
        if late > LOCK_GRACE_S:
            self.top = {"locked": False, "missed": True, "date": dt.date().isoformat()}
            log.warning("missed today's %s lock (no ranking at lock time) — live ranking only, not scored",
                        settings.lock_time)
            return
        if not self.rows:
            return
        # a closure missing from the holiday list (or a dead feed): every price still sits at yesterday's close —
        # picks from frozen prices would be noise and their scorecard a fake day
        priced = [s for s in self.eqs if s.ltp and s.pc]
        moved = sum(1 for s in priced if abs(s.ltp - s.pc) > 1e-6)
        if priced and moved < NO_TRADING_FRACTION * len(priced):
            self.top = {"locked": False, "date": dt.date().isoformat(),
                        "closed": "no trading — prices have not moved from yesterday's close (NSE closed or no feed)"}
            log.warning("no lock today: only %d of %d stocks moved from the previous close by %s", moved, len(priced),
                        settings.lock_time)
            return
        if self.feed.get("state") == "stalled":
            # the feed died after the open: never lock on frozen prices — wait for it (after LOCK_GRACE_S the day is
            # marked missed instead)
            return
        longs = intraday.pick(self.rows, self.cfg, "long")
        shorts = intraday.pick(self.rows, self.cfg, "short")
        lock_px = {str(s.sid): s.ltp for s in self.eqs if s.ltp}
        for s in self.eqs:
            if s.ltp:
                s.lock_px = s.ltp
                s.max_since_lock = s.min_since_lock = s.ltp
        self.top = {
            "locked": True, "date": dt.date().isoformat(), "lock_ts": self.clock, "lock_time": settings.lock_time,
            "long": [self._pick_view(r, "long") for r in longs],
            "short": [self._pick_view(r, "short") for r in shorts],
            "lock_px": lock_px,
            "lock_scores": {str(r["sid"]): [r["score"], r["score_s"]] for r in self.rows},
            "abstained": {"long": self.cfg.top_n - len(longs), "short": self.cfg.top_n - len(shorts)},
        }
        self.top["neural"] = await self._neural_picks(dt.date())
        self._ledger_picks()
        await self.r.set(bus.k_top(dt.date().isoformat()), bus.dumps(self.top), ex=7 * 86400)
        await bus.publish_event(self.r, "event", {"kind": "LOCK", "msg": f"Top picks locked at {settings.lock_time}",
                                                  "long": [p["symbol"] for p in self.top["long"]],
                                                  "short": [p["symbol"] for p in self.top["short"]]})
        log.info("LOCKED long=%s short=%s", [p["symbol"] for p in self.top["long"]],
                 [p["symbol"] for p in self.top["short"]])

    # ------------------------------------------------------------------ the 09:30 neural model
    async def _neural_picks(self, day) -> dict:
        """Neural picks from the state at the lock; {"status": ...} when there are none (no model, no edge, the
        context still being built, or LOCK_TIME is not the 09:30 the model was trained for)."""
        self.nn.load()
        if self.nn.state != "ready":
            return self.nn.summary()
        if (self.lock_t.hour, self.lock_t.minute) != (9, 30):
            return {"status": "off", "note": f"the neural model is a 09:30 model; LOCK_TIME is {settings.lock_time}"}
        if not self.nn.ready_for(day):
            await self.nn.prepare(day)
            return {"status": "pending", "note": "the daily context is still being built — picks follow when ready"}
        try:
            news = await asyncio.to_thread(overnight_news, self.eqs, day, self.nn.ctx["rows"])
            eqs = list(self.eqs)
            n = np.stack([news.get(s.symbol, np.zeros(3)) for s in eqs])
            res = self.nn.score(day, eqs, self.idx.get("NIFTY"), n, self.cfg.min_turnover_cr)
        except Exception as e:
            log.exception("09:30 neural picks failed")
            return {"status": "error", "note": f"{type(e).__name__}: {e}"}
        if res.get("status") != "ok":
            return res
        lock_px = self.top.get("lock_px") or {}
        by = {r["symbol"]: r for r in self.rows}
        out = {k: v for k, v in res.items() if k not in ("long", "short")}
        for side in ("long", "short"):
            views = []
            for sym in res[side]:
                r, st = by.get(sym), self.eq_by_symbol.get(sym)
                if r is None or st is None:
                    continue
                entry = lock_px.get(str(st.sid)) or r["ltp"]
                v = self._pick_view(dict(r, ltp=entry), side)
                v["p_up"], v["p_beat"] = res["p"].get(sym, [None, None])
                views.append(v)
            out[side] = views
        late = time.time() - float(self.top.get("lock_ts") or time.time())
        out["late_s"] = round(late) if late > 60 else 0
        log.info("NEURAL 09:30 long=%s short=%s", res["long"], res["short"])
        return out

    async def maybe_neural_late(self):
        """The lock came before the daily context was ready: make the neural picks as soon as it is (same 09:30
        inputs and entries; `late_s` says how long after the lock)."""
        nn = self.top.get("neural") or {}
        if not self.top.get("locked") or nn.get("status") != "pending":
            return
        day = from_epoch(self.clock).date()
        if not self.nn.ready_for(day) or dt_time(from_epoch(self.clock)) >= MARKET_CLOSE:
            return
        self.top["neural"] = await self._neural_picks(day)
        self._ledger_picks()
        await self.r.set(bus.k_top(day.isoformat()), bus.dumps(self.top), ex=7 * 86400)

    def _ledger_picks(self):
        """Log the locked picks (and the neural ones, when made) in the outcome ledger, entered at the lock."""
        lock_ts = float(self.top.get("lock_ts") or self.clock)
        lock_m = (lock_ts - at(from_epoch(lock_ts).date(), MARKET_OPEN).timestamp()) / 60.0
        for side in ("long", "short"):
            self.ledger.add_picks("top5", self.top.get(side, []), side, lock_ts, lock_m, self.tapes)
        nn = self.top.get("neural") or {}
        if nn.get("status") == "ok":
            for side in ("long", "short"):
                self.ledger.add_picks("nn", nn.get(side, []), side, lock_ts, lock_m, self.tapes)

    def _pick_view(self, r: dict, side: str) -> dict:
        s = self.eq_by_symbol[r["symbol"]]
        atr = r["atr"] or s.ltp * 0.02
        entry = r["ltp"]
        # stop: the opening-range low/high, but never further than STOP_ATR (the target is TARGET_ATR away), so a
        # wide first 15 minutes can't leave a pick risking more than it can make
        if side == "long":
            cap = entry - STOP_ATR * atr
            inval = max(r["orl"], cap) if r["orl"] and r["orl"] < entry else cap
            tgt = entry + TARGET_ATR * atr
        else:
            cap = entry + STOP_ATR * atr
            inval = min(r["orh"], cap) if r["orh"] and r["orh"] > entry else cap
            tgt = entry - TARGET_ATR * atr
        return {"sid": r["sid"], "symbol": r["symbol"], "sector": r["sector"], "entry": entry,
                "score": r["score"] if side == "long" else r["score_s"], "chips": intraday.factor_chips(r, side),
                "f": r["f"], "rvol": r["rvol"], "gap": r["gap"], "chg_at_lock": r["chg"], "headline": r["headline"],
                "invalidation": safe(inval), "target": safe(tgt), "oi_tag": r["oi_tag"]}

    def _track(self, picks: list[dict], side: str) -> list[dict]:
        live = []
        for p in picks:
            s = self.eq_by_symbol.get(p["symbol"])
            q = dict(p)
            if s and s.ltp:
                sgn = 1 if side == "long" else -1
                q["ltp"] = safe(s.ltp)
                q["chg"] = safe(s.chg)
                q["pnl"] = safe(sgn * (s.ltp / p["entry"] - 1) * 100)
                q["mfe"] = safe(((s.max_since_lock / p["entry"] - 1) * 100) if side == "long"
                                else ((1 - s.min_since_lock / p["entry"]) * 100))
                q["mae"] = safe(((s.min_since_lock / p["entry"] - 1) * 100) if side == "long"
                                else ((1 - s.max_since_lock / p["entry"]) * 100))
                q["status"], q["hit_at"] = self._outcome(s, p, side)
                q["spark"] = [b[3] for _, b in sorted(s.bars.items())][-90:]
            live.append(q)
        return live

    def top_view(self) -> dict:
        if self.top.get("locked"):
            out = {k: v for k, v in self.top.items() if k not in ("lock_px", "lock_scores", "neural")}
            for side in ("long", "short"):
                out[side] = self._track(self.top.get(side, []), side)
            # how the picks rank vs everything since the lock
            # empty right after a restart, until the first prices arrive: send null, not {}
            out["universe_since_lock"] = self._since_lock_stats() or None
            nn = self.top.get("neural")
            if nn:
                v = {k: x for k, x in nn.items() if k != "p"}
                if nn.get("status") == "ok":
                    v["long"] = self._track(nn.get("long", []), "long")
                    v["short"] = self._track(nn.get("short", []), "short")
                    v["since_lock"] = self._since_lock_stats([p["symbol"] for p in nn.get("long", [])],
                                                             [p["symbol"] for p in nn.get("short", [])]) or None
                out["neural"] = v
            return out
        dt = from_epoch(self.clock)
        closed = holiday_name(dt.date()) or self.top.get("closed")
        if closed:
            return {"locked": False, "provisional": False, "closed": closed, "lock_time": settings.lock_time,
                    "long": [], "short": []}
        longs = intraday.pick(self.rows, self.cfg, "long") if self.rows else []
        shorts = intraday.pick(self.rows, self.cfg, "short") if self.rows else []
        lock_dt = datetime.combine(dt.date(), self.lock_t, tzinfo=IST)
        def prov(r: dict, side: str) -> dict:
            s = self.eq_by_symbol.get(r["symbol"])
            spark = [b[3] for _, b in sorted(s.bars.items())][-90:] if s else []
            return self._pick_view(r, side) | {"ltp": r["ltp"], "chg": r["chg"], "spark": spark}

        return {"locked": False, "provisional": True, "lock_time": settings.lock_time,
                "missed": bool(self.top.get("missed")),
                "seconds_to_lock": max(0, int((lock_dt - dt).total_seconds())),
                "long": [prov(r, "long") for r in longs],
                "short": [prov(r, "short") for r in shorts]}

    def _outcome(self, s: InstState, p: dict, side: str) -> tuple[str, str | None]:
        """TARGET / INVALID / LIVE and the IST minute it happened. The first level the price touched after the
        lock decides, and it stays decided: a stop that was hit doesn't turn LIVE again when the price comes back.
        Minute bars carry the path (a minute that touched both counts as INVALID); max/min since the lock cover
        a pick whose bars are missing."""
        sgn = 1 if side == "long" else -1
        tgt, inv = p["target"], p["invalidation"]
        lock_m = minute_of_session(from_epoch(self.top.get("lock_ts") or self.clock))
        for m, (o, h, l, c, v) in sorted(s.bars.items()):
            if m < lock_m:
                continue
            best, worst = (h, l) if side == "long" else (l, h)
            if sgn * (worst - inv) <= 0:
                return "INVALID", _hm(m)
            if sgn * (best - tgt) >= 0:
                return "TARGET", _hm(m)
        if s.lock_px:
            best, worst = ((s.max_since_lock, s.min_since_lock) if side == "long"
                           else (s.min_since_lock, s.max_since_lock))
            if worst and sgn * (worst - inv) <= 0:
                return "INVALID", None
            if best and sgn * (best - tgt) >= 0:
                return "TARGET", None
        return "LIVE", None

    def _since_lock_stats(self, longs: list[str] | None = None, shorts: list[str] | None = None) -> dict:
        rets = [(s.symbol, (s.ltp / s.lock_px - 1) * 100) for s in self.eqs if s.lock_px and s.ltp]
        if not rets:
            return {}
        rets.sort(key=lambda x: -x[1])
        avg = sum(r for _, r in rets) / len(rets)
        top5 = {sym for sym, _ in rets[:5]}
        top20 = {sym for sym, _ in rets[:20]}
        bot5 = {sym for sym, _ in rets[-5:]}
        if longs is None:
            longs = [p["symbol"] for p in self.top.get("long", [])]
        if shorts is None:
            shorts = [p["symbol"] for p in self.top.get("short", [])]
        retmap = dict(rets)
        lavg = sum(retmap.get(s, 0) for s in longs) / len(longs) if longs else 0
        savg = sum(-retmap.get(s, 0) for s in shorts) / len(shorts) if shorts else 0
        return {"universe_avg": safe(avg), "long_avg": safe(lavg), "short_avg": safe(savg),
                "long_hits_top5": sum(1 for s in longs if s in top5),
                "long_hits_top20": sum(1 for s in longs if s in top20),
                "short_hits_bottom5": sum(1 for s in shorts if s in bot5),
                "leaders": [{"symbol": s, "ret": safe(r)} for s, r in rets[:5]],
                "laggards": [{"symbol": s, "ret": safe(r)} for s, r in rets[-5:][::-1]]}

    async def maybe_scorecard(self):
        dt = from_epoch(self.clock)
        if self.scorecard_done or not self.top.get("locked"):
            return
        if dt.timetz().replace(tzinfo=None) < MARKET_CLOSE:
            return
        locked = [s for s in self.eqs if s.lock_px and s.ltp]
        moved = sum(1 for s in locked if abs(s.ltp - s.lock_px) > 1e-6)
        if not locked or moved < NO_TRADING_FRACTION * len(locked):
            # nothing traded after the lock (a closure the holiday list missed, or the feed died): not a day to score
            self.scorecard_done = True
            log.warning("no scorecard for %s: only %d of %d stocks moved after the lock", dt.date(), moved,
                        len(locked))
            return
        st = self._since_lock_stats()
        scores = self.top.get("lock_scores", {})
        pairs = [(scores[str(s.sid)][0], (s.ltp / s.lock_px - 1) * 100) for s in self.eqs
                 if s.lock_px and s.ltp and str(s.sid) in scores]
        ic = intraday.spearman([p[0] for p in pairs], [p[1] for p in pairs]) if pairs else float("nan")
        longs = [p["symbol"] for p in self.top.get("long", [])]
        green = sum(1 for p in self.top.get("long", [])
                    if self.eq_by_symbol[p["symbol"]].ltp > p["entry"])
        card = {"date": dt.date().isoformat(), "ic": safe(ic, 3) if ic == ic else None,
                "n_long": len(longs), "long_green": green, **st, "feed_stalled_s": round(self.stalled_s),
                "excess_long": safe(st.get("long_avg", 0) - st.get("universe_avg", 0)),
                "picks": longs, "shorts": [p["symbol"] for p in self.top.get("short", [])]}
        nn = self.top.get("neural") or {}
        if nn.get("status") == "ok":
            nl, ns = [p["symbol"] for p in nn.get("long", [])], [p["symbol"] for p in nn.get("short", [])]
            ns_st = self._since_lock_stats(nl, ns)
            pp = nn.get("p") or {}
            pairs = [(pp[s.symbol][1], (s.ltp / s.lock_px - 1) * 100) for s in self.eqs
                     if s.lock_px and s.ltp and s.symbol in pp and pp[s.symbol][1] is not None]
            nic = intraday.spearman([a for a, _ in pairs], [b for _, b in pairs]) if pairs else float("nan")
            card["neural"] = {"picks": nl, "shorts": ns, "ic": safe(nic, 3) if nic == nic else None,
                              "long_avg": ns_st.get("long_avg"), "short_avg": ns_st.get("short_avg"),
                              "long_hits_top5": ns_st.get("long_hits_top5"),
                              "long_hits_top20": ns_st.get("long_hits_top20"),
                              "short_hits_bottom5": ns_st.get("short_hits_bottom5"),
                              "excess_long": safe(ns_st.get("long_avg", 0) - ns_st.get("universe_avg", 0)),
                              "late_s": nn.get("late_s", 0), "trained_at": nn.get("trained_at")}
        await self.r.lpush(bus.KEY_SCORECARD, bus.dumps(card))
        await self.r.ltrim(bus.KEY_SCORECARD, 0, 499)
        await self.r.set(f"td:scorecard:done:{dt.date().isoformat()}", "1", ex=3 * 86400)
        out = Path(settings.data_dir) / "scorecards"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{card['date']}.json").write_text(json.dumps(card, indent=2))
        self.scorecard_done = True
        await bus.publish_event(self.r, "event", {"kind": "SCORECARD", "msg": "Daily scorecard recorded", "card": card})
        log.info("scorecard %s", card)

    # ------------------------------------------------------------------ feed health
    def feed_health(self) -> dict:
        """STALLED when no packet arrived for STALL_S seconds, or (from 09:17) when fewer than BREADTH_DEAD of the
        priced stocks traded in the last minute — a feed can trickle one stock while the rest die. Also how many
        stocks have not traded for QUIET_S seconds, and the ingestor's websocket watchdog figures."""
        dt = from_epoch(self.clock)
        ing = self.ingestor_feed or {}
        out = {"state": "idle", "age": round(self.clock - self.last_packet_clock, 1) if self.last_packet_clock else None,
               "active": 0, "of": 0, "quiet": 0, "stalled_s": round(self.stalled_s),
               "silent_reconnects": ing.get("silent_reconnects", 0), "note": ing.get("last_error", "")}
        if phase(dt) != "OPEN":
            self.stall_from = 0.0
            return out
        so = at(dt.date(), MARKET_OPEN).timestamp()
        priced = [s for s in self.eqs if s.ltp]
        out["of"] = len(priced)
        out["active"] = sum(1 for s in priced if s.trade_ts and self.clock - s.trade_ts <= 60)
        out["quiet"] = sum(1 for s in priced if s.quiet_s(self.clock, so) >= QUIET_S)
        minute = (self.clock - so) / 60.0
        reason = ""
        age = self.clock - max(self.last_packet_clock, so)     # from 09:15 at the earliest: the pre-open's quiet
        if age > STALL_S:                                       # 09:08–09:15 is not a stall
            reason = f"no market data for {age:.0f} s"
        elif minute >= 2 and priced and out["active"] < BREADTH_DEAD * len(priced):
            reason = f"only {out['active']} of {len(priced)} stocks traded in the last minute"
        out["state"] = "stalled" if reason else "ok"
        out["reason"] = reason
        if reason:
            if not self.stall_from:
                self.stall_from = self.clock
                log.warning("feed STALLED: %s", reason)
            self.stalled_s += max(0.0, self.clock - (self._stall_t or self.clock))
            out["since"] = self.stall_from
        elif self.stall_from:
            log.info("feed recovered after %.0f s", self.clock - self.stall_from)
            self.stall_from = 0.0
        self._stall_t = self.clock
        out["stalled_s"] = round(self.stalled_s)
        return out

    # ------------------------------------------------------------------ outcome ledger
    async def ledger_step(self, dt, ph: str):
        """Log today's new ideas, follow their outcomes, keep the day file current; the report after the close."""
        day = dt.date().isoformat()
        if self.ledger.day != day:
            return
        m = self.minute()
        if ph == "OPEN" and self.feed.get("state") != "stalled":
            self.ledger.detect(self.rows, m, self.clock, self.tapes, settings.or_minutes)
        closed = dt_time(dt) >= MARKET_CLOSE
        final = closed and self._ledger_final != day
        if (time.monotonic() - self._ledger_t >= LEDGER_EVERY_S or final) and not self._ledger_busy:
            self._ledger_t = time.monotonic()
            # a copy of the bars of the stocks with open ideas, then the evaluation in a worker thread (a few hundred
            # ideas × a day of bars would otherwise hold up the publish loop)
            want = {s["symbol"] for s in self.ledger.signals if not s.get("done")}
            bars = {s.symbol: [(k, list(b)) for k, b in sorted(s.bars.items())] for s in self.eqs
                    if s.symbol in want and s.bars}
            self._ledger_busy = True
            try:
                await asyncio.to_thread(self.ledger.update, bars, min(m, float(ledger_mod.SESSION)), closed)
            finally:
                self._ledger_busy = False
            if closed and self._ledger_final != day and self.ledger.signals:
                self._ledger_final = day
                self.ledger.save()
                self._edge_t = 0.0                 # the finished day goes into the report now
                log.info("ledger: %d ideas finalised for %s", len(self.ledger.signals), day)
            await self.r.set(KEY_EDGE_TODAY, bus.dumps({"day": day, "ts": self.clock, "minute": safe(m, 1),
                                                        "signals": self.ledger.signals}), ex=3 * 86400)
        if time.monotonic() - self._ledger_saved >= 60:
            self._ledger_saved = time.monotonic()
            await asyncio.to_thread(self.ledger.save)
        if time.monotonic() - self._edge_t >= EDGE_EVERY_S:
            asyncio.create_task(self.refresh_edge())

    async def refresh_edge(self):
        """Recompute the edge report from the finished day files (in a worker thread)."""
        if self._edge_busy:
            return
        self._edge_busy = True
        self._edge_t = time.monotonic()
        try:
            end = from_epoch(self.clock).date()
            closed = dt_time(from_epoch(self.clock)) >= MARKET_CLOSE
            root = self.ledger.root

            def build():
                hist = ledger_mod.load_history(root, end, include_end=closed)
                return ledger_mod.report(hist, end + timedelta(days=1) if closed else end)
            rep = await asyncio.to_thread(build)
            await self.r.set(KEY_EDGE_REPORT, bus.dumps(rep))
        except Exception:
            log.exception("edge report failed")
        finally:
            self._edge_busy = False

    async def refresh_swing(self, initial: bool = False):
        try:
            live = {}
            m = self.minute()
            for s in self.eqs:
                if s.ltp and s.open:
                    frac = 1.0
                    if s.ctx.base_cum and 0 <= m < 375:
                        frac = max(0.05, s.ctx.base_cum[int(m)] / s.ctx.base_cum[-1])
                    live[s.symbol] = {"ts": int(at(from_epoch(self.clock).date(), MARKET_OPEN).replace(hour=0, minute=0).timestamp()),
                                      "open": s.open, "high": s.high, "low": s.low, "close": s.ltp,
                                      "volume_proj": s.vol / frac if frac else s.vol}
            nifty = self.daily.get("NIFTY")
            eq_daily = {k: v for k, v in self.daily.items() if k in self.eq_by_symbol}
            rows, feats = await asyncio.to_thread(swing.scan, eq_daily, SECTOR_OF, nifty, live)
            if initial or not self.swing_stats:
                self.swing_stats = await asyncio.to_thread(_swing_stats, eq_daily)
            for r in rows:
                st = self.eq_by_symbol.get(r["symbol"])
                r["sid"] = st.sid if st else None
                r["chg"] = safe(st.chg) if st else 0
                r["stats"] = self.swing_stats.get(r["setup"]) if r["setup"] else None
            self.swing_rows = rows
            await bus.publish_snapshot(self.r, "swing", {"ts": self.clock, "rows": rows, "stats": self.swing_stats,
                                                         "rules": {"target": swing.TARGET * 100, "stop": swing.STOP * 100,
                                                                   "horizon": swing.HORIZON}})
        except Exception:
            log.exception("swing refresh failed")

    async def publish_loop(self):
        tick = 0
        while True:
            t0 = time.monotonic()
            try:
                await self.publish_once(tick)
            except Exception:
                log.exception("publish failed")
            tick += 1
            await asyncio.sleep(max(0.05, 1.0 - (time.monotonic() - t0)))

    async def publish_once(self, tick: int):
        if self.day is None:
            return
        dt = from_epoch(self.clock)
        ph = phase(dt)
        if tick % 5 == 0:
            st = bus.loads(await self.r.get(bus.k_status("ingestor")) or b"{}") or {}
            self.ingestor_feed = st.get("feed") or {}
        self.rows = self.compute_rank()
        self.feed = self.feed_health()
        await bus.publish_snapshot(self.r, "clock", {"ts": self.clock, "phase": ph, "date": dt.date().isoformat(),
                                                     "time": dt.strftime("%H:%M:%S"), "source": settings.data_source,
                                                     "minute": safe(self.minute(), 1), "feed": self.feed})
        await self.maybe_lock()
        await self.maybe_neural_late()
        await self.maybe_scorecard()
        rows_by_symbol = {r["symbol"]: r for r in self.rows}
        indices = []
        for name, s in self.idx.items():
            if s.ltp:
                indices.append({"name": name, "sid": s.sid, "ltp": safe(s.ltp), "pc": safe(s.pc), "chg": safe(s.chg),
                                "o": safe(s.open), "h": safe(s.high), "l": safe(s.low)})
        await bus.publish_snapshot(self.r, "market", {
            "ts": self.clock, "phase": ph, "indices": indices, "breadth": market.breadth(self.eqs),
            "sectors": market.sectors(self.eqs), "movers": market.movers(self.rows)})
        slim = [{k: r[k] for k in ("sid", "symbol", "sector", "ltp", "chg", "gap", "rvol", "resid", "vwap_atr",
                                   "or_pos", "orb", "oi_tag", "oi_chg", "news", "news_type", "headline", "obi",
                                   "turnover", "score", "score_s", "rank", "eligible", "f", "atr_pct", "vwap",
                                   "orh", "orl", "high", "low", "open", "pc", "buy_pct", "cvd_pct", "flow_cov",
                                   "poc", "quiet_s")} for r in self.rows]
        if tick % 2 == 0:   # the full cross-section (~90 KB) every 2 s keeps phones on mobile data happy
            await bus.publish_snapshot(self.r, "rank", {"ts": self.clock, "minute": safe(self.minute(), 1),
                                                        "rows": slim, "weights": self.cfg.weights})
        await bus.publish_snapshot(self.r, "top", self.top_view())
        quotes = {s.sid: [safe(s.ltp), safe(s.chg), int(s.vol), safe(s.vwap), int(s.oi)] for s in self.states.values()
                  if s.ltp}
        await bus.publish_snapshot(self.r, "quotes", {"ts": self.clock, "q": quotes})
        if tick % 2 == 0:
            await bus.publish_snapshot(self.r, "fno", market.fno_board(list(self.futs_by_symbol.values()),
                                                                     self.eq_by_symbol))
        # alerts
        raw_alerts = await self.r.hgetall(bus.KEY_ALERTS)
        defs = [bus.loads(v) for v in raw_alerts.values()]
        top_syms = {p["symbol"] for p in (self.top.get("long", []) if self.top.get("locked")
                                          else intraday.pick(self.rows, self.cfg, "long"))}
        fired = self.alerts.evaluate(defs, rows_by_symbol, top_syms, self.new_news_symbols, self.clock)
        self.new_news_symbols = set()
        for f in fired:
            a = f["alert"]
            await self.r.hset(bus.KEY_ALERTS, a["id"], bus.dumps(a))
            await self.r.lpush(bus.KEY_ALERT_LOG, bus.dumps(f))
            await self.r.ltrim(bus.KEY_ALERT_LOG, 0, 499)
            await bus.publish_event(self.r, "alert", f)
        # persist today's minute bars for charts (every 5 s)
        if time.monotonic() - self.last_bars_push > 5:
            self.last_bars_push = time.monotonic()
            pipe = self.r.pipeline(transaction=False)
            day = dt.date().isoformat()
            for s in list(self.eqs) + list(self.futs_by_symbol.values()) + list(self.idx.values()):
                if s.dirty and s.bars:
                    pipe.set(bus.k_bars(s.sid), bus.dumps({"day": day, "bars": s.bars_list(), "orh": s.orh,
                                                           "orl": s.orl, "vwap": s.vwap}), ex=2 * 86400)
                    if s.tape is not None and s.tape.n:
                        pipe.set(k_flow(s.sid), bus.dumps({"day": day, "tape": s.tape.state(), "vol": s.vol}),
                                 ex=2 * 86400)
                    s.dirty = False
            await pipe.execute()
        await self.ledger_step(dt, ph)
        if tick % 60 == 30:
            asyncio.create_task(self.refresh_swing())
        if tick % 2 == 0:
            await self.r.set(bus.k_status("analytics"), bus.dumps({
                "pid": os.getpid(), "clock": self.clock, "phase": ph, "ticks": self.ticks_seen,
                "ranked": len(self.rows), "news": len(self.news.items), "chains": list(self.chain_cache),
                "swing_rows": len(self.swing_rows), "locked": self.top.get("locked", False), "updated": time.time(),
                "weights": self.cfg.weights}), ex=30)


def k_flow(key: int) -> str:
    return f"td:flow:{key}"            # today's tape order flow by instrument key (Tape.state + day volume)


def _swing_stats(eq_daily: dict) -> dict:
    """Historical hit-rate per swing setup (CPU heavy: runs in a worker thread)."""
    return swing.setup_stats({k: swing.features(v) for k, v in eq_daily.items() if len(v) >= 60})


async def supervise(fn):
    """Run a long-lived loop; if it ever raises, log the traceback and restart it (never die silently)."""
    while True:
        try:
            await fn()
            return
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("%s crashed — restarting in 1 s", getattr(fn, "__name__", fn))
            await asyncio.sleep(1)


async def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    r = bus.connect()
    await r.ping()
    eng = Engine(r)
    await eng.setup()
    # initial clock from the ingestor (sim time may differ from wall time)
    st = bus.loads(await r.get(bus.k_status("ingestor")) or b"{}") or {}
    clock = st.get("clock") or time.time()
    eng.clock = clock
    await eng.load_day_context(from_epoch(clock).date())
    for name in settings.chain_list():
        await eng.update_chain(name)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:
            pass
    tasks = [asyncio.create_task(supervise(f)) for f in (eng.consume_ticks, eng.consume_news, eng.consume_events,
                                                         eng.publish_loop)]
    await stop.wait()
    for t in tasks:
        t.cancel()
    await r.aclose()


if __name__ == "__main__":
    asyncio.run(main())
