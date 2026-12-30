"""Feed health (the dead-socket watchdog, heartbeats, STALLED / NO TRADE), next-month futures OI, tape order flow and
the outcome ledger with its random-timing control and decay verdicts."""
from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, timedelta

import fakeredis.aioredis
import pytest

from td import bus
from td.analytics import ledger as lg
from td.analytics import market
from td.analytics.state import InstState
from td.analytics.tape import Tape, agrees, bin_step, value_area
from td.config import settings
from td.dhan import feeds
from td.timeutil import IST

DAY = date(2026, 12, 29)                               # a Tuesday


def ts(h, m, s=0):
    return datetime(2026, 12, 29, h, m, s, tzinfo=IST).timestamp()


# ------------------------------------------------------------------ the websocket watchdog
def test_breadth_dead_when_nothing_or_far_fewer_than_earlier_today():
    t = [1000.0]
    b = feeds.Breadth(clock=lambda: t[0])
    assert b.judge("d1") == (True, 0, 0)                       # nothing ever ticked: dead
    for i in range(200):
        b.saw(("NSE_EQ", i))
    dead, active, peak = b.judge("d1")
    assert not dead and active == 200 and peak == 200
    t[0] += 30
    for i in range(50):                                       # a quieter stretch is fine …
        b.saw(("NSE_EQ", i))
    t[0] += 40                                                # only the last 50 are within the minute
    assert b.judge("d1") == (False, 50, 200)
    t[0] += 25
    b.saw(("NSE_EQ", 7))                                      # … but one stock trickling in is a dead feed
    assert b.judge("d1") == (True, 1, 200)
    assert b.judge("d2") == (False, 1, 1)                     # the best breadth is per day


def _fake_connect(sockets):
    class WS:
        def __init__(self):
            self.closed = asyncio.Event()
            self.code = None

        async def send(self, msg):
            pass

        async def close(self, code=1000, reason=""):
            self.code = code
            self.closed.set()

        def __aiter__(self):
            return self

        async def __anext__(self):
            await self.closed.wait()
            raise StopAsyncIteration

    def connect(url, **kw):
        ws = WS()
        sockets.append(ws)

        class CM:
            async def __aenter__(self):
                return ws

            async def __aexit__(self, *a):
                ws.closed.set()
                return False
        return CM()
    return connect


def test_watchdog_drops_a_silent_socket_and_waits_longer_each_futile_time(monkeypatch):
    sockets: list = []
    monkeypatch.setattr(feeds, "connect", _fake_connect(sockets))
    monkeypatch.setattr(feeds, "WATCH_EVERY", 0.01)
    monkeypatch.setattr(feeds, "WATCH_GRACE", (0.0, 0.05, 0.1, 0.2))
    monkeypatch.setattr(feeds.random, "random", lambda: 0.0)
    real_sleep = asyncio.sleep

    async def fast_sleep(d):                                  # the 1 s pause before a fresh socket
        await real_sleep(min(d, 0.01))
    monkeypatch.setattr(feeds.asyncio, "sleep", fast_sleep)

    async def handler(pkts):
        pass

    async def go():
        m = feeds.MarketFeedManager([feeds.Sub("NSE_EQ", 1), feeds.Sub("NSE_EQ", 2)], handler)
        task = asyncio.create_task(m.run())
        for _ in range(300):
            if len(sockets) >= 3:
                break
            await real_sleep(0.01)
        conn = m._conns[0]
        conn.market_open = lambda: True
        assert len(sockets) >= 1
        for _ in range(500):
            if m.stats.silent_reconnects >= 3:
                break
            await real_sleep(0.01)
        assert m.stats.silent_reconnects >= 3 and sockets[0].code == 4000
        assert "silent feed" in m.stats.last_error and conn.grace_step >= 3
        m.stop()
        for ws in sockets:
            ws.closed.set()
        await asyncio.wait_for(task, 2)
    # the watchdog must not fire outside market hours: patch it closed first, then open it inside go()
    monkeypatch.setattr(feeds, "market_open_settled", lambda: False)
    asyncio.run(go())


def test_watchdog_leaves_a_healthy_socket_alone(monkeypatch):
    c = feeds._Conn(0, "ws://x", [feeds.Sub("NSE_EQ", 1)], None, feeds.FeedStats())
    c.market_open = lambda: True
    t = [0.0]
    c.breadth = feeds.Breadth(clock=lambda: t[0])
    c.breadth.saw(("NSE_EQ", 1), 0.0)
    monkeypatch.setattr(feeds, "WATCH_EVERY", 0.001)
    monkeypatch.setattr(feeds, "WATCH_GRACE", (0.0,))

    class WS:
        closed = False

        async def close(self, **kw):
            WS.closed = True

    async def go():
        task = asyncio.create_task(c._watchdog(WS(), 0.0))
        await asyncio.sleep(0.05)
        task.cancel()
    asyncio.run(go())
    assert not WS.closed and c.stats.silent_reconnects == 0 and c.stats.breadth[0][0] == 1


def test_heartbeat_keeps_the_clock_moving_only_when_nothing_arrives():
    from td.services.ingestor import Publisher

    class Rec:
        def ticks(self, *a):
            pass

    async def go():
        r = fakeredis.aioredis.FakeRedis()
        pub = Publisher(r, Rec())
        await pub.heartbeat(1000.0)                           # idle since start: an empty batch
        pub.add([{"t": "quote", "seg": "NSE_EQ", "sid": 5, "ltp": 10.0}], 1001.0)
        await pub.heartbeat(1001.5)                           # packets are waiting: no heartbeat
        await pub.flush()
        await pub.heartbeat(1002.0)                           # just flushed: none yet
        entries = await r.xrange(bus.STREAM_TICKS)
        batches = [bus.loads(f[b"b"]) for _, f in entries]
        assert [(b["ts"], len(b["p"])) for b in batches] == [(1000.0, 0), (1001.0, 1)]
    asyncio.run(go())


# ------------------------------------------------------------------ next-month futures
def test_rollover_week_is_not_read_as_unwinding():
    near = InstState(1, "NSE_FNO", "X-FUT", "FUT", "X", "IT", 100)
    nxt = InstState(2, "NSE_FNO", "X-FUT2", "FUT2", "X", "IT", 100)
    near.pc, near.ltp, near.poi, near.oi = 1000.0, 1010.0, 1_000_000, 880_000          # near month −12 %
    assert near.oi_chg_pct == pytest.approx(-12.0)
    near.nxt = nxt
    nxt.poi, nxt.oi = 200_000, 330_000                                                  # moved into the next one
    assert near.oi_all == 1_210_000 and near.poi_all == 1_200_000
    assert near.oi_chg_pct == pytest.approx(0.8333, abs=1e-3)
    eq = InstState(3, "NSE_EQ", "X", "EQ", "X", "IT")
    eq.ltp = 1005.0
    row = market.fno_board([near], {"X": eq})["all"][0]
    assert row["tag"] == "LB" and row["oi"] == 1_210_000 and row["oi_near"] == 880_000 and row["oi_next"] == 330_000
    nxt.poi = 0                                                       # no previous OI for the next month: near only
    assert near.oi_chg_pct == pytest.approx(-12.0)


def test_dhan_universe_takes_the_near_and_the_next_month(monkeypatch):
    from td.dhan import instruments as ins
    monkeypatch.setattr(ins, "now_ist", lambda: datetime(2026, 12, 22, 10, 0, tzinfo=IST))
    head = "EXCH_ID,INSTRUMENT,UNDERLYING_SYMBOL,SYMBOL_NAME,SECURITY_ID,SM_EXPIRY_DATE,LOT_SIZE,SERIES,DISPLAY_NAME"
    rows = [
        "NSE,EQUITY,RELIANCE,RELIANCE,2885,,1,EQ,Reliance",
        "NSE,FUTSTK,RELIANCE,RELIANCE-JAN2027-FUT,51001,2027-01-26,500,,",
        "NSE,FUTSTK,RELIANCE,RELIANCE-DEC2026-FUT,51000,2026-12-29,500,,",
        "NSE,FUTSTK,RELIANCE,RELIANCE-FEB2027-FUT,51002,2027-02-23,500,,",
        "NSE,FUTSTK,RELIANCE,RELIANCE-NOV2026-FUT,50999,2026-11-24,500,,",
    ]
    u = ins.dhan_universe("\n".join([head, *rows]))
    f = {i.kind: i for i in u.instruments if i.underlying == "RELIANCE" and i.kind in ("FUT", "FUT2")}
    assert f["FUT"].sid == 51000 and f["FUT"].expiry == "2026-12-29"
    assert f["FUT2"].sid == 51001 and f["FUT2"].symbol == "RELIANCE-FUT2"


def test_simulator_rolls_positions_into_the_next_month():
    from td.dhan.instruments import sim_universe
    from td.dhan.parser import parse_market_feed
    from td.sim.simulator import MarketSimulator
    u = sim_universe(40)
    sim = MarketSimulator(u, DAY, {}, {}, seed=11, start="09:14:50")
    last: dict = {}
    for k in range(150):
        for ch, m in sim.advance(60):
            if ch != "cas" and k < 3:
                for p in parse_market_feed(m):
                    last[(p["t"], p["sid"])] = p
    f2 = {i.sid for i in u.by_kind("FUT2")}
    assert any(t == "prev" and sid in f2 for (t, sid) in last) and any(t == "full" and sid in f2 for (t, sid) in last)
    roll = [i for i in range(sim.n) if sim.rolling[i]]
    assert roll, "the seed has rolling stocks"
    i = roll[0]
    near = (sim.oi[i] / sim.oi_prev[i] - 1)
    both = ((sim.oi[i] + sim.oi2[i]) / (sim.oi_prev[i] + sim.oi2_prev[i]) - 1)
    assert sim.oi2[i] > sim.oi2_prev[i] and both > near          # the move into the next month props the total up


# ------------------------------------------------------------------ tape order flow
def test_tick_rule_buy_share_cvd_and_value_area():
    t = Tape()
    seq = [(100.0, 500), (100.05, 100), (100.10, 200), (100.10, 50), (100.05, 300), (100.05, 40), (100.10, 10)]
    for k, (px, dv) in enumerate(seq):
        t.add(px, dv, 20 + k // 3, 1000.0 + k)
    assert (t.buy, t.sell, t.unk) == (100 + 200 + 50 + 10, 300 + 40, 500)   # first lot unknown, zero tick = same side
    assert t.since == 1001.0 and t.n == 6
    s = t.summary(2000)
    assert s["buy_pct"] is None                                             # too few classified updates yet
    for k in range(30):
        t.add(100.10 + 0.05 * (k % 2), 10, 30, 2000.0 + k)
    s = t.summary(2000)
    assert s["buy_pct"] is not None and s["cov"] == pytest.approx((t.buy + t.sell) / 2000 * 100, abs=0.1)
    assert s["cvd"] == t.buy - t.sell and s["poc"] is not None and s["val"] <= s["poc"] <= s["vah"]
    back = Tape.from_state(json.loads(json.dumps(t.state())))
    assert back.summary(2000) == s and back.profile() == t.profile() and back.cvd_path() == t.cvd_path()
    assert t.cvd_path()[-1][1] == t.buy - t.sell


def test_value_area_and_bins():
    assert bin_step(2500) == pytest.approx(2.5) and bin_step(40) == pytest.approx(0.05)
    lv = {10: 5, 11: 40, 12: 100, 13: 30, 14: 2, 9: 1}
    poc, val, vah = value_area(lv, 1.0)
    assert poc == 12 and val == 11 and vah == 12                         # 140 of 178 ≥ 70 %
    assert value_area({}, 1.0) is None
    assert agrees({"buy_pct": 62}, 1) == 1 and agrees({"buy_pct": 62}, -1) == -1
    assert agrees({"buy_pct": 52}, 1) == 0 and agrees({"buy_pct": None}, 1) is None


def test_state_feeds_the_tape_and_knows_how_long_since_a_trade():
    s = InstState(1, "NSE_EQ", "X", "EQ", "X", "IT")
    seq = [(ts(9, 20, 0), 100.0, 1000), (ts(9, 20, 5), 100.1, 1200), (ts(9, 20, 9), 100.0, 1500),
           (ts(9, 20, 12), 100.0, 1500)]                                  # the last: a quote change, no trade
    for c, px, v in seq:
        s.apply({"t": "quote", "ltp": px, "vol": v, "atp": px}, c)
    assert (s.tape.buy, s.tape.sell) == (200, 300) and s.trade_ts == ts(9, 20, 9)
    assert s.quiet_s(ts(9, 23, 9), ts(9, 15)) == 180
    y = InstState(9, "NSE_EQ", "Y", "EQ", "Y", "IT")
    y.trade_ts = ts(9, 15) - 18 * 3600                                    # yesterday's last trade: from 09:15
    assert y.quiet_s(ts(9, 15, 30), ts(9, 15)) == 30
    assert InstState(2, "NSE_FNO", "X-FUT", "FUT", "X", "IT").tape is None


# ------------------------------------------------------------------ outcome ledger
def _row(sym="AAA", **kw):
    r = {"symbol": sym, "sid": 1, "sector": "IT", "ltp": 100.0, "chg": 1.5, "gap": 0.2, "rvol": 2.5, "resid": 1.2,
         "vwap_atr": 0.5, "orb": 1.2, "oi_tag": "LB", "oi_chg": 3.0, "news": 0.4, "headline": "Wins order", "turnover": 20.0,
         "open": 99.0, "atr": 2.0}
    r.update(kw)
    return r


def test_scan_rules_mirror_the_basic_ideas():
    kinds = dict(lg.scan_sides(_row(), 30))
    assert kinds == {"breakout": 1, "volume": 1, "strong": 1, "vwap": 1, "news": 1, "lb": 1}
    assert "breakout" not in dict(lg.scan_sides(_row(), 10))               # the opening range is not complete
    down = dict(lg.scan_sides(_row(chg=-1.5, orb=-1.3, resid=-1.4, vwap_atr=-0.6, oi_tag="SB", news=-0.5), 30))
    assert down == {"breakdown": -1, "volume": -1, "weak": -1, "news": -1, "sb": -1}
    assert lg.scan_sides(_row(turnover=2.0), 30) == []                   # illiquid: never logged
    assert "lb" not in dict(lg.scan_sides(_row(oi_chg=0.4), 30))          # a token OI change is not a build-up
    assert dict(lg.scan_sides(_row(gap=1.5, ltp=101.0, open=100.5), 30))["gaphold"] == 1


def _bars(path, start=0):
    """{minute: [o, h, l, c, v]} from a list of (o, h, l, c)."""
    return {start + k: [o, h, l, c, 1000] for k, (o, h, l, c) in enumerate(path)}


def test_outcome_horizons_path_and_conservative_first_touch():
    sig = {"id": "d:breakout:AAA", "side": 1, "entry": 100.0, "m": 30.4, "stop": 99.0, "target": 101.5, "ctl_m": 100}
    bars = _bars([(100, 100.2, 99.9, 100.1)] * 375)
    bars[31] = [100, 100.6, 99.95, 100.5]                     # minute 31 (after the signal): up
    bars[40] = [100.5, 101.6, 98.9, 100.0]                    # touches the target AND the stop: counts the stop
    bars[60] = [100.0, 100.4, 99.8, 100.3]
    o = lg.evaluate(sig, bars, now_m=375, closed=True)
    assert o["ret_5"] == pytest.approx(0.1) and o["ret_60"] == pytest.approx(0.1)
    assert o["first"] == "STOP" and o["first_m"] == 40
    assert o["mfe"] == pytest.approx(1.6) and o["mae"] == pytest.approx(-1.1)
    assert o["ret_close"] == pytest.approx(0.1) and o["done"]
    assert o["ctl_entry"] == 100 and o["ctl_close"] == pytest.approx(0.1)
    live = lg.evaluate(sig, bars, now_m=50, closed=False)
    assert live["ret_15"] is not None and live["ret_30"] is None and live["ret_close"] is None and not live["done"]
    late = dict(sig, m=340.0)
    assert lg.evaluate(late, bars, 375, True)["ret_60"] is None          # 60 min later is after the close
    gap = {k: b for k, b in bars.items() if not 33 <= k <= 40}             # no bar near +5 min: not guessed
    assert lg.evaluate(dict(sig, m=33.0), gap, 375, True)["ret_5"] is None
    assert lg.evaluate(dict(sig, m=31.0), gap, 375, True)["ret_5"] is not None   # 3 minutes old is still fine
    short = dict(sig, side=-1, stop=101.0, target=98.5)
    assert lg.evaluate(short, bars, 375, True)["ret_close"] == pytest.approx(-0.1)


def test_control_is_random_but_fixed_by_the_id():
    a = lg.control_minute("2026-12-29:breakout:AAA", 30.4)
    assert a == lg.control_minute("2026-12-29:breakout:AAA", 30.4) and 31 <= a <= lg.CTL_LAST
    assert len({lg.control_minute(f"2026-12-29:breakout:S{i}", 30.4) for i in range(50)}) > 20
    assert lg.control_minute("x", 360.5) is None


def _finished(day, kind, ret, ctl, first="T1", m=60.0, flow=1):
    return {"id": f"{day}:{kind}:{ret}:{ctl}", "day": day, "kind": kind, "symbol": "X", "side": 1, "m": m,
            "ret_close": ret, "ctl_close": ctl, "first": first, "mfe": 1.0, "mae": -0.5, "flow": flow,
            "ret_5": ret / 4, "ret_15": ret / 2, "ret_30": ret, "ret_60": ret, "done": True, "src": "live"}


def test_stats_cluster_errors_by_day():
    sigs = [_finished("2026-12-01", "breakout", 1.0, 0.0)] * 10 + [_finished("2026-12-02", "breakout", -0.2, 0.0)]
    st = lg.stats(sigs)
    assert st["n"] == 11 and st["days"] == 2 and st["pair_days"] == 2
    assert st["edge"] == pytest.approx(0.4)                                  # (1.0 + −0.2) / 2, not 0.89
    assert st["se"] == pytest.approx(0.6) and st["t"] == pytest.approx(0.67, abs=0.01)
    assert st["net_close"] == pytest.approx((10 * 1.0 - 0.2) / 11 - lg.COST_PCT, abs=1e-3)
    assert st["t1"] == 100.0 and st["stop"] == 0.0


def _days(n, end=date(2026, 12, 28)):
    out, d = [], end
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d -= timedelta(days=1)
    return sorted(out)


def test_verdicts_holding_fading_and_collecting():
    days = _days(60)
    recent = days[-20:]
    hold = [_finished(d, "breakout", 0.5 + 0.1 * (i % 3), 0.0) for i, d in enumerate(days) for _ in range(3)]
    fade = [_finished(d, "volume", (0.6 if d not in recent else -0.4) + 0.05 * (i % 3), 0.0)
            for i, d in enumerate(days) for _ in range(3)]
    few = [_finished(d, "news", 0.5, 0.0) for d in days[-3:]]
    flat = [_finished(d, "strong", 0.05 * ((i % 5) - 2), 0.0) for i, d in enumerate(days) for _ in range(3)]
    rep = lg.report(hold + fade + few + flat, date(2026, 12, 29))
    k = rep["kinds"]
    assert k["breakout"]["verdict"] == "holding"
    assert k["volume"]["verdict"] == "fading" and k["volume"]["whole"]["edge"] > 0
    assert k["news"]["verdict"] == "collecting"
    assert k["strong"]["verdict"] in ("no edge", "unclear")
    assert k["lb"]["whole"]["n"] == 0 and k["lb"]["verdict"] == "collecting"
    assert rep["days"] == 60 and len(k["breakout"]["weekly"]) >= 12
    assert set(k["breakout"]["by_time"]) == {"10:00–11:30"} and "flow agreed" in k["breakout"]["by_flow"]


def test_ledger_logs_each_idea_once_a_day_and_keeps_its_file(tmp_path):
    led = lg.Ledger(tmp_path)
    led.start_day(DAY.isoformat())
    new = led.detect([_row()], 30.0, ts(9, 45), {"AAA": {"buy_pct": 64.0}})
    assert {s["kind"] for s in new} == {"breakout", "volume", "strong", "vwap", "news", "lb"}
    assert led.detect([_row()], 31.0, ts(9, 46), {}) == []                 # once per idea, stock and day
    b = next(s for s in new if s["kind"] == "breakout")
    assert b["stop"] == pytest.approx(99.0) and b["target"] == pytest.approx(101.5) and b["flow"] == 1
    assert b["ctl_m"] == lg.control_minute(b["id"], 30.0)
    picks = [{"symbol": "BBB", "sector": "IT", "entry": 50.0, "invalidation": 49.5, "target": 51.0}]
    assert led.add_picks("top5", picks, "long", ts(9, 30), 15.0, {}) == 1
    led.update({"AAA": _bars([(100, 100.5, 99.8, 100.2)] * 375), "BBB": _bars([(50, 50.2, 49.9, 50.1)] * 375)},
               375, True)
    led.save()
    again = lg.Ledger(tmp_path)
    again.start_day(DAY.isoformat())
    assert len(again.signals) == 7 and all(s["done"] for s in again.signals)
    assert again.detect([_row()], 40.0, ts(9, 55), {}) == []               # restored: still once a day
    hist = lg.load_history(tmp_path, DAY + timedelta(days=1))
    assert len(hist) == 7 and lg.load_history(tmp_path, DAY) == []          # today's file only with include_end


# ------------------------------------------------------------------ the engine: STALLED, no lock on frozen prices
def _engine(monkeypatch, tmp_path, n=40):
    from td.services import analytics as an
    monkeypatch.setattr(settings, "data_source", "dhan")
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "nse_holidays", "")
    e = an.Engine(fakeredis.aioredis.FakeRedis())
    for i in range(n):
        s = InstState(i + 1, "NSE_EQ", f"S{i}", "EQ", f"S{i}", f"SEC{i % 6}")
        s.pc, s.open, s.ltp, s.vol, s.atp = 100.0, 100.0, 100.5 + 0.05 * i, 10_000_000, 100.2
        s.high, s.low, s.orh, s.orl = s.ltp + 0.2, 99.8, s.ltp + 0.2, 99.8
        s.ctx.adv, s.ctx.atr, s.ctx.atr_pct = 5_000_000, 2.0, 2.0
        e.eqs.append(s)
        e.eq_by_symbol[s.symbol] = s
        e.states[s.sid] = s
    return an, e


def test_feed_health_stalled_on_silence_and_on_collapsed_breadth(monkeypatch, tmp_path):
    an, e = _engine(monkeypatch, tmp_path)
    e.clock = ts(10, 0)
    for s in e.eqs:
        s.trade_ts = ts(9, 59, 40)
    e.last_packet_clock = ts(9, 59, 50)
    h = e.feed_health()
    assert h["state"] == "ok" and h["active"] == 40 and h["quiet"] == 0
    e.clock = ts(10, 0, 45)                                                  # 55 s without a packet
    h = e.feed_health()
    assert h["state"] == "stalled" and "no market data" in h["reason"]
    e.last_packet_clock = e.clock                                            # packets again, but from one stock
    e.eqs[0].trade_ts = e.clock
    h = e.feed_health()
    assert h["state"] == "stalled" and "only 1 of 40" in h["reason"] and h["stalled_s"] >= 0
    assert h["quiet"] == 0                                                   # 65 s: not yet "no trade"
    e.clock = ts(10, 2, 30)
    assert e.feed_health()["quiet"] == 39
    e.clock = ts(9, 15, 10)                                                  # the open: the pre-open's quiet is fine
    e.last_packet_clock = ts(9, 7, 55)
    for s in e.eqs:
        s.trade_ts = 0.0
    assert e.feed_health()["state"] == "ok"
    e.clock = ts(16, 10)
    assert e.feed_health()["state"] == "idle"


def test_engine_will_not_lock_on_a_stalled_feed_and_logs_the_picks_in_the_ledger(monkeypatch, tmp_path):
    from td.analytics import intraday as rk
    an, e = _engine(monkeypatch, tmp_path)
    e.ledger.start_day(DAY.isoformat())
    e.rows = rk.rank(e.eqs, {}, 0.0, 15.0, {}, e.cfg)
    e.clock = ts(9, 30, 5)
    e.feed = {"state": "stalled"}
    asyncio.run(e.maybe_lock())
    assert not e.top.get("locked") and not e.top.get("missed")
    e.feed = {"state": "ok"}
    asyncio.run(e.maybe_lock())
    assert e.top["locked"] and e.top["long"]
    kinds = {s["kind"] for s in e.ledger.signals}
    assert "top5_long" in kinds and all(s["m"] == pytest.approx(15.08, abs=0.01) for s in e.ledger.signals)


def test_engine_ledger_step_logs_scans_and_publishes_the_report(monkeypatch, tmp_path):
    from td.services import gateway as gw
    an, e = _engine(monkeypatch, tmp_path, n=10)
    e.ledger.start_day(DAY.isoformat())
    e.feed = {"state": "ok"}
    e.clock = ts(10, 0)
    e.rows = [_row(sym=s.symbol) for s in e.eqs]
    for s in e.eqs:
        s.bars = _bars([(100, 100.3, 99.9, 100.2)] * 46)
    asyncio.run(e.ledger_step(datetime.fromtimestamp(e.clock, IST), "OPEN"))
    assert len(e.ledger.signals) == 60
    today = bus.loads(asyncio.run(e.r.get(an.KEY_EDGE_TODAY)))
    assert today["day"] == DAY.isoformat() and len(today["signals"]) == 60
    e.clock = ts(15, 31)
    for s in e.eqs:
        s.bars = _bars([(100, 100.3, 99.9, 100.2)] * 375)
    asyncio.run(e.ledger_step(datetime.fromtimestamp(e.clock, IST), "POST_CLOSE"))
    assert all(s["done"] for s in e.ledger.signals) and (tmp_path / "ledger" / f"{DAY.isoformat()}.json").exists()
    asyncio.run(e.refresh_edge())
    rep = bus.loads(asyncio.run(e.r.get(an.KEY_EDGE_REPORT)))
    assert rep["days"] == 1 and rep["kinds"]["breakout"]["whole"]["n"] == 10
    assert rep["kinds"]["breakout"]["verdict"] == "collecting"

    from fastapi.testclient import TestClient
    monkeypatch.setattr(gw.bus, "connect", lambda *a, **k: e.r)
    monkeypatch.setattr(gw, "Lake", lambda *a, **k: None)
    monkeypatch.setattr(settings, "session_secret", "")
    monkeypatch.setattr(settings, "access_keys", "")
    monkeypatch.setattr(settings, "admin_user", "")
    monkeypatch.setattr(settings, "admin_password", "")
    with TestClient(gw.app, client=("127.0.0.1", 5000)) as c:
        got = c.get("/api/edge").json()
        assert got["report"]["days"] == 1 and len(got["today"]["signals"]) == 60 and "breakout" in got["ideas"]


def test_tape_endpoint_serves_the_ladder(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from td.services import gateway as gw
    r = fakeredis.aioredis.FakeRedis()
    t = Tape()
    for k in range(40):
        t.add(100 + 0.05 * (k % 3), 10, 5, 1000.0 + k)
    asyncio.run(r.set(bus.KEY_UNIVERSE, bus.dumps([{"symbol": "AAA", "sid": 7, "key": 7, "kind": "EQ",
                                                    "underlying": "AAA", "seg": "NSE_EQ"}])))
    asyncio.run(r.set("td:flow:7", bus.dumps({"day": DAY.isoformat(), "tape": t.state(), "vol": 800})))
    monkeypatch.setattr(gw.bus, "connect", lambda *a, **k: r)
    monkeypatch.setattr(gw, "Lake", lambda *a, **k: None)
    monkeypatch.setattr(settings, "session_secret", "")
    monkeypatch.setattr(settings, "access_keys", "")
    monkeypatch.setattr(settings, "admin_user", "")
    monkeypatch.setattr(settings, "admin_password", "")
    with TestClient(gw.app, client=("127.0.0.1", 5000)) as c:
        got = c.get("/api/tape/AAA").json()
    assert got["day"] == DAY.isoformat() and got["summary"]["buy_pct"] is not None
    assert got["profile"][0][0] > got["profile"][-1][0] and got["cvd"][-1][1] == got["bought"] - got["sold"]


def test_depth_and_cas_sockets_have_no_breadth_watchdog():
    async def h(pkts):
        pass
    assert feeds.MarketFeedManager([feeds.Sub("NSE_EQ", 1)], h).max_connections >= 1
    assert feeds.Depth20Feed([feeds.Sub("NSE_EQ", 1)], h)._conn.watch is False
    assert feeds.CasFeed([feeds.Sub("NSE_EQ", 1)], h)._conn.watch is False


def test_a_closure_reads_closed_even_when_the_feed_is_stalled(monkeypatch, tmp_path):
    from td.analytics import intraday as rk
    an, e = _engine(monkeypatch, tmp_path)
    for s in e.eqs:
        s.ltp = s.pc                                                         # nothing traded since yesterday
    e.rows = rk.rank(e.eqs, {}, 0.0, 15.0, {}, e.cfg)
    e.clock = ts(9, 30, 5)
    e.feed = {"state": "stalled"}
    asyncio.run(e.maybe_lock())
    assert "no trading" in e.top.get("closed", "")


def test_live_day_replaces_a_replayed_one_and_evaluation_is_fast(tmp_path):
    import time as _t
    bf = lg.Ledger(tmp_path, src="backfill")
    bf.start_day(DAY.isoformat())
    bf.detect([_row()], 30.0, ts(9, 45), {})
    bf.save()
    live = lg.Ledger(tmp_path)
    live.start_day(DAY.isoformat())
    assert live.signals == [] and live.detect([_row()], 31.0, ts(9, 46), {})
    rows = [_row(sym=f"S{i}") for i in range(100)]
    big = lg.Ledger(tmp_path / "big")
    big.start_day(DAY.isoformat())
    big.detect(rows, 30.0, ts(9, 45), {})
    bars = {f"S{i}": _bars([(100, 100.3, 99.9, 100.2)] * 375) for i in range(100)}
    t0 = _t.perf_counter()
    big.update(bars, 375, True)
    assert len(big.signals) == 600 and _t.perf_counter() - t0 < 2.0
