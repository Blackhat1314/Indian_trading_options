"""OUTCOME LEDGER — what the price did after every idea the system showed, so each idea is judged on evidence.

Ideas logged
  top5_long / top5_short   the 09:30 TOP5 picks (entry at the lock, the pick's own stop and target)
  nn_long / nn_short       the 09:30 neural picks, when the model is installed
  breakout … sb            the Ideas scans (the same rules as the Basic view's "Ready-made ideas"): a stock is logged
                           the first time each day it qualifies, at its price then, with the idea's side

Per idea (directional %, positive = the idea's way)
  ret_5 / 15 / 30 / 60   the move N minutes after the signal (None when that falls after 15:30)
  ret_close              the move to the session's last price
  mfe / mae              best / worst move before the close
  first                  "T1" or "STOP": which reference level traded first (None: neither by the close)
  ctl_*                  the same for a CONTROL trade: the same stock, side and risk, entered at the open of a random
                         later minute of the same session. Beating zero is not enough — an idea earns its keep only by
                         beating that control, which strips out the day's drift and the shape of the price path.

Conservative conventions (so the report never flatters an idea)
  * only minute bars that start at or after the signal count (the signal's own minute mixes in earlier prices)
  * a minute that touches both the target and the stop counts as the stop
  * a horizon with no bar within 3 minutes of its time stays empty, never filled with a later price
  * returns in the report are net of a 0.06% round trip; standard errors are clustered by day (ideas fire in bunches
    on the same day, so counting them as independent would overstate the evidence)

Decay: a weekly series per idea and a verdict comparing the last 4 weeks with the whole window —
  holding (clearly beats its control now) · weakening · fading (it did, it no longer does) · no edge · unclear ·
  collecting (too few days yet).
"""
from __future__ import annotations

import bisect
import json
import logging
import math
import random
import zlib
from datetime import date, timedelta
from pathlib import Path

from .tape import agrees

log = logging.getLogger("td.ledger")

SESSION = 375
HORIZONS = (5, 15, 30, 60)
COST_PCT = 0.06            # round trip, % of price
LIQUID_CR = 5.0            # the Ideas scans' liquidity floor (₹ crore traded today)
OI_BUILD_PCT = 1.0         # the futures ideas need open interest up at least this much (near + next month)
RISK_ATR = 0.5             # a scan's reference stop: half a daily ATR away …
RISK_MIN_PCT = 0.25        # … but at least 0.25% of the price
TARGET_R = 1.5             # target = 1.5 × the risk
LATE_BARS = 3              # a horizon price must come from a bar at most this many minutes before the horizon
CTL_LAST = 360             # the control enters at a random minute up to 15:15
RECENT_WEEKS = 4
MIN_RECENT_DAYS = 8
MIN_RECENT_N = 30

IDEAS: dict[str, dict] = {
    "top5_long": {"name": "09:30 pick · long", "group": "picks"},
    "top5_short": {"name": "09:30 pick · short", "group": "picks"},
    "nn_long": {"name": "Neural 09:30 · long", "group": "picks"},
    "nn_short": {"name": "Neural 09:30 · short", "group": "picks"},
    "breakout": {"name": "Breaking out today", "group": "scans"},
    "breakdown": {"name": "Breaking down today", "group": "scans"},
    "volume": {"name": "Volume rocketing", "group": "scans", "note": "side = the direction of the day's move"},
    "strong": {"name": "Beating the market", "group": "scans"},
    "weak": {"name": "Lagging the market", "group": "scans", "note": "logged as a short: does the weakness last?"},
    "gaphold": {"name": "Gap up holding", "group": "scans"},
    "vwap": {"name": "Buyers in control", "group": "scans"},
    "news": {"name": "In the news", "group": "scans", "note": "side = the headline's tone"},
    "lb": {"name": "Futures: bets on a rise", "group": "scans"},
    "sb": {"name": "Futures: bets on a fall", "group": "scans"},
}

VERDICT_TEXT = {
    "holding": "Clearly beating random timing over the last 4 weeks.",
    "weakening": "It used to beat random timing; lately it trails it, not yet clearly.",
    "fading": "It used to beat random timing; over the last 4 weeks it clearly doesn't. It may have stopped working.",
    "no edge": "Has not beaten random timing over the whole record.",
    "unclear": "Within noise: not clearly better or worse than random timing.",
    "collecting": "Too few days yet to judge.",
}


def _sgn(x: float) -> int:
    return 1 if x > 0 else -1 if x < 0 else 0


def scan_sides(r: dict, minute: float, or_minutes: int = 15) -> list[tuple[str, int]]:
    """The Ideas scans a ranking row qualifies for right now, with each idea's side (+1 long / −1 short)."""
    if not (r.get("ltp") or 0) > 0 or (r.get("turnover") or 0) < LIQUID_CR:
        return []
    out: list[tuple[str, int]] = []
    chg, rvol = r.get("chg") or 0.0, r.get("rvol") or 0.0
    orb = r.get("orb") or 0.0
    if minute >= or_minutes and orb >= 1 and chg > 0 and rvol >= 1.2:
        out.append(("breakout", 1))
    if minute >= or_minutes and orb <= -1 and chg < 0 and rvol >= 1.2:
        out.append(("breakdown", -1))
    if rvol >= 2 and chg:
        out.append(("volume", _sgn(chg)))
    resid = r.get("resid") or 0.0
    if resid > 1:
        out.append(("strong", 1))
    elif resid < -1:
        out.append(("weak", -1))
    if (r.get("gap") or 0.0) >= 1 and r["ltp"] > (r.get("open") or 0.0) > 0:
        out.append(("gaphold", 1))
    if (r.get("vwap_atr") or 0.0) > 0.3 and chg > 0:
        out.append(("vwap", 1))
    if r.get("headline") and _sgn(r.get("news") or 0.0):
        out.append(("news", _sgn(r["news"])))
    tag, oic = r.get("oi_tag"), r.get("oi_chg") or 0.0
    if tag == "LB" and oic >= OI_BUILD_PCT:
        out.append(("lb", 1))
    elif tag == "SB" and oic >= OI_BUILD_PCT:
        out.append(("sb", -1))
    return out


def ref_levels(entry: float, side: int, atr: float) -> tuple[float, float]:
    """A scan's reference stop and target: risk = max(0.5 daily ATR, 0.25% of the price); target 1.5R."""
    risk = max(RISK_ATR * (atr or 0.0), entry * RISK_MIN_PCT / 100)
    return round(entry - side * risk, 2), round(entry + side * TARGET_R * risk, 2)


def control_minute(sig_id: str, m0: float) -> int | None:
    """A random later minute of the same session, fixed by the signal's id (re-running gives the same control)."""
    lo = int(math.floor(m0)) + 1
    if lo > CTL_LAST:
        return None
    return random.Random(zlib.crc32(sig_id.encode())).randint(lo, CTL_LAST)


# --------------------------------------------------------------------------- outcome of one idea
def _dret(side: int, entry: float, px: float | None) -> float | None:
    if px is None or not entry:
        return None
    return round((px / entry - 1) * 100 * side, 3)


def _price_at(bars: list[tuple[int, list]], keys: list[int], t: float) -> float | None:
    """Close of the last minute bar that ENDED by time t (session minutes), if it is at most LATE_BARS old."""
    k_max = int(math.floor(t)) - 1
    i = bisect.bisect_right(keys, k_max) - 1
    if i < 0 or keys[i] < k_max - LATE_BARS:
        return None
    return bars[i][1][3]


def _path(bars: list[tuple[int, list]], keys: list[int], k_from: int, side: int, entry: float, stop: float,
          target: float):
    """MFE / MAE (%) and the first level touched over bars k >= k_from."""
    hi = lo = None
    first = first_m = None
    for k, b in bars[bisect.bisect_left(keys, k_from):]:
        h, l = b[1], b[2]
        hi = h if hi is None else max(hi, h)
        lo = l if lo is None else min(lo, l)
        if first is None:
            best, worst = (h, l) if side > 0 else (l, h)
            if stop and side * (worst - stop) <= 0:
                first, first_m = "STOP", k
            elif target and side * (best - target) >= 0:
                first, first_m = "T1", k
    if hi is None:
        return None, None, None, None
    best, worst = (hi, lo) if side > 0 else (lo, hi)
    return _dret(side, entry, best), _dret(side, entry, worst), first, first_m


def sorted_bars(bars_map: dict[int, list] | list[tuple[int, list]]) -> list[tuple[int, list]]:
    if isinstance(bars_map, dict):
        return sorted((int(k), b) for k, b in bars_map.items() if 0 <= int(k) < SESSION)
    return [(int(k), b) for k, b in bars_map if 0 <= int(k) < SESSION]


def evaluate(sig: dict, bars_map: dict[int, list] | list[tuple[int, list]], now_m: float, closed: bool) -> dict:
    """The idea's outcome so far from the stock's minute bars ({minute: [o, h, l, c, v]}, or that as a sorted list
    of (minute, bar)). Pure: returns the fields."""
    bars = sorted_bars(bars_map)
    keys = [k for k, _ in bars]
    side, entry, m0 = sig["side"], sig["entry"], float(sig["m"])
    out: dict = {}
    for h in HORIZONS:
        t = m0 + h
        out[f"ret_{h}"] = None if t > SESSION or t > now_m else _dret(side, entry, _price_at(bars, keys, t))
    out["ret_close"] = _dret(side, entry, _price_at(bars, keys, SESSION)) if closed else None
    k0 = int(math.ceil(m0 - 1e-9))          # the first bar that starts at or after the signal
    out["mfe"], out["mae"], out["first"], out["first_m"] = _path(bars, keys, k0, side, entry,
                                                                 sig.get("stop") or 0, sig.get("target") or 0)
    out["last"] = _dret(side, entry, bars[-1][1][3]) if bars and bars[-1][0] >= k0 else None
    # the control: same stock, side and % risk, entered at the open of minute ctl_m
    km = sig.get("ctl_m")
    ctl = {"ctl_entry": None, "ctl_close": None, "ctl_first": None, **{f"ctl_{h}": None for h in HORIZONS}}
    if km is not None and km <= now_m:
        j = bisect.bisect_left(keys, km)
        cb = bars[j] if j < len(bars) and bars[j][0] <= km + LATE_BARS else None
        if cb is not None:
            ce = cb[1][0]
            rs = abs(entry - (sig.get("stop") or entry)) / entry if entry else 0
            rt = abs((sig.get("target") or entry) - entry) / entry if entry else 0
            cstop = ce * (1 - side * rs) if rs else 0
            ctgt = ce * (1 + side * rt) if rt else 0
            ctl["ctl_entry"] = round(ce, 2)
            for h in HORIZONS:
                t = cb[0] + h
                ctl[f"ctl_{h}"] = None if t > SESSION or t > now_m else _dret(side, ce, _price_at(bars, keys, t))
            ctl["ctl_close"] = _dret(side, ce, _price_at(bars, keys, SESSION)) if closed else None
            ctl["ctl_first"] = _path(bars, keys, cb[0], side, ce, cstop, ctgt)[2]
    out.update(ctl)
    out["done"] = bool(closed)
    return out


# --------------------------------------------------------------------------- the day's book
class Ledger:
    """Today's ideas: detection (first time per idea, stock and day), evaluation and the day file."""

    def __init__(self, root: Path | str, src: str = "live"):
        self.root = Path(root)
        self.src = src               # "live", or "backfill" for ideas replayed from history (research/ledger_backfill.py)
        self.day = ""
        self.signals: list[dict] = []
        self.seen: set[tuple[str, str]] = set()
        self.dirty = False

    def path(self, day: str) -> Path:
        return self.root / f"{day}.json"

    def start_day(self, day: str) -> None:
        self.day = day
        self.signals = load_day(self.root, day)
        if self.src == "live" and self.signals and all(s.get("src") == "backfill" for s in self.signals):
            self.signals = []           # a replay of a day the live worker is now running: live replaces it
        self.seen = {(s["kind"], s["symbol"]) for s in self.signals}
        self.dirty = False

    def _add(self, kind: str, r: dict, side: int, clock: float, minute: float, entry: float, stop: float,
             target: float, tape: dict | None) -> dict | None:
        key = (kind, r["symbol"])
        if key in self.seen or not entry:
            return None
        self.seen.add(key)
        sid = f"{self.day}:{kind}:{r['symbol']}"
        sig = {"id": sid, "day": self.day, "kind": kind, "symbol": r["symbol"], "sector": r.get("sector", ""),
               "side": side, "ts": round(clock, 1), "m": round(minute, 2), "entry": round(entry, 2),
               "stop": stop, "target": target, "rvol": r.get("rvol"), "chg": r.get("chg"),
               "buy_pct": (tape or {}).get("buy_pct"), "flow": agrees(tape, side), "src": self.src,
               "ctl_m": control_minute(sid, minute)}
        self.signals.append(sig)
        self.dirty = True
        return sig

    def detect(self, rows: list[dict], minute: float, clock: float, tapes: dict[str, dict],
               or_minutes: int = 15) -> list[dict]:
        """Log every scan a row qualifies for for the first time today. `tapes`: symbol -> Tape.summary."""
        if not self.day or not 0 <= minute < SESSION:
            return []
        new = []
        for r in rows:
            for kind, side in scan_sides(r, minute, or_minutes):
                if (kind, r["symbol"]) in self.seen:
                    continue
                stop, target = ref_levels(r["ltp"], side, r.get("atr") or 0.0)
                s = self._add(kind, r, side, clock, minute, r["ltp"], stop, target, tapes.get(r["symbol"]))
                if s:
                    new.append(s)
        return new

    def add_picks(self, prefix: str, picks: list[dict], side: str, clock: float, minute: float,
                  tapes: dict[str, dict]) -> int:
        """The 09:30 picks (TOP5 or neural): entry, stop and target as the pick shows them."""
        sgn = 1 if side == "long" else -1
        n = 0
        for p in picks:
            if self._add(f"{prefix}_{side}", p, sgn, clock, minute, p.get("entry") or 0.0,
                         p.get("invalidation") or 0.0, p.get("target") or 0.0, tapes.get(p["symbol"])):
                n += 1
        return n

    def update(self, bars_by_symbol: dict[str, dict | list], now_m: float, closed: bool) -> None:
        """Follow every open idea. `bars_by_symbol`: symbol -> minute bars ({minute: bar} or a sorted list)."""
        ready = {sym: sorted_bars(b) for sym, b in bars_by_symbol.items()}
        for s in list(self.signals):
            if s.get("done"):
                continue
            bars = ready.get(s["symbol"])
            if bars is None:
                continue
            s.update(evaluate(s, bars, now_m, closed))
            self.dirty = True

    def save(self) -> None:
        if not self.day or not self.dirty:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.path(self.day).with_suffix(".tmp")
        tmp.write_text(json.dumps(self.signals, separators=(",", ":")))
        tmp.replace(self.path(self.day))
        self.dirty = False


def load_day(root: Path | str, day: str) -> list[dict]:
    p = Path(root) / f"{day}.json"
    if not p.exists():
        return []
    try:
        return json.loads(p.read_text())
    except Exception:
        log.exception("unreadable ledger file %s", p)
        return []


def load_history(root: Path | str, end: date, days: int = 182, include_end: bool = False) -> list[dict]:
    """Every finished idea in the last `days` calendar days before `end` (and on it with include_end)."""
    root = Path(root)
    if not root.exists():
        return []
    start = end - timedelta(days=days)
    out: list[dict] = []
    for p in sorted(root.glob("*.json")):
        try:
            d = date.fromisoformat(p.stem)
        except ValueError:
            continue
        if d < start or d > end or (d == end and not include_end):
            continue
        out.extend(s for s in load_day(root, p.stem) if s.get("done"))
    return out


# --------------------------------------------------------------------------- the report
def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def _r(x: float | None, nd: int = 3) -> float | None:
    return None if x is None or not math.isfinite(x) else round(x, nd)


def stats(sigs: list[dict], cost: float = COST_PCT) -> dict:
    """Net returns, the edge over the control (day-clustered), and how the reference levels played out."""
    closes = [s for s in sigs if s.get("ret_close") is not None]
    pairs = [s for s in closes if s.get("ctl_close") is not None]
    by_day: dict[str, list[float]] = {}
    for s in pairs:
        by_day.setdefault(s["day"], []).append(s["ret_close"] - s["ctl_close"])
    dm = [sum(v) / len(v) for v in by_day.values()]
    edge = _mean(dm)
    se = None
    if len(dm) >= 2:
        sd = math.sqrt(sum((x - edge) ** 2 for x in dm) / (len(dm) - 1))
        se = sd / math.sqrt(len(dm)) if sd > 0 else None
    firsts = [s.get("first") for s in closes]
    n_c = len(closes)
    out = {
        "n": len(sigs), "n_closed": n_c, "days": len({s["day"] for s in sigs}), "pair_days": len(dm),
        "net_close": _r(_mean([s["ret_close"] - cost for s in closes])),
        "ctl_net_close": _r(_mean([s["ctl_close"] - cost for s in pairs])),
        "edge": _r(edge), "se": _r(se), "t": _r(edge / se, 2) if edge is not None and se else None,
        "win_close": _r(sum(1 for s in closes if s["ret_close"] - cost > 0) / n_c * 100, 1) if n_c else None,
        "t1": _r(firsts.count("T1") / n_c * 100, 1) if n_c else None,
        "stop": _r(firsts.count("STOP") / n_c * 100, 1) if n_c else None,
        "mfe": _r(_mean([s["mfe"] for s in closes if s.get("mfe") is not None])),
        "mae": _r(_mean([s["mae"] for s in closes if s.get("mae") is not None])),
    }
    for h in HORIZONS:
        xs = [s[f"ret_{h}"] - cost for s in sigs if s.get(f"ret_{h}") is not None]
        out[f"net_{h}"] = _r(_mean(xs))
    return out


def verdict(whole: dict, recent: dict) -> str:
    if recent["pair_days"] < MIN_RECENT_DAYS or recent["n_closed"] < MIN_RECENT_N or not recent.get("se"):
        return "collecting"
    z = recent["edge"] / recent["se"]
    w_edge = whole.get("edge") or 0.0
    if z >= 2:
        return "holding"
    if z <= -2:
        return "fading" if w_edge > 0 else "no edge"
    if z <= -1 and w_edge > 0:
        return "weakening"
    if whole.get("se") and whole["pair_days"] >= 2 * MIN_RECENT_DAYS and w_edge / whole["se"] < 1:
        return "no edge"
    return "unclear"


def _week(day: str) -> str:
    d = date.fromisoformat(day)
    return (d - timedelta(days=d.weekday())).isoformat()


def _bucket(m: float) -> str:
    if m < 45:
        return "09:15–10:00"
    if m < 135:
        return "10:00–11:30"
    if m < 255:
        return "11:30–13:30"
    return "13:30–15:30"


FLOW_LABEL = {1: "flow agreed", 0: "flow balanced", -1: "flow against", None: "no flow reading"}


def report(history: list[dict], end: date, cost: float = COST_PCT) -> dict:
    """The edge report over the finished ideas in `history`, as of `end` (exclusive): per idea the whole window, the
    last RECENT_WEEKS weeks, a weekly series, the verdict and breakdowns by time of day and by tape flow."""
    by_kind: dict[str, list[dict]] = {}
    for s in history:
        by_kind.setdefault(s["kind"], []).append(s)
    cut = (end - timedelta(weeks=RECENT_WEEKS)).isoformat()
    kinds = {}
    for kind, meta in IDEAS.items():
        sigs = by_kind.get(kind, [])
        whole = stats(sigs, cost)
        recent = stats([s for s in sigs if s["day"] >= cut], cost)
        weeks: dict[str, list[dict]] = {}
        for s in sigs:
            weeks.setdefault(_week(s["day"]), []).append(s)
        weekly = []
        for w in sorted(weeks):
            st = stats(weeks[w], cost)
            weekly.append({"week": w, "n": st["n"], "days": st["days"], "edge": st["edge"],
                           "net_close": st["net_close"], "t1": st["t1"]})
        by_time: dict[str, list[dict]] = {}
        by_flow: dict[str, list[dict]] = {}
        for s in sigs:
            by_time.setdefault(_bucket(float(s["m"])), []).append(s)
            by_flow.setdefault(FLOW_LABEL.get(s.get("flow"), "no flow reading"), []).append(s)
        v = verdict(whole, recent)
        kinds[kind] = {**meta, "whole": whole, "recent": recent, "weekly": weekly, "verdict": v,
                       "verdict_text": VERDICT_TEXT[v],
                       "by_time": {k: stats(x, cost) for k, x in sorted(by_time.items())},
                       "by_flow": {k: stats(x, cost) for k, x in by_flow.items()}}
    days = sorted({s["day"] for s in history})
    return {"as_of": end.isoformat(), "cost_pct": cost, "recent_weeks": RECENT_WEEKS, "days": len(days),
            "first_day": days[0] if days else None, "last_day": days[-1] if days else None,
            "sources": sorted({s.get("src", "live") for s in history}), "kinds": kinds}
