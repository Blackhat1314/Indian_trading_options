"""Order flow from the tape: who was aggressive on each traded lot (an estimate), the buy share, cumulative volume
delta (CVD) and volume at each price (point of control, value area).

Dhan's quote packets (equities are subscribed in QUOTE mode) carry the last trade price and the day's cumulative
volume, not the best bid / ask, so each lot is classified with the tick rule:

    traded above the previous trade → bought (someone lifted the offer)
    traded below                    → sold   (someone hit the bid)
    unchanged                       → the same side as the previous trade
    the first trade seen            → unknown

Volume per update is the rise in the day's volume.

Limits — read these before trusting it:
  * The feed is a stream of snapshots, not every print. When several trades land between two packets, the whole
    volume rise is booked to one side at the packet's price.
  * The tick rule gets more lots wrong than a quote rule would (published studies put it near 75–80% right on
    liquid stocks), and it is blind inside a price level.
  * It covers only the trading this process saw: `cov` is the share of the day's volume it classified. A restart
    keeps what was saved (see `state`); a late start leaves the morning unknown.
  * It is not a tested signal. The outcome ledger records, for every idea it logs, whether the flow agreed with the
    idea's side, so its value can be measured on live data before anyone gives it weight.
Resting book totals (total buy / sell quantity) are deliberately not used: they are the easiest numbers on the screen
to spoof, and the ranker already carries them as their own small factor (obi).
"""
from __future__ import annotations

import math

VA_SHARE = 0.70          # value area: the band of prices holding this share of the day's volume
MIN_SAMPLES = 20         # classified updates before buy % is shown


def bin_step(price: float) -> float:
    """Volume-at-price bin width: about 0.1% of the price, in whole 5-paise ticks (₹2,500 → ₹2.50)."""
    return max(0.05, round(price * 0.001 / 0.05) * 0.05)


def value_area(levels: dict[int, float], step: float, share: float = VA_SHARE) -> tuple[float, float, float] | None:
    """(POC, value-area low, value-area high) from {bin index: volume}. The POC is the busiest bin; the area grows
    from it one bin at a time toward the busier neighbour until it holds `share` of the volume."""
    if not levels:
        return None
    total = sum(levels.values())
    if total <= 0:
        return None
    keys = sorted(levels)
    poc_i = max(range(len(keys)), key=lambda i: (levels[keys[i]], -abs(i - len(keys) / 2)))
    lo = hi = poc_i
    held = levels[keys[poc_i]]
    while held < share * total and (lo > 0 or hi < len(keys) - 1):
        below = levels[keys[lo - 1]] if lo > 0 else -1
        above = levels[keys[hi + 1]] if hi < len(keys) - 1 else -1
        if above >= below:
            hi += 1
            held += above
        else:
            lo -= 1
            held += below
    return keys[poc_i] * step, keys[lo] * step, keys[hi] * step


class Tape:
    __slots__ = ("buy", "sell", "unk", "last_px", "last_dir", "n", "step", "vap", "mins", "since")

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.buy = self.sell = self.unk = 0
        self.last_px = 0.0
        self.last_dir = 0
        self.n = 0                              # classified updates
        self.step = 0.0
        self.vap: dict[int, list[int]] = {}     # price bin -> [bought, sold, unknown]
        self.mins: dict[int, list[int]] = {}    # session minute -> [bought, sold]
        self.since = 0.0                        # market time of the first classified trade

    # ------------------------------------------------------------------ update
    def add(self, px: float, dv: int, minute: int, clock: float) -> None:
        """One packet's traded volume `dv` at price `px` (session minute `minute`)."""
        if dv <= 0 or not px:
            return
        if self.last_px:
            d = 1 if px > self.last_px else -1 if px < self.last_px else self.last_dir
        else:
            d = 0
        if d > 0:
            self.buy += dv
        elif d < 0:
            self.sell += dv
        else:
            self.unk += dv
        if d:
            self.last_dir = d
            self.n += 1
            if not self.since:
                self.since = clock
            m = self.mins.get(minute)
            if m is None:
                self.mins[minute] = m = [0, 0]
            m[0 if d > 0 else 1] += dv
        self.last_px = px
        if not self.step:
            self.step = bin_step(px)
        cell = self.vap.get(round(px / self.step))
        if cell is None:
            self.vap[round(px / self.step)] = cell = [0, 0, 0]
        cell[0 if d > 0 else 1 if d < 0 else 2] += dv

    # ----------------------------------------------------------------- readings
    def summary(self, day_vol: float) -> dict:
        """buy_pct (None until MIN_SAMPLES), cvd (shares), cvd_pct (CVD as % of the classified volume), cov (% of the
        day's volume classified), poc / val / vah (₹)."""
        cl = self.buy + self.sell
        out = {"buy_pct": round(self.buy / cl * 100, 1) if cl and self.n >= MIN_SAMPLES else None,
               "cvd": int(self.buy - self.sell),
               "cvd_pct": round((self.buy - self.sell) / cl * 100, 1) if cl and self.n >= MIN_SAMPLES else None,
               "cov": round(min(100.0, cl / day_vol * 100), 1) if day_vol else 0.0,
               "poc": None, "val": None, "vah": None}
        va = value_area({k: sum(v) for k, v in self.vap.items()}, self.step) if self.step else None
        if va:
            out["poc"], out["val"], out["vah"] = (round(x, 2) for x in va)
        return out

    def profile(self) -> list[list]:
        """[[price, bought, sold, unknown], …], highest price first."""
        return [[round(k * self.step, 2), *v] for k, v in sorted(self.vap.items(), reverse=True)]

    def cvd_path(self) -> list[list[int]]:
        """[[minute, CVD at the end of that minute], …]."""
        out, run = [], 0
        for m in sorted(self.mins):
            b, s = self.mins[m]
            run += b - s
            out.append([m, run])
        return out

    # ------------------------------------------------------------- persistence
    def state(self) -> dict:
        return {"b": self.buy, "s": self.sell, "u": self.unk, "px": self.last_px, "d": self.last_dir, "n": self.n,
                "step": self.step, "since": self.since,
                "vap": [[k, *v] for k, v in self.vap.items()], "mins": [[m, *v] for m, v in self.mins.items()]}

    @classmethod
    def from_state(cls, d: dict | None) -> "Tape":
        t = cls()
        if not d:
            return t
        t.buy, t.sell, t.unk = int(d.get("b", 0)), int(d.get("s", 0)), int(d.get("u", 0))
        t.last_px, t.last_dir, t.n = float(d.get("px", 0.0)), int(d.get("d", 0)), int(d.get("n", 0))
        t.step, t.since = float(d.get("step", 0.0)), float(d.get("since", 0.0))
        t.vap = {int(r[0]): [int(x) for x in r[1:4]] for r in d.get("vap", [])}
        t.mins = {int(r[0]): [int(x) for x in r[1:3]] for r in d.get("mins", [])}
        return t


def agrees(summary: dict | None, side: int, margin: float = 5.0) -> int | None:
    """+1 when the flow leans the idea's way (buy % ≥ 50 + margin for a long, ≤ 50 − margin for a short), −1 when it
    leans against, 0 when it is balanced, None when there is no reading yet."""
    bp = (summary or {}).get("buy_pct")
    if bp is None or not math.isfinite(bp):
        return None
    lean = bp - 50.0
    if abs(lean) < margin:
        return 0
    return 1 if (lean > 0) == (side > 0) else -1
