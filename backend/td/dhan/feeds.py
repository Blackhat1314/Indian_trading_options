"""Dhan websocket clients: live market feed, 20-level depth, CAS (closing auction).

One `MarketFeedManager` shards the subscription list across up to 5 connections
(5,000 instruments each, 100 per subscribe message) and reconnects with backoff.
Parsed packets are handed to an async callback in batches. The URL (it carries the access token)
is built on every connect, and an open socket is closed when the token keeper swaps the token, so the
feeds move to a renewed token within seconds.

A socket can stay open while the feed behind it dies: no close, no error, just fewer and fewer ticks (or none).
`async for` would then wait forever while every screen shows the last prices as live. So while NSE is open a
watchdog counts how many of the connection's instruments ticked in the last minute and drops the socket when that
breadth collapses (`Breadth.dead`). Each reconnect that brings nothing back waits longer before it is judged again
(45 s, 90 s, 180 s, then every 5 minutes), so a real exchange halt is not hammered.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from ..config import settings
from ..timeutil import MARKET_OPEN, at, now_ist, phase
from . import constants as C
from .parser import parse_cas, parse_depth, parse_market_feed

log = logging.getLogger("td.dhan.feed")

PacketHandler = Callable[[list[dict]], Awaitable[None]]
TOKEN_POLL = 5.0          # s, how often an open socket checks whether the access token changed
WATCH_EVERY = 10.0        # s, how often the watchdog judges an open socket (market hours only)
WATCH_WINDOW = 60.0       # s, an instrument is "active" if it ticked within this
WATCH_DEAD_FRAC = 0.10    # dead when fewer than this share of the day's best breadth still ticks …
WATCH_MIN_PEAK = 10       # … once at least this many instruments have ticked together today (else: none at all)
WATCH_GRACE = (45.0, 90.0, 180.0, 300.0)   # s after a (re)connect before judging; longer after each futile one
WATCH_SETTLE = 90.0       # s after 09:15 before the first judgement (nothing ticks between 09:08 and 09:15)


def _auth_url(base: str, version: bool = False) -> str:
    v = "version=2&" if version else ""
    return f"{base}?{v}token={settings.dhan_access_token}&clientId={settings.dhan_client_id}&authType=2"


@dataclass
class Sub:
    segment: str          # e.g. "NSE_EQ"
    security_id: int
    mode: int = C.REQ_SUB_QUOTE   # 15 ticker / 17 quote / 21 full


@dataclass
class FeedStats:
    connected: int = 0
    messages: int = 0
    packets: int = 0
    reconnects: int = 0
    last_error: str = ""
    per_conn: dict = field(default_factory=dict)
    silent_reconnects: int = 0          # sockets the watchdog dropped because the feed behind them had died
    last_packet: float = 0.0            # wall time of the last parsed packet (any connection)
    breadth: dict = field(default_factory=dict)     # conn idx -> [active in the last minute, today's best, subs]


def market_open_settled() -> bool:
    """NSE is in its continuous session and has been for WATCH_SETTLE seconds (judging at 09:15:00 would see the
    pre-open's silence)."""
    now = now_ist()
    return phase(now) == "OPEN" and (now - at(now.date(), MARKET_OPEN)).total_seconds() >= WATCH_SETTLE


class Breadth:
    """Which of a connection's instruments ticked recently, and whether so few still do that the socket is dead.

    The test is breadth, not "any tick at all": a dying feed can trickle one instrument while the rest go quiet.
    Dead = none ticked in the last minute, or fewer than WATCH_DEAD_FRAC of the most that ticked together earlier
    today (so a thin universe is not held to a large one's standard)."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self.clock = clock
        self.seen: dict[tuple, float] = {}
        self.peak = 0
        self.day = ""

    def saw(self, key: tuple, t: float | None = None) -> None:
        self.seen[key] = self.clock() if t is None else t

    def active(self, now: float | None = None) -> int:
        now = self.clock() if now is None else now
        return sum(1 for t in self.seen.values() if now - t <= WATCH_WINDOW)

    def judge(self, day: str, now: float | None = None) -> tuple[bool, int, int]:
        """(dead, active, today's peak). Call only while the market is open and the socket is past its grace."""
        if day != self.day:
            self.day, self.peak = day, 0
        a = self.active(now)
        dead = a == 0 or (self.peak >= WATCH_MIN_PEAK and a < WATCH_DEAD_FRAC * self.peak)
        if not dead:
            self.peak = max(self.peak, a)
        return dead, a, self.peak


def _scrub(text: str, token: str) -> str:
    return text.replace(token, "***") if token else text


def _sub_messages(subs: list[Sub]) -> list[str]:
    msgs = []
    by_mode: dict[int, list[Sub]] = {}
    for s in subs:
        by_mode.setdefault(s.mode, []).append(s)
    for mode, items in by_mode.items():
        for i in range(0, len(items), C.MAX_INSTRUMENTS_PER_MESSAGE):
            batch = items[i:i + C.MAX_INSTRUMENTS_PER_MESSAGE]
            msgs.append(json.dumps({
                "RequestCode": mode,
                "InstrumentCount": len(batch),
                "InstrumentList": [{"ExchangeSegment": s.segment, "SecurityId": str(s.security_id)} for s in batch],
            }))
    return msgs


class _Conn:
    def __init__(self, idx: int, url: str | Callable[[], str], subs: list[Sub], handler: PacketHandler,
                 stats: FeedStats, parser=parse_market_feed, watch: bool = True):
        self.idx = idx
        self.url = url              # a factory: called on every (re)connect, so a renewed token is used
        self.subs = subs
        self.handler = handler
        self.stats = stats
        self.parser = parser
        self._stop = asyncio.Event()
        self._rotated = False
        self._silent = False         # the watchdog closed the socket: the feed behind it had died
        self.breadth = Breadth()
        self.grace_step = 0          # index into WATCH_GRACE; grows with each reconnect that brings nothing back
        self.market_open: Callable[[], bool] = market_open_settled
        self.watch = watch           # the breadth watchdog (market feed only: depth / CAS packets carry no trades)

    async def _watch_token(self, ws, used: str) -> None:
        while True:
            await asyncio.sleep(TOKEN_POLL)
            if settings.dhan_access_token != used:
                log.info("feed[%d] access token renewed — reconnecting", self.idx)
                self._rotated = True
                with contextlib.suppress(Exception):
                    await ws.close(code=1000, reason="token renewed")
                return

    async def _watchdog(self, ws, since: float) -> None:
        """Drop the socket when its breadth collapses during market hours (see Breadth)."""
        grace = WATCH_GRACE[min(self.grace_step, len(WATCH_GRACE) - 1)]
        while True:
            await asyncio.sleep(WATCH_EVERY)
            if not self.market_open():
                continue
            now = self.breadth.clock()
            if now - since < grace:
                continue
            dead, active, peak = self.breadth.judge(now_ist().date().isoformat(), now)
            self.stats.breadth[self.idx] = [active, peak, len(self.subs)]
            if not dead:
                self.grace_step = 0              # this connection works: the next reconnect is judged quickly again
                continue
            self._silent = True
            self.grace_step += 1
            self.stats.silent_reconnects += 1
            self.stats.last_error = (f"conn {self.idx}: silent feed — {active} of {len(self.subs)} instruments ticked "
                                     f"in the last minute (today's best {peak}); reconnecting")
            log.warning("feed[%d] %s", self.idx, self.stats.last_error)
            with contextlib.suppress(Exception):
                await ws.close(code=4000, reason="silent feed")
            return

    async def run(self):
        backoff = 1.0
        while not self._stop.is_set():
            used = settings.dhan_access_token
            url = self.url() if callable(self.url) else self.url
            watch: asyncio.Task | None = None
            dog: asyncio.Task | None = None
            try:
                async with connect(url, max_size=2 ** 22, ping_interval=None,
                                   open_timeout=15, close_timeout=5) as ws:
                    if callable(self.url):
                        watch = asyncio.create_task(self._watch_token(ws, used))
                    if self.watch:
                        dog = asyncio.create_task(self._watchdog(ws, self.breadth.clock()))
                    self.stats.connected += 1
                    self.stats.per_conn[self.idx] = "up"
                    for msg in _sub_messages(self.subs):
                        await ws.send(msg)
                    backoff = 1.0
                    log.info("feed[%d] connected, %d instruments", self.idx, len(self.subs))
                    async for raw in ws:
                        if isinstance(raw, str):
                            continue
                        self.stats.messages += 1
                        pkts = self.parser(raw)
                        if pkts:
                            self.stats.packets += len(pkts)
                            self.stats.last_packet = time.time()
                            seen = self.breadth.clock()
                            for p in pkts:
                                if p.get("t") == "disconnect":
                                    self.stats.last_error = f"server disconnect: {p.get('msg', p)}"
                                    log.warning("feed[%d] %s", self.idx, self.stats.last_error)
                                elif p.get("ltp"):
                                    self.breadth.saw((p.get("seg"), p.get("sid")), seen)
                            await self.handler(pkts)
            except (ConnectionClosed, OSError, asyncio.TimeoutError) as e:
                self.stats.last_error = f"conn {self.idx}: {type(e).__name__}: {_scrub(str(e), used)}"
            except Exception as e:  # pragma: no cover - defensive
                self.stats.last_error = f"conn {self.idx}: {type(e).__name__}: {_scrub(str(e), used)}"
                if used and used in str(e):              # e.g. an invalid-URI error quoting the URL
                    log.error("feed[%d] error: %s", self.idx, self.stats.last_error)
                else:
                    log.exception("feed[%d] error", self.idx)
            finally:
                for t in (watch, dog):
                    if t:
                        t.cancel()
                if self.stats.per_conn.get(self.idx) == "up":
                    self.stats.connected = max(0, self.stats.connected - 1)
                self.stats.per_conn[self.idx] = "down"
            if self._stop.is_set():
                break
            self.stats.reconnects += 1
            if self._rotated:                            # not a failure: reconnect at once with the new token
                self._rotated = False
                backoff = 1.0
                continue
            if self._silent:                             # the socket was alive but empty: a fresh one at once
                self._silent = False
                backoff = 1.0
                await asyncio.sleep(1.0 + random.random())
                continue
            await asyncio.sleep(backoff + random.random())
            backoff = min(backoff * 2, 30)

    def stop(self):
        self._stop.set()


class MarketFeedManager:
    """Shards subscriptions over ≤5 websocket connections (Dhan limit per user)."""

    def __init__(self, subs: list[Sub], handler: PacketHandler, max_connections: int = 4):
        # keep one of the 5 allowed sockets free for depth/CAS feeds
        self.subs = subs
        self.handler = handler
        self.max_connections = max(1, min(max_connections, C.MAX_CONNECTIONS))
        self.stats = FeedStats()
        self._conns: list[_Conn] = []

    def _url(self) -> str:
        return _auth_url(settings.dhan_feed_url, version=True)

    async def run(self):
        per = C.MAX_INSTRUMENTS_PER_CONNECTION
        shards = [self.subs[i:i + per] for i in range(0, len(self.subs), per)][: self.max_connections]
        dropped = len(self.subs) - sum(len(s) for s in shards)
        if dropped > 0:
            log.warning("feed: %d instruments exceed websocket capacity and were dropped", dropped)
        self._conns = [_Conn(i, self._url, shard, self.handler, self.stats) for i, shard in enumerate(shards)]
        await asyncio.gather(*(c.run() for c in self._conns))

    def stop(self):
        for c in self._conns:
            c.stop()


class Depth20Feed:
    """20-level order book for up to 50 instruments on one connection (NSE_EQ / NSE_FNO only)."""

    def __init__(self, subs: list[Sub], handler: PacketHandler):
        self.subs = subs[: C.DEPTH20_MAX_INSTRUMENTS]
        for s in self.subs:
            s.mode = C.REQ_SUB_DEPTH
        self.stats = FeedStats()
        self._conn = _Conn(90, lambda: _auth_url(settings.dhan_depth20_url), self.subs, handler, self.stats,
                           parser=lambda b: parse_depth(b, 20), watch=False)

    async def run(self):
        await self._conn.run()

    def stop(self):
        self._conn.stop()


class CasFeed:
    """Closing Auction Session feed (Pro plan). Request code 23 on the market-feed endpoint."""

    def __init__(self, subs: list[Sub], handler: PacketHandler):
        for s in subs:
            s.mode = C.REQ_SUB_DEPTH
        self.stats = FeedStats()
        self._conn = _Conn(91, lambda: _auth_url(settings.dhan_feed_url), subs, handler, self.stats, parser=parse_cas,
                           watch=False)

    async def run(self):
        await self._conn.run()

    def stop(self):
        self._conn.stop()
