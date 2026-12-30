import { create } from "zustand";
import type { Me } from "./auth";
import type { PaperSignals } from "./paper";
import { getPref, setPref } from "./storage";
import type {
  AlertFire, ChainSnap, Clock, FnoSnap, Instrument, Market, NewsItem, RankSnap, SwingSnap, TopSnap,
} from "./types";

export type Mode = "pro" | "basic";
export type BasicTab = "home" | "ideas" | "stock" | "practice" | "learn";
const BASIC_TABS: BasicTab[] = ["home", "ideas", "stock", "practice", "learn"];

export type DeskId = "intraday" | "market" | "fno" | "swing" | "news" | "alerts" | "geo" | "ai" | "screener" | "montecarlo" | "quant" | "neural" | "paper" | "edge";
const DESK_IDS: DeskId[] = ["intraday", "market", "fno", "swing", "news", "alerts", "geo", "ai", "screener", "montecarlo", "quant", "neural", "paper", "edge"];

export interface Toast { id: number; kind: "alert" | "event"; title: string; body: string; ts: number }

interface Quotes { ts: number; q: Record<string, [number, number, number, number, number]> }

export interface LiveState {
  conn: "connecting" | "open" | "closed" | "denied";
  connError: string;
  latencyMs: number | null;
  lastMsg: number;
  user: string;
  source: string;
  desk: DeskId;
  mode: Mode;                    // "basic" = the simplified view for beginners, "pro" = the terminal
  basicTab: BasicTab;
  basicScan: string;             // the Ideas scan open in Basic mode
  selected: string;              // selected symbol (equity)
  researchSymbol: string;        // the stock the research desks (AI, SCREENER, MONTE CARLO, QUANT) are on — any NSE stock
  chainName: string;
  universe: Instrument[];
  bySymbol: Record<string, Instrument>;
  clock: Clock | null;
  market: Market | null;
  rank: RankSnap | null;
  top: TopSnap | null;
  fno: FnoSnap | null;
  chains: Record<string, ChainSnap>;
  swing: SwingSnap | null;
  paper: PaperSignals | null;     // PAPER TRADE desk: today's paper-trading decisions + swing candidates (public)
  news: NewsItem[];
  quotes: Quotes | null;
  geo: Record<string, unknown>;    // geo:* snapshots keyed by topic
  toasts: Toast[];
  unreadAlerts: number;
  helpOpen: boolean;
  me: Me | null;
  setDesk: (d: DeskId) => void;
  setMode: (m: Mode) => void;
  setBasicTab: (t: BasicTab) => void;
  setBasicScan: (id: string) => void;
  openStock: (symbol: string) => void;     // Basic mode: the stock page for any NSE stock
  setMe: (m: Me) => void;
  select: (s: string) => void;
  setResearchSymbol: (s: string) => void;
  setChain: (n: string) => void;
  setUniverse: (u: Instrument[]) => void;
  ingest: (topic: string, data: unknown, event?: boolean) => void;
  dismiss: (id: number) => void;
  setConn: (c: LiveState["conn"], err?: string) => void;
  setHelp: (v: boolean) => void;
  clearUnread: () => void;
}

let toastId = 1;

export const useLive = create<LiveState>((set, get) => ({
  conn: "connecting",
  connError: "",
  latencyMs: null,
  lastMsg: 0,
  user: "",
  source: "",
  desk: DESK_IDS.includes(getPref("td.desk") as DeskId) ? (getPref("td.desk") as DeskId) : "intraday",  // SYSTEM moved to /admin
  mode: getPref("td.mode") === "basic" ? "basic" : "pro",
  basicTab: BASIC_TABS.includes(getPref("td.btab") as BasicTab) ? (getPref("td.btab") as BasicTab) : "home",
  basicScan: getPref("td.bscan") || "breakout",
  selected: getPref("td.sel") || "",
  researchSymbol: getPref("td.rsym") || getPref("td.sel") || "RELIANCE",
  chainName: getPref("td.chain") || "NIFTY",
  universe: [],
  bySymbol: {},
  clock: null,
  market: null,
  rank: null,
  top: null,
  fno: null,
  chains: {},
  swing: null,
  paper: null,
  news: [],
  quotes: null,
  geo: {},
  toasts: [],
  unreadAlerts: 0,
  helpOpen: false,
  me: null,
  setMe: (m) => set({ me: m }),
  setMode: (m) => {
    setPref("td.mode", m);
    set({ mode: m });
  },
  setBasicTab: (t) => {
    setPref("td.btab", t);
    set({ basicTab: t });
  },
  setBasicScan: (id) => {
    setPref("td.bscan", id);
    set({ basicScan: id });
  },
  openStock: (symbol) => {
    setPref("td.rsym", symbol);
    setPref("td.btab", "stock");
    set({ researchSymbol: symbol, basicTab: "stock" });
  },
  setDesk: (d) => {
    setPref("td.desk", d);
    set({ desk: d, ...(d === "alerts" ? { unreadAlerts: 0 } : {}) });
  },
  select: (s) => {
    setPref("td.sel", s);
    set({ selected: s });
  },
  setResearchSymbol: (s) => {
    setPref("td.rsym", s);
    set({ researchSymbol: s });
  },
  setChain: (n) => {
    setPref("td.chain", n);
    set({ chainName: n });
  },
  setUniverse: (u) => {
    const bySymbol: Record<string, Instrument> = {};
    for (const i of u) bySymbol[i.symbol] = i;
    set({ universe: u, bySymbol });
  },
  setConn: (c, err = "") => set({ conn: c, connError: err }),
  setHelp: (v) => set({ helpOpen: v }),
  clearUnread: () => set({ unreadAlerts: 0 }),
  dismiss: (id) => set({ toasts: get().toasts.filter((t) => t.id !== id) }),
  ingest: (topic, data, event) => {
    const now = Date.now() / 1000;
    const patch: Partial<LiveState> = { lastMsg: now };
    if (topic === "hello") {
      const d = data as { user: string; source: string };
      patch.user = d.user;
      patch.source = d.source;
    } else if (topic === "clock") patch.clock = data as Clock;
    else if (topic === "market") patch.market = data as Market;
    else if (topic === "rank") patch.rank = data as RankSnap;
    else if (topic === "top") patch.top = data as TopSnap;
    else if (topic === "fno") patch.fno = data as FnoSnap;
    else if (topic === "swing") patch.swing = data as SwingSnap;
    else if (topic === "paper") patch.paper = data as PaperSignals;
    else if (topic === "news") patch.news = (data as { items: NewsItem[] }).items;
    else if (topic === "quotes") patch.quotes = data as Quotes;
    else if (topic.startsWith("geo:")) patch.geo = { ...get().geo, [topic]: data };
    else if (topic.startsWith("chain:")) patch.chains = { ...get().chains, [topic.slice(6)]: data as ChainSnap };
    else if (topic === "pong") {
      const t = (data as { t: number }).t;
      patch.latencyMs = Math.max(0, Math.round((now - t) * 1000));
    } else if (event && (topic === "alert" || topic === "event")) {
      const isAlert = topic === "alert";
      const d = data as AlertFire & { kind?: string; msg?: string };
      const t: Toast = {
        id: toastId++, kind: isAlert ? "alert" : "event",
        title: isAlert ? `ALERT · ${d.symbol}` : (d.kind ?? "EVENT"),
        body: d.msg ?? "", ts: now,
      };
      patch.toasts = [...get().toasts, t].slice(-5);
      if (isAlert && get().desk !== "alerts") patch.unreadAlerts = get().unreadAlerts + 1;
      setTimeout(() => get().dismiss(t.id), isAlert ? 12000 : 7000);
    }
    set(patch);
  },
}));
