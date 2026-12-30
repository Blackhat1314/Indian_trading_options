import { Suspense, lazy, useEffect, useState } from "react";
import { DeskBoundary } from "./components/DeskBoundary";
import { HelpModal, StatusBar, Tabs, Toasts, TopBar } from "./components/Frame";
import { Empty } from "./components/ui";
import { api, ApiError } from "./lib/api";
import { live } from "./lib/socket";
import { getMe, toLogin } from "./lib/auth";
import { useLive, type DeskId } from "./lib/store";
import type { Instrument } from "./lib/types";

const Intraday = lazy(() => import("./desks/Intraday"));
const Market = lazy(() => import("./desks/Market"));
const Fno = lazy(() => import("./desks/Fno"));
const Swing = lazy(() => import("./desks/Swing"));
const News = lazy(() => import("./desks/News"));
const Alerts = lazy(() => import("./desks/Alerts"));
const Geo = lazy(() => import("./desks/Geo"));
const AiAnalyst = lazy(() => import("./desks/AiAnalyst"));
const Screener = lazy(() => import("./desks/Screener"));
const MonteCarlo = lazy(() => import("./desks/MonteCarlo"));
const Quant = lazy(() => import("./desks/Quant"));
const Neural = lazy(() => import("./desks/Neural"));
const Paper = lazy(() => import("./desks/Paper"));
const Edge = lazy(() => import("./desks/Edge"));
const BasicApp = lazy(() => import("./basic/BasicApp"));

const BASE_TOPICS = ["clock", "market", "top", "quotes", "geo:risk"];
const DESK_TOPICS: Record<DeskId, string[]> = {
  intraday: ["rank"],
  market: [],
  fno: ["fno"],
  swing: ["swing"],
  news: ["news", "rank"],
  alerts: [],
  geo: [],          // the GEO desk subscribes per switched-on view
  ai: [],           // research desks: REST only (daily history, fundamentals, models)
  screener: [],
  montecarlo: [],
  quant: [],
  neural: [],
  paper: ["paper"], // public signals snapshot; the account itself is polled over REST (per user)
  edge: [],         // the outcome ledger: REST (/api/edge), polled
};
const BASIC_TOPICS = ["rank", "fno", "swing"];   // Basic mode's ideas and stock pages read these

export default function App() {
  const desk = useLive((s) => s.desk);
  const mode = useLive((s) => s.mode);
  const conn = useLive((s) => s.conn);
  const connError = useLive((s) => s.connError);
  const setUniverse = useLive((s) => s.setUniverse);
  const setMe = useLive((s) => s.setMe);
  // nothing of the terminal is drawn, connected or fetched until the gateway says who this is
  // (a signed-out browser is normally redirected by the gateway before this page even loads)
  const [authed, setAuthed] = useState(false);
  const [slow, setSlow] = useState(false);

  useEffect(() => {
    let timer = 0;
    const loadMe = () =>
      getMe().then((m) => {
        if (m.login_required && !m.user) toLogin();
        else {
          setMe(m);
          setAuthed(true);
        }
      }).catch(() => {
        setSlow(true);
        timer = window.setTimeout(loadMe, 3000);
      });
    loadMe();
    return () => window.clearTimeout(timer);
  }, [setMe]);

  useEffect(() => {
    if (!authed) return;
    live.sub(BASE_TOPICS);
    live.connect();
    const loadUniverse = () =>
      api<Instrument[]>("/api/universe").then((u) => {
        if (u.length) setUniverse(u);
        else window.setTimeout(loadUniverse, 2000);
      }).catch((e: ApiError) => {
        if (e.status === 401) toLogin();
        else window.setTimeout(loadUniverse, 3000);
      });
    loadUniverse();
  }, [authed, setUniverse]);

  useEffect(() => {
    const want = mode === "basic" ? BASIC_TOPICS : DESK_TOPICS[desk];
    live.sub(want);
    const others = [...Object.values(DESK_TOPICS).flat(), ...BASIC_TOPICS]
      .filter((t) => !want.includes(t) && !BASE_TOPICS.includes(t));
    live.unsub([...new Set(others)]);
  }, [desk, mode]);

  if (!authed) {
    return (
      <main className="login-page" aria-busy="true">
        <p className="small muted" role="status">{slow ? "Connecting to the gateway…" : ""}</p>
      </main>
    );
  }

  if (mode === "basic") {
    return (
      <Suspense fallback={<main className="login-page" aria-busy="true" />}>
        <BasicApp />
      </Suspense>
    );
  }

  return (
    <div className="app">
      <TopBar />
      <Tabs />
      <main style={{ minHeight: 0, display: "flex", flexDirection: "column" }} role="tabpanel" aria-label={`${desk} desk`}>
        {conn === "closed" && <div className="banner warn" role="status">Disconnected from the gateway — reconnecting…</div>}
        {conn === "denied" && connError && <div className="banner warn" role="alert">{connError}</div>}
        <div style={{ flex: 1, minHeight: 0, display: "grid" }}>
          <DeskBoundary key={desk} desk={desk}>
            <Suspense fallback={<Empty>Loading desk…</Empty>}>
              {desk === "intraday" && <Intraday />}
              {desk === "market" && <Market />}
              {desk === "fno" && <Fno />}
              {desk === "swing" && <Swing />}
              {desk === "news" && <News />}
              {desk === "alerts" && <Alerts />}
              {desk === "geo" && <Geo />}
              {desk === "ai" && <AiAnalyst />}
              {desk === "screener" && <Screener />}
              {desk === "montecarlo" && <MonteCarlo />}
              {desk === "quant" && <Quant />}
              {desk === "neural" && <Neural />}
              {desk === "paper" && <Paper />}
              {desk === "edge" && <Edge />}
            </Suspense>
          </DeskBoundary>
        </div>
      </main>
      <StatusBar />
      <Toasts />
      <HelpModal />
    </div>
  );
}
