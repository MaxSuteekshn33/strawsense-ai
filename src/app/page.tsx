"use client";
import { useEffect, useMemo, useState } from "react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import CatchmentMap from "@/components/CatchmentMap";
import {
  BASELINE,
  STRAWSENSE,
  COST,
  PLANT,
  FEATURES,
  makeCatchment,
  trainForecaster,
  forecastSeason,
  runMonteCarlo,
  harvestCurve,
  storageStatus,
  planTruckRoutes,
  circularLoop,
  LOOP,
  type Scenario,
  type SimSummary,
  type TrainResult,
  type VillageForecast,
} from "@/lib/engine";

const G = { dark: "#1b4332", mid: "#2d6a4f", leaf: "#52b788", straw: "#e9c46a", amber: "#f08c00", red: "#c92a2a", grey: "#868e96" };

function Card({ title, sub, children, id, className = "" }: { title: string; sub?: string; children: React.ReactNode; id?: string; className?: string }) {
  return (
    <section id={id} className={`bg-white rounded-2xl shadow-sm border border-[#e3eadf] p-5 ${className}`}>
      <h2 className="text-[15px] font-bold text-[#1b4332]">{title}</h2>
      {sub && <p className="text-xs text-[#5f7a55] mt-0.5 mb-3">{sub}</p>}
      {children}
    </section>
  );
}

function Kpi({ label, base, ai, unit = "", better = "up" as "up" | "down", fmt = (x: number) => x.toFixed(0) }: { label: string; base: number; ai: number; unit?: string; better?: "up" | "down"; fmt?: (x: number) => string }) {
  const good = better === "up" ? ai >= base : ai <= base;
  return (
    <div className="bg-white rounded-2xl border border-[#e3eadf] p-4 shadow-sm">
      <div className="text-[11px] uppercase tracking-wide text-[#5f7a55] font-semibold">{label}</div>
      <div className="flex items-baseline gap-1 mt-1">
        <span className="text-3xl font-extrabold text-[#1b4332]">{fmt(ai)}</span>
        <span className="text-sm text-[#1b4332]">{unit}</span>
      </div>
      <div className={`text-xs mt-1 font-semibold ${good ? "text-[#2b8a3e]" : "text-[#c92a2a]"}`}>
        {good ? "▲" : "▼"} vs {fmt(base)}
        {unit} today
      </div>
    </div>
  );
}

function Memo({ text }: { text: string }) {
  return (
    <div className="space-y-2 text-sm leading-relaxed text-[#212529]">
      {text.split(/\n+/).map((line, i) => {
        const html = line
          .replace(/&/g, "&amp;")
          .replace(/</g, "&lt;")
          .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
          .replace(/_(.+?)_/g, "<em class='text-[#5f7a55]'>$1</em>")
          .replace(/^#+\s*/, "");
        return <p key={i} dangerouslySetInnerHTML={{ __html: html }} />;
      })}
    </div>
  );
}

interface AgentResult {
  mode: "llm" | "planner";
  model?: string;
  error?: string;
  trace: { tool: string; input: Record<string, unknown>; summary: string }[];
  memo: string;
}

export default function Page() {
  const [state, setState] = useState<{ tr: TrainResult; fc: VillageForecast[] } | null>(null);
  const [custom, setCustom] = useState<Scenario>({ ...STRAWSENSE, name: "Your scenario" });
  const [day, setDay] = useState(20);
  const [showRoutes, setShowRoutes] = useState(true);
  const [agent, setAgent] = useState<AgentResult | null>(null);
  const [agentBusy, setAgentBusy] = useState(false);
  const [q, setQ] = useState("Plan next season's straw supply to keep the Badaun plant above 85% utilisation at the lowest cost, and give the truck plan for the peak harvest day.");

  useEffect(() => {
    const t = setTimeout(() => {
      const v = makeCatchment();
      const tr = trainForecaster(v);
      setState({ tr, fc: forecastSeason(v, tr) });
    }, 30);
    return () => clearTimeout(t);
  }, []);

  const base = useMemo<SimSummary | null>(() => (state ? runMonteCarlo(state.fc, BASELINE, 1000) : null), [state]);
  const ai = useMemo<SimSummary | null>(() => (state ? runMonteCarlo(state.fc, custom, 1000) : null), [state, custom]);
  const plan = useMemo(() => (state ? planTruckRoutes(state.fc, custom, day) : null), [state, custom, day]);
  const curveBase = useMemo(() => (state ? harvestCurve(state.fc, BASELINE) : []), [state]);
  const curveAi = useMemo(() => (state ? harvestCurve(state.fc, custom) : []), [state, custom]);
  const stacks = useMemo(() => (ai ? storageStatus(ai.banks) : []), [ai]);

  useEffect(() => {
    if (state && new URLSearchParams(window.location.search).has("autorun")) runAgent();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [state]);

  async function runAgent() {
    setAgentBusy(true);
    setAgent(null);
    try {
      const r = await fetch("/api/agent", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question: q }) });
      setAgent(await r.json());
    } finally {
      setAgentBusy(false);
    }
  }

  if (!state || !base || !ai || !plan)
    return (
      <main className="min-h-screen grid place-items-center bg-[#f4f7f2]">
        <div className="text-center">
          <div className="w-12 h-12 border-4 border-[#52b788] border-t-transparent rounded-full animate-spin mx-auto" />
          <p className="mt-4 text-[#1b4332] font-semibold">Training straw-supply neural network…</p>
          <p className="text-xs text-[#5f7a55]">72 village clusters · 5 seasons · Monte Carlo 2 × 1,000 runs</p>
        </div>
      </main>
    );

  const histData = base.hist.map((h, i) => ({ bin: h.bin, Today: h.count, StrawSense: ai.hist[i].count }));
  const invData = base.inventory.map((x, i) => ({ label: x.label, Today: x.stock, StrawSense: ai.inventory[i]?.stock ?? 0 }));
  const curve = curveAi.map((x, i) => ({ label: x.label, "Straw ready (StrawSense catchment)": x.available, "Straw ready (today)": curveBase[i].available, "Baler capacity (AI dispatch)": x.capacity, "Baler capacity (today)": curveBase[i].capacity }));
  const costPie = [
    { name: "Baling & loading", value: COST.baling },
    { name: "Haulage", value: Math.max(0, Math.round(ai.costP50 - COST.baling - COST.coveredStorage - 150)) },
    { name: "Covered storage + sensors", value: COST.coveredStorage },
    { name: "Bank overheads", value: 150 },
  ];
  const totalTonnes = state.fc.reduce((s, v) => s + v.tonnes, 0);

  return (
    <main className="min-h-screen bg-[#f4f7f2] text-[#212529]">
      {/* header */}
      <header className="bg-[#1b4332] text-white">
        <div className="max-w-[1400px] mx-auto px-6 py-4 flex flex-wrap items-center gap-4 justify-between">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-[#e9c46a] grid place-items-center text-[#1b4332] font-black text-lg">S</div>
            <div>
              <h1 className="text-xl font-extrabold tracking-tight">StrawSense AI</h1>
              <p className="text-xs text-[#b7e4c7]">Agentic feedstock intelligence for compressed-biogas plants · prototype for HPCL Renewable &amp; Green Energy</p>
            </div>
          </div>
          <div className="flex items-center gap-2 text-xs">
            <span className="px-3 py-1 rounded-full bg-[#2d6a4f]">Plant: {PLANT.name}</span>
            <span className="px-3 py-1 rounded-full bg-[#2d6a4f]">Season: Kharif 2026</span>
            <span className="px-3 py-1 rounded-full bg-[#e9c46a] text-[#1b4332] font-semibold">Simulated data · calibrated to public figures</span>
          </div>
        </div>
      </header>

      <div className="max-w-[1400px] mx-auto px-6 py-6 space-y-6">
        {/* problem strip */}
        <div id="problem" className="grid grid-cols-1 md:grid-cols-4 gap-4">
          <div className="md:col-span-1 bg-[#fff8e6] border border-[#f1dca7] rounded-2xl p-4">
            <div className="text-[11px] uppercase tracking-wide font-bold text-[#a8740b]">The problem</div>
            <p className="text-sm mt-1 text-[#5c3d00]">
              The plant needs <b>100 t of straw a day for 350 days</b>, but each village&apos;s straw can only be collected in an <b>~18-day harvest window</b>. Miss it and the straw is burned.
            </p>
          </div>
          <Kpi label="Plant utilisation (P50)" base={base.util.p50} ai={ai.util.p50} unit="%" />
          <Kpi label="Chance utilisation > 80%" base={base.pAbove80 * 100} ai={ai.pAbove80 * 100} unit="%" />
          <Kpi label="Margin after feedstock (P50)" base={base.marginP50} ai={ai.marginP50} unit=" cr" fmt={(x) => `₹${x.toFixed(1)}`} />
        </div>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <Kpi label="Stock-out days" base={base.stockoutDaysP50} ai={ai.stockoutDaysP50} better="down" />
          <Kpi label="Straw collected" base={base.collectedP50 / 1000} ai={ai.collectedP50 / 1000} unit="k t" fmt={(x) => x.toFixed(1)} />
          <Kpi label="CO₂ from burning avoided" base={base.co2AvoidedP50 / 1000} ai={ai.co2AvoidedP50 / 1000} unit="k t" fmt={(x) => x.toFixed(1)} />
          <Kpi label="Truck-km on peak day" base={plan.naiveKm} ai={plan.optimisedKm} better="down" fmt={(x) => Math.round(x).toLocaleString("en-IN")} />
        </div>

        {/* map + routes */}
        <div className="grid grid-cols-1 lg:grid-cols-5 gap-6">
          <Card id="map" className="lg:col-span-3" title="Catchment forecast, straw banks & optimal truck routes" sub={`${state.fc.length} village clusters · ${totalTonnes.toLocaleString("en-IN")} t collectable straw forecast in 50 km · ${ai.banks.filter((b) => b.id !== "Plant yard").length} banks placed by p-median optimiser`}>
            <div className="flex flex-wrap items-center gap-4 mb-3 text-sm">
              <label className="flex items-center gap-2">
                <span className="font-semibold text-[#1b4332]">Harvest day:</span>
                <input type="range" min={0} max={40} value={day} onChange={(e) => setDay(+e.target.value)} className="accent-[#2d6a4f]" />
                <span className="font-mono w-16">{plan.label}</span>
              </label>
              <label className="flex items-center gap-2">
                <input type="checkbox" checked={showRoutes} onChange={(e) => setShowRoutes(e.target.checked)} className="accent-[#2d6a4f]" />
                Show truck routes
              </label>
            </div>
            <CatchmentMap fc={state.fc} banks={ai.banks} plan={plan} showRoutes={showRoutes} />
          </Card>
          <Card id="routes" className="lg:col-span-2" title={`Truck plan for ${plan.label}`} sub="Full loads shuttle to the nearest bank · part-loads merged into multi-stop routes (Clarke–Wright savings + 2-opt) · 25 t trunk trucks to plant">
            <div className="grid grid-cols-2 gap-3 mb-4">
              <div className="rounded-xl bg-[#eef6ea] p-3">
                <div className="text-[11px] text-[#5f7a55] font-semibold uppercase">Truck-km saved</div>
                <div className="text-2xl font-extrabold text-[#1b4332]">−{plan.savingPct}%</div>
                <div className="text-xs text-[#5f7a55]">
                  {plan.optimisedKm.toLocaleString("en-IN")} km vs {plan.naiveKm.toLocaleString("en-IN")} km direct-to-plant
                </div>
              </div>
              <div className="rounded-xl bg-[#eef6ea] p-3">
                <div className="text-[11px] text-[#5f7a55] font-semibold uppercase">Diesel saved today</div>
                <div className="text-2xl font-extrabold text-[#1b4332]">{plan.dieselSavedL.toLocaleString("en-IN")} L</div>
                <div className="text-xs text-[#5f7a55]">{(plan.co2SavedKg / 1000).toFixed(1)} t CO₂ · {plan.trucksNeeded} trucks · {plan.tonnes.toLocaleString("en-IN")} t moved</div>
              </div>
            </div>
            <ResponsiveContainer width="100%" height={150}>
              <BarChart data={[{ name: "Direct to plant (today)", km: plan.naiveKm }, { name: "Banks + optimised routes", km: plan.optimisedKm }]} layout="vertical" margin={{ left: 10, right: 30 }}>
                <XAxis type="number" hide />
                <YAxis type="category" dataKey="name" width={150} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar isAnimationActive={false} dataKey="km" radius={[0, 6, 6, 0]} label={{ position: "right", fontSize: 11 }}>
                  <Cell fill={G.grey} />
                  <Cell fill={G.mid} />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
            <div className="mt-3 max-h-[210px] overflow-auto text-xs">
              <table className="w-full">
                <thead className="text-left text-[#5f7a55] sticky top-0 bg-white">
                  <tr>
                    <th className="py-1">Truck</th>
                    <th>Route</th>
                    <th className="text-right">Load</th>
                    <th className="text-right">km</th>
                  </tr>
                </thead>
                <tbody>
                  {plan.routes.filter((r) => r.km > 0.5).map((r) => (
                    <tr key={r.truck} className="border-t border-[#eef2ea]">
                      <td className="py-1 font-semibold">{r.truck}</td>
                      <td>
                        {r.depot} → {r.stops.map((s) => s.id.replace("BDN-", "")).join(" → ")} → {r.depot}
                      </td>
                      <td className="text-right">{r.load} t</td>
                      <td className="text-right">{r.km}</td>
                    </tr>
                  ))}
                  {plan.trunk.map((t) => (
                    <tr key={t.from} className="border-t border-[#eef2ea] bg-[#f7faf5]">
                      <td className="py-1 font-semibold">Trunk</td>
                      <td>
                        {t.from} → Plant ({t.trips} × 25 t)
                      </td>
                      <td className="text-right">{t.tonnes} t</td>
                      <td className="text-right">{t.km}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </div>

        {/* harvest crunch + NN */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <Card id="crunch" title="The harvest crunch: straw ready per day vs baler capacity" sub="Forecast straw ready per day (t/day) in Oct–Nov vs what the baler fleet can lift. The gap is why the agent sequences balers by closing harvest window and signs only the villages it can serve.">
            <ResponsiveContainer width="100%" height={280}>
              <AreaChart data={curve} margin={{ left: 0, right: 10 }}>
                <CartesianGrid stroke="#eef2ea" />
                <XAxis dataKey="label" tick={{ fontSize: 10 }} interval={6} />
                <YAxis tick={{ fontSize: 10 }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Area isAnimationActive={false} type="monotone" dataKey="Straw ready (StrawSense catchment)" stroke={G.amber} fill={G.straw} fillOpacity={0.6} />
                <Area isAnimationActive={false} type="monotone" dataKey="Straw ready (today)" stroke={G.grey} fill="#dee2e6" fillOpacity={0.6} />
                <Line isAnimationActive={false} type="stepAfter" dataKey="Baler capacity (AI dispatch)" stroke={G.dark} strokeWidth={2.5} dot={false} />
                <Line isAnimationActive={false} type="stepAfter" dataKey="Baler capacity (today)" stroke={G.red} strokeDasharray="5 4" strokeWidth={2} dot={false} />
              </AreaChart>
            </ResponsiveContainer>
          </Card>
          <Card id="nn" title="Neural-network supply forecaster" sub={`MLP ${FEATURES.length}→16→10→2 (tanh, Adam) predicts collectable straw t/ha and harvest date per village · validated on held-out 2025 season`}>
            <div className="grid grid-cols-3 gap-3 mb-3">
              <div className="rounded-xl bg-[#eef6ea] p-2 text-center">
                <div className="text-xl font-extrabold text-[#1b4332]">{state.tr.r2Yield.toFixed(2)}</div>
                <div className="text-[11px] text-[#5f7a55]">R² straw yield</div>
              </div>
              <div className="rounded-xl bg-[#eef6ea] p-2 text-center">
                <div className="text-xl font-extrabold text-[#1b4332]">±{state.tr.maeYield.toFixed(2)} t/ha</div>
                <div className="text-[11px] text-[#5f7a55]">Mean abs. error</div>
              </div>
              <div className="rounded-xl bg-[#eef6ea] p-2 text-center">
                <div className="text-xl font-extrabold text-[#1b4332]">±{state.tr.maeDay.toFixed(1)} days</div>
                <div className="text-[11px] text-[#5f7a55]">Harvest-date error</div>
              </div>
            </div>
            <div className="grid grid-cols-2 gap-2">
              <ResponsiveContainer width="100%" height={200}>
                <LineChart data={state.tr.lossCurve}>
                  <CartesianGrid stroke="#eef2ea" />
                  <XAxis dataKey="epoch" tick={{ fontSize: 10 }} />
                  <YAxis tick={{ fontSize: 10 }} scale="log" domain={["auto", "auto"]} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Line isAnimationActive={false} dataKey="train" name="Train loss" stroke={G.mid} dot={false} strokeWidth={2} />
                  <Line isAnimationActive={false} dataKey="val" name="Validation loss" stroke={G.amber} dot={false} strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
              <ResponsiveContainer width="100%" height={200}>
                <ScatterChart>
                  <CartesianGrid stroke="#eef2ea" />
                  <XAxis dataKey="actual" name="Actual" type="number" tick={{ fontSize: 10 }} domain={[1.5, 4.5]} tickCount={4} label={{ value: "actual t/ha", position: "insideBottom", offset: -2, fontSize: 10 }} />
                  <YAxis dataKey="predicted" name="Predicted" type="number" tick={{ fontSize: 10 }} domain={[1.5, 4.5]} tickCount={4} label={{ value: "predicted", angle: -90, position: "insideLeft", fontSize: 10 }} />
                  <Tooltip />
                  <ReferenceLine segment={[{ x: 1.5, y: 1.5 }, { x: 4.5, y: 4.5 }]} stroke={G.grey} strokeDasharray="4 4" />
                  <Scatter isAnimationActive={false} data={state.tr.scatter} fill={G.leaf} />
                </ScatterChart>
              </ResponsiveContainer>
            </div>
            <p className="text-[11px] text-[#5f7a55] mt-1">Inputs: {FEATURES.join(" · ")}. In the pilot these come from Sentinel-2 NDVI, IMD rainfall and land records.</p>
          </Card>
        </div>

        {/* Monte Carlo */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          <Card id="mc" className="lg:col-span-2" title="Monte Carlo: 1,000 simulated seasons per scenario" sub="Uncertain straw yield (forecast error), harvest timing, rain days, farmer participation, storage loss and stack fires">
            <div className="grid grid-cols-2 gap-2">
              <ResponsiveContainer width="100%" height={250}>
                <BarChart data={histData}>
                  <CartesianGrid stroke="#eef2ea" />
                  <XAxis dataKey="bin" tick={{ fontSize: 9 }} />
                  <YAxis tick={{ fontSize: 10 }} label={{ value: "seasons", angle: -90, position: "insideLeft", fontSize: 10 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar isAnimationActive={false} dataKey="Today" fill={G.grey} />
                  <Bar isAnimationActive={false} dataKey="StrawSense" fill={G.mid} />
                </BarChart>
              </ResponsiveContainer>
              <ResponsiveContainer width="100%" height={250}>
                <LineChart data={invData}>
                  <CartesianGrid stroke="#eef2ea" />
                  <XAxis dataKey="label" tick={{ fontSize: 9 }} interval={11} />
                  <YAxis tick={{ fontSize: 10 }} label={{ value: "straw in stock (t)", angle: -90, position: "insideLeft", fontSize: 10 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Line isAnimationActive={false} dataKey="Today" stroke={G.grey} dot={false} strokeWidth={2} />
                  <Line isAnimationActive={false} dataKey="StrawSense" stroke={G.mid} dot={false} strokeWidth={2.5} />
                </LineChart>
              </ResponsiveContainer>
            </div>
            <div className="grid grid-cols-3 gap-3 mt-3 text-center text-xs">
              <div className="rounded-xl bg-[#f8f9fa] p-2">
                Utilisation P10–P90
                <div className="font-bold text-sm">
                  Today {base.util.p10.toFixed(0)}–{base.util.p90.toFixed(0)}% · AI {ai.util.p10.toFixed(0)}–{ai.util.p90.toFixed(0)}%
                </div>
              </div>
              <div className="rounded-xl bg-[#f8f9fa] p-2">
                Storage loss (% of straw collected)
                <div className="font-bold text-sm">
                  {((base.lostP50 / base.collectedP50) * 100).toFixed(1)}% → {((ai.lostP50 / ai.collectedP50) * 100).toFixed(1)}%
                </div>
              </div>
              <div className="rounded-xl bg-[#f8f9fa] p-2">
                Seasons with a stack fire
                <div className="font-bold text-sm">
                  {Math.round(base.fireRate * 100)}% → {Math.round(ai.fireRate * 100)}%
                </div>
              </div>
            </div>
          </Card>
          <Card id="controls" title="What-if controls" sub="Re-runs the forecast-driven Monte Carlo instantly">
            <div className="space-y-3 text-sm">
              {(
                [
                  ["banks", "Straw banks", 0, 8, 1],
                  ["radiusKm", "Catchment radius (km)", 15, 50, 5],
                  ["balers", "Baler units", 10, 30, 1],
                  ["participation", "Farmer participation", 0.2, 0.8, 0.05],
                ] as const
              ).map(([k, label, min, max, step]) => (
                <label key={k} className="block">
                  <div className="flex justify-between">
                    <span>{label}</span>
                    <span className="font-mono font-semibold">{k === "participation" ? `${Math.round((custom[k] as number) * 100)}%` : custom[k]}</span>
                  </div>
                  <input type="range" className="w-full accent-[#2d6a4f]" min={min} max={max} step={step} value={custom[k] as number} onChange={(e) => setCustom({ ...custom, [k]: +e.target.value })} />
                </label>
              ))}
              <label className="flex items-center gap-2">
                <input type="checkbox" className="accent-[#2d6a4f]" checked={custom.covered} onChange={(e) => setCustom({ ...custom, covered: e.target.checked })} /> Covered stacks + IoT probes
              </label>
              <label className="flex items-center gap-2">
                <input type="checkbox" className="accent-[#2d6a4f]" checked={custom.forecastGuided} onChange={(e) => setCustom({ ...custom, forecastGuided: e.target.checked })} /> AI baler dispatch from forecast
              </label>
            </div>
            <div className="mt-4">
              <div className="text-xs font-semibold text-[#5f7a55] mb-1">Delivered cost per tonne used (P50 ≈ ₹{Math.round(ai.costP50).toLocaleString("en-IN")})</div>
              <ResponsiveContainer width="100%" height={170}>
                <PieChart>
                  <Pie isAnimationActive={false} data={costPie} dataKey="value" nameKey="name" innerRadius={38} outerRadius={64} paddingAngle={2}>
                    {costPie.map((_, i) => (
                      <Cell key={i} fill={[G.straw, G.mid, G.leaf, G.amber][i]} />
                    ))}
                  </Pie>
                  <Tooltip formatter={(v) => `₹${v}/t`} />
                  <Legend wrapperStyle={{ fontSize: 10 }} layout="vertical" align="right" verticalAlign="middle" />
                </PieChart>
              </ResponsiveContainer>
            </div>
          </Card>
        </div>

        {/* circular loop */}
        {(() => {
          const lp = circularLoop(ai);
          const split = [
            { name: "Back to farmers (Straw-for-Soil)", value: lp.fomToFarmersT, fill: G.leaf },
            { name: "Sold with MDA ₹1,500/t", value: lp.fomSoldT, fill: G.straw },
          ];
          const tiles: [string, string, string][] = [
            [`${lp.fomMadeT.toLocaleString("en-IN")} t`, "organic manure (FOM) made / yr", "0.65 t per t straw"],
            [`${lp.farmerFomPerAcreT} t/acre`, "manure back to each farmer", `≈ ₹${lp.farmerValuePerAcre.toLocaleString("en-IN")}/acre in kind`],
            [`₹${lp.mdaCr} cr`, "MDA earned on manure sold", "Market Development Assistance"],
            [`${lp.co2CapturableT.toLocaleString("en-IN")} t`, "biogenic CO₂ capturable / yr", "food-grade CO₂ or carbon credits"],
            [`${lp.ureaSavedT.toLocaleString("en-IN")} t`, "urea-equivalent N returned", "less chemical fertiliser"],
          ];
          return (
            <Card id="loop" title="Circular loop: Straw-for-Soil" sub={`Every farmer who sells straw gets ${LOOP.fomReturnPerTStraw} t of the plant's fermented organic manure back per tonne. The by-product becomes the incentive to sign up, and the surplus earns Market Development Assistance. CO₂ stripped in upgrading is a second by-product.`}>
              <div className="grid grid-cols-1 lg:grid-cols-3 gap-4 items-center">
                <div className="lg:col-span-2 grid grid-cols-2 md:grid-cols-5 gap-3">
                  {tiles.map(([v, l, n]) => (
                    <div key={l} className="rounded-xl bg-[#f3f7ef] p-3">
                      <div className="text-lg font-bold text-[#1b4332]">{v}</div>
                      <div className="text-xs text-[#344e41]">{l}</div>
                      <div className="text-[10px] text-[#6c757d] mt-1">{n}</div>
                    </div>
                  ))}
                  <div className="col-span-2 md:col-span-5 text-xs text-[#344e41] flex flex-wrap gap-2 items-center">
                    {["Straw ➜ plant", "CBG ➜ CNG/PNG grid", "FOM ➜ farmers' fields", "Healthier soil ➜ next paddy crop", "More straw sold next season"].map((t, i) => (
                      <span key={t} className="px-2 py-1 rounded-full bg-[#d8f3dc]">{i + 1}. {t}</span>
                    ))}
                  </div>
                </div>
                <ResponsiveContainer width="100%" height={190}>
                  <PieChart>
                    <Pie data={split} dataKey="value" nameKey="name" innerRadius={45} outerRadius={70} isAnimationActive={false}>
                      {split.map((d) => (
                        <Cell key={d.name} fill={d.fill} />
                      ))}
                    </Pie>
                    <Tooltip formatter={(v) => `${Number(v).toLocaleString("en-IN")} t`} />
                    <Legend wrapperStyle={{ fontSize: 10 }} />
                  </PieChart>
                </ResponsiveContainer>
              </div>
            </Card>
          );
        })()}

        {/* storage + agent */}
        <div className="grid grid-cols-1 lg:grid-cols-5 gap-6">
          <Card id="storage" className="lg:col-span-2" title="Bale-yard monitor (IoT probes)" sub="Core temperature and moisture per stack; spontaneous-combustion risk above 50 °C or 20% moisture">
            <ResponsiveContainer width="100%" height={170}>
              <LineChart>
                <CartesianGrid stroke="#eef2ea" />
                <XAxis dataKey="day" type="number" domain={[1, 14]} tick={{ fontSize: 10 }} label={{ value: "day", position: "insideBottomRight", fontSize: 10 }} />
                <YAxis tick={{ fontSize: 10 }} unit="°C" />
                <Tooltip />
                <ReferenceLine y={50} stroke={G.red} strokeDasharray="4 4" label={{ value: "fire risk", fontSize: 10, fill: G.red }} />
                {stacks.map((s) => (
                  <Line isAnimationActive={false} key={s.stack} data={s.trend} dataKey="temp" name={s.stack} dot={false} stroke={s.risk === "High" ? G.red : s.risk === "Watch" ? G.amber : "#adb5bd"} strokeWidth={s.risk === "Low" ? 1 : 2.2} />
                ))}
              </LineChart>
            </ResponsiveContainer>
            <table className="w-full text-xs mt-2">
              <thead className="text-left text-[#5f7a55]">
                <tr>
                  <th>Stack</th>
                  <th>°C</th>
                  <th>Moist.</th>
                  <th>Risk</th>
                </tr>
              </thead>
              <tbody>
                {stacks
                  .filter((s) => s.risk !== "Low")
                  .concat(stacks.filter((s) => s.risk === "Low").slice(0, 2))
                  .map((s) => (
                    <tr key={s.stack} className="border-t border-[#eef2ea]">
                      <td className="py-1 font-semibold">{s.stack}</td>
                      <td>{s.coreTemp}</td>
                      <td>{s.moisture}%</td>
                      <td>
                        <span className={`px-2 py-0.5 rounded-full text-[10px] font-bold ${s.risk === "High" ? "bg-[#ffe3e3] text-[#c92a2a]" : s.risk === "Watch" ? "bg-[#fff3bf] text-[#a8740b]" : "bg-[#ebfbee] text-[#2b8a3e]"}`}>{s.risk}</span>
                      </td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </Card>

          <Card id="agent" className="lg:col-span-3" title="StrawSense Agent" sub="An LLM agent (Claude) that calls the forecaster, Monte Carlo simulator, bank optimiser, route planner and yard sensors, then writes the plan">
            <div className="flex gap-2">
              <textarea value={q} onChange={(e) => setQ(e.target.value)} rows={2} className="flex-1 text-sm border border-[#cfdcc8] rounded-xl p-2 focus:outline-[#52b788]" />
              <button onClick={runAgent} disabled={agentBusy} className="px-4 rounded-xl bg-[#1b4332] text-white text-sm font-bold disabled:opacity-60">
                {agentBusy ? "Thinking…" : "Run agent"}
              </button>
            </div>
            {!agent && !agentBusy && <p className="text-xs text-[#5f7a55] mt-3">Ask for a season plan, a what-if (&quot;what if participation drops to 40%?&quot;) or tomorrow&apos;s truck plan.</p>}
            {agentBusy && <p className="text-sm text-[#2d6a4f] mt-4 animate-pulse">Agent is forecasting, simulating and routing…</p>}
            {agent && (
              <div className="mt-4 grid grid-cols-1 md:grid-cols-5 gap-4">
                <div className="md:col-span-2">
                  <div className="text-[11px] uppercase font-bold text-[#5f7a55] mb-2 flex items-center gap-2">
                    Agent trace
                    <span className={`px-2 py-0.5 rounded-full normal-case ${agent.mode === "llm" ? "bg-[#d3f9d8] text-[#2b8a3e]" : "bg-[#fff3bf] text-[#a8740b]"}`}>{agent.mode === "llm" ? `LLM · ${agent.model}` : "Planner mode"}</span>
                  </div>
                  <ol className="space-y-2">
                    {agent.trace.map((t, i) => (
                      <li key={i} className="text-xs border-l-2 border-[#52b788] pl-2">
                        <div className="font-mono font-semibold text-[#1b4332]">
                          {i + 1}. {t.tool}
                          {Object.keys(t.input).length ? `(${Object.entries(t.input).map(([k, v]) => `${k}=${v}`).join(", ")})` : "()"}
                        </div>
                        <div className="text-[#495057] break-words">{t.summary}</div>
                      </li>
                    ))}
                  </ol>
                </div>
                <div className="md:col-span-3 bg-[#f7faf5] rounded-xl p-4 border border-[#e3eadf]">
                  <div className="text-[11px] uppercase font-bold text-[#5f7a55] mb-2">Recommended plan</div>
                  <Memo text={agent.memo} />
                  {agent.mode === "planner" && <p className="text-[10px] text-[#868e96] mt-3">Running without an API key: the rule-based planner calls the same tools. Set ANTHROPIC_API_KEY on the server to let Claude reason over the tool results.</p>}
                </div>
              </div>
            )}
          </Card>
        </div>

        <footer className="text-[11px] text-[#5f7a55] pb-6">
          Prototype for HP Power Lab 3.0 (HPRGE track). Village-level data is simulated and calibrated to public figures: Badaun plant 100 TPD straw → ~14 TPD CBG (PIB, Jan 2024); CBG price ~₹98/kg (GOBARdhan CBG scheme, Sep 2026); straw collection ₹1,330/t at 15 km → ₹2,500–3,000/t at 50 km and 15–25% storage loss (CEEW, 2025). Not an official HPCL tool.
        </footer>
      </div>
    </main>
  );
}
