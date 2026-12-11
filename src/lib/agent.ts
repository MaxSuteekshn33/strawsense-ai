// Tools the StrawSense agent can call, plus a rule-based planner used when no
// Claude API key is configured. Both paths call exactly the same functions.
import {
  makeCatchment,
  trainForecaster,
  forecastSeason,
  runMonteCarlo,
  optimiseBanks,
  storageStatus,
  planTruckRoutes,
  circularLoop,
  LOOP,
  STRAWSENSE,
  BASELINE,
  PLANT,
  type Scenario,
  type VillageForecast,
  type TrainResult,
} from "./engine";

let cache: { fc: VillageForecast[]; tr: TrainResult } | null = null;
export function getForecast() {
  if (!cache) {
    const v = makeCatchment();
    const tr = trainForecaster(v);
    cache = { fc: forecastSeason(v, tr), tr };
  }
  return cache;
}

export interface TraceStep {
  tool: string;
  input: Record<string, unknown>;
  summary: string;
}

export function toolForecast() {
  const { fc, tr } = getForecast();
  const within = (km: number) => fc.filter((v) => v.distKm <= km).reduce((s, v) => s + v.tonnes, 0);
  const days = fc.map((v) => v.harvestDay).sort((a, b) => a - b);
  return {
    model: "MLP 6-16-10-2 (tanh), trained on 4 simulated seasons, validated on 2025",
    validation: { r2_yield: +tr.r2Yield.toFixed(3), mae_yield_t_per_ha: +tr.maeYield.toFixed(2), mae_harvest_days: +tr.maeDay.toFixed(1) },
    villages: fc.length,
    collectable_straw_t: { within_15km: within(15), within_25km: within(25), within_45km: within(45), within_50km: within(50) },
    harvest_window: { first_day_after_1_oct: Math.max(0, days[0]), median: days[Math.floor(days.length / 2)], last: days[days.length - 1], window_days_per_village: 18 },
    plant_need_t_per_year: PLANT.annualNeed,
  };
}

export function toolSimulate(p: Partial<Scenario>) {
  const { fc } = getForecast();
  const sc: Scenario = { ...STRAWSENSE, ...p, name: p.name ?? "Agent scenario" };
  const s = runMonteCarlo(fc, sc, 600);
  return {
    scenario: sc,
    runs: s.runs,
    utilisation_pct: { p10: +s.util.p10.toFixed(1), p50: +s.util.p50.toFixed(1), p90: +s.util.p90.toFixed(1) },
    prob_utilisation_above_80pct: +s.pAbove80.toFixed(2),
    stockout_days_p50: s.stockoutDaysP50,
    delivered_cost_rs_per_t_used_p50: Math.round(s.costP50),
    straw_collected_t_p50: Math.round(s.collectedP50),
    storage_loss_t_p50: Math.round(s.lostP50),
    co2_avoided_t_p50: Math.round(s.co2AvoidedP50),
    revenue_cr_p50: +s.revenueP50.toFixed(1),
    margin_after_feedstock_cr_p50: +s.marginP50.toFixed(1),
    fire_event_rate: +s.fireRate.toFixed(2),
    banks: s.banks.map((b) => ({ id: b.id, villages: b.assigned.length, tonnes_available: Math.round(b.tonnes), km_to_plant: b.distToPlant })),
  };
}

export function toolBanks(k: number, radiusKm = 45) {
  const { fc } = getForecast();
  return optimiseBanks(fc, k, radiusKm).map((b) => ({
    id: b.id,
    lat: +b.lat.toFixed(4),
    lon: +b.lon.toFixed(4),
    km_to_plant: b.distToPlant,
    villages_served: b.assigned.length,
    tonnes_available: Math.round(b.tonnes),
  }));
}

export function toolStorage(k = 4) {
  const { fc } = getForecast();
  return storageStatus(optimiseBanks(fc, k, 45)).map(({ trend, ...r }) => ({ ...r, temp_rise_14d: +(trend[13].temp - trend[0].temp).toFixed(1) }));
}

export function toolRoutes(day: number, banks = 4) {
  const { fc } = getForecast();
  const p = planTruckRoutes(fc, { ...STRAWSENSE, banks }, day);
  return {
    date: p.label,
    active_villages: p.activeVillages,
    straw_to_move_t: p.tonnes,
    trucks_needed_12t: p.trucksNeeded,
    full_load_shuttles: p.shuttles.reduce((s, x) => s + x.trips, 0),
    multi_stop_routes: p.routes.map((r) => ({ truck: r.truck, from: r.depot, stops: r.stops.map((x) => x.id), load_t: r.load, km: r.km })),
    trunk_runs_to_plant: p.trunk.map((t) => ({ from: t.from, trips_25t: t.trips, km: t.km })),
    total_km_optimised: p.optimisedKm,
    total_km_direct_to_plant: p.naiveKm,
    km_saving_pct: p.savingPct,
    diesel_saved_l: p.dieselSavedL,
  };
}

export function toolLoop(p: Partial<Scenario> = {}) {
  const { fc } = getForecast();
  const s = runMonteCarlo(fc, { ...STRAWSENSE, ...p, name: "Agent scenario" }, 400);
  return { offer: `Straw-for-Soil: ${LOOP.fomReturnPerTStraw} t FOM back per t straw sold`, ...circularLoop(s) };
}

/* ---------- rule-based planner (no API key) ---------- */
export function plannerRun(question: string) {
  const trace: TraceStep[] = [];
  const f = toolForecast();
  trace.push({ tool: "forecast_straw_supply", input: {}, summary: `${f.collectable_straw_t.within_45km.toLocaleString("en-IN")} t collectable within 45 km; harvest window day ${f.harvest_window.first_day_after_1_oct}–${f.harvest_window.last + 18} after 1 Oct` });
  const base = toolSimulate({ ...BASELINE });
  trace.push({ tool: "run_monte_carlo", input: { scenario: "baseline" }, summary: `Baseline P50 utilisation ${base.utilisation_pct.p50}%` });
  let best = toolSimulate({ banks: 2 });
  for (const k of [3, 4, 5, 6]) {
    const s = toolSimulate({ banks: k });
    trace.push({ tool: "run_monte_carlo", input: { banks: k }, summary: `${k} banks → P50 ${s.utilisation_pct.p50}%, margin ₹${s.margin_after_feedstock_cr_p50} cr` });
    if (s.margin_after_feedstock_cr_p50 > best.margin_after_feedstock_cr_p50) best = s;
  }
  let fleet = best.scenario.balers;
  for (const n of [16, 18, 20, 22, 24]) {
    const s = toolSimulate({ banks: best.scenario.banks, balers: n });
    if (s.prob_utilisation_above_80pct >= 0.9) {
      fleet = n;
      trace.push({ tool: "run_monte_carlo", input: { banks: best.scenario.banks, balers: n }, summary: `Smallest fleet with ≥90% chance of >80% utilisation: ${n} balers` });
      best = s;
      break;
    }
  }
  const stor = toolStorage(best.scenario.banks);
  const alerts = stor.filter((s) => s.risk !== "Low");
  trace.push({ tool: "check_bale_yard_sensors", input: { banks: best.scenario.banks }, summary: `${alerts.length} of ${stor.length} stacks need attention` });

  const loop = toolLoop(best.scenario);
  trace.push({ tool: "plan_manure_loop", input: { banks: best.scenario.banks }, summary: `${loop.fomMadeT.toLocaleString("en-IN")} t FOM/yr: ${loop.fomToFarmersT.toLocaleString("en-IN")} t back to farmers, ${loop.fomSoldT.toLocaleString("en-IN")} t sold (MDA ₹${loop.mdaCr} cr); ${loop.co2CapturableT.toLocaleString("en-IN")} t CO₂ capturable` });

  const peak = toolForecast().harvest_window.median + 6;
  const rt = toolRoutes(peak, best.scenario.banks);
  trace.push({ tool: "plan_truck_routes", input: { day: peak, banks: best.scenario.banks }, summary: `Peak day ${rt.date}: ${rt.trucks_needed_12t} trucks, ${rt.total_km_optimised.toLocaleString("en-IN")} km vs ${rt.total_km_direct_to_plant.toLocaleString("en-IN")} km direct (−${rt.km_saving_pct}%)` });

  const memo = [
    `**Recommendation for ${PLANT.name}** — ${question || "season plan"}`,
    `1. **Set up ${best.scenario.banks} straw banks** (${best.banks.map((b) => `${b.id}: ${b.km_to_plant} km, ${b.villages} villages`).join("; ")}). This lifts median plant utilisation from **${base.utilisation_pct.p50}%** to **${best.utilisation_pct.p50}%** (P10–P90: ${best.utilisation_pct.p10}–${best.utilisation_pct.p90}%).`,
    `2. **Deploy ${fleet} balers on the AI dispatch plan** (earliest-closing harvest window first). Probability of running above 80% utilisation: **${Math.round(best.prob_utilisation_above_80pct * 100)}%** vs ${Math.round(base.prob_utilisation_above_80pct * 100)}% today.`,
    `3. **Sign Straw-for-Soil contracts before 1 Oct** with ~55% of farmers in a 45 km radius: fast digital payment for straw plus ${LOOP.fomReturnPerTStraw} t of the plant's organic manure (FOM) back per tonne sold (~${loop.farmerFomPerAcreT} t/acre, worth ~₹${loop.farmerValuePerAcre.toLocaleString("en-IN")}/acre). That returns ${loop.fomToFarmersT.toLocaleString("en-IN")} t FOM to fields; the other ${loop.fomSoldT.toLocaleString("en-IN")} t is sold with ₹${loop.mdaCr} cr Market Development Assistance. Target ${best.straw_collected_t_p50.toLocaleString("en-IN")} t straw collected.`,
    `4. **Cover stacks and fit moisture/temperature probes.** Storage loss falls to ~${best.storage_loss_t_p50.toLocaleString("en-IN")} t; fire-event risk ${Math.round(best.fire_event_rate * 100)}% vs ${Math.round(base.fire_event_rate * 100)}%. Act now on: ${alerts.slice(0, 3).map((a) => `${a.stack} (${a.coreTemp}°C, ${a.moisture}% moisture → ${a.action})`).join("; ") || "no stacks"}.`,
    `5. **Run trucks on the optimised routes.** On the peak day (${rt.date}) ${rt.trucks_needed_12t} trucks move ${rt.straw_to_move_t.toLocaleString("en-IN")} t: full loads shuttle to the nearest bank, part-loads are combined into ${rt.multi_stop_routes.length} multi-stop routes, and 25 t trunk trucks carry banked straw to the plant. Distance falls from ${rt.total_km_direct_to_plant.toLocaleString("en-IN")} to ${rt.total_km_optimised.toLocaleString("en-IN")} km (**−${rt.km_saving_pct}%**, ~${rt.diesel_saved_l.toLocaleString("en-IN")} L diesel saved that day).`,
    `**Impact (P50):** margin after feedstock ₹${best.margin_after_feedstock_cr_p50} cr vs ₹${base.margin_after_feedstock_cr_p50} cr; ~${best.co2_avoided_t_p50.toLocaleString("en-IN")} t CO₂ from burning avoided plus ~${loop.co2CapturableT.toLocaleString("en-IN")} t biogenic CO₂ capturable at the upgrader; stock-out days ${best.stockout_days_p50} vs ${base.stockout_days_p50}.`,
    `_Simulated data calibrated to public figures; validate in a one-season pilot._`,
  ].join("\n\n");
  return { trace, memo };
}
