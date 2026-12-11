// StrawSense AI — analytics engine (runs in the browser and in the API route).
// All village-level data is SIMULATED, calibrated to public figures for HPCL's
// Badaun CBG plant (100 TPD rice straw -> ~14 TPD CBG, ~65 TPD manure) and to
// CEEW's paddy-straw supply-chain costs. Replace with satellite + plant data in a pilot.

/* ---------------- seeded RNG ---------------- */
export function rng(seed: number) {
  let s = seed >>> 0;
  const next = () => {
    s += 0x6d2b79f5;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const normal = (mu = 0, sd = 1) => {
    const u = Math.max(next(), 1e-12);
    const v = next();
    return mu + sd * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
  const uniform = (a: number, b: number) => a + (b - a) * next();
  const poisson = (lambda: number) => {
    const L = Math.exp(-lambda);
    let k = 0;
    let p = 1;
    do {
      k++;
      p *= next();
    } while (p > L);
    return k - 1;
  };
  return { next, normal, uniform, poisson };
}

/* ---------------- constants ---------------- */
export const PLANT = {
  name: "HPCL CBG plant, Badaun (UP)",
  lat: 28.03,
  lon: 79.12,
  strawTPD: 100,
  operatingDays: 350,
  annualNeed: 35000, // t straw
  cbgYield: 0.14, // t CBG per t straw (14 TPD / 100 TPD)
  fomYield: 0.65, // t solid manure per t straw
  cbgPricePerT: 98000, // ₹/t  (~₹98/kg, GOBARdhan CBG scheme administered price, Sep 2026)
  fomValuePerT: 1500, // ₹/t  (MDA support)
  capexCr: 133,
};

export const COST = {
  baling: 750, // ₹/t raking + baling + loading
  fieldKm: 28, // ₹/t-km tractor-trolley field -> bank/yard
  trunkKm: 12, // ₹/t-km truck bank -> plant
  openStorage: 220, // ₹/t
  coveredStorage: 340, // ₹/t (covered stacks + sensors)
  bankFixed: 1800000, // ₹/yr per straw bank (land lease, staff, weighbridge)
  balerCapTPD: 45, // t/day per baler unit
  co2PerTBurned: 1.46, // t CO2 per t straw burned
  spotPrice: 3000, // ₹/t emergency bales bought from traders off-season
  spotMaxTPD: 30,
};

/* ---------------- catchment ---------------- */
export interface Village {
  id: string;
  lat: number;
  lon: number;
  distKm: number;
  paddyHa: number;
  ndvi: number;
  rainMm: number;
  sowShift: number; // weeks vs normal
  soil: number; // 0..1 soil fertility index
  burnRate: number; // historical share burned
}

const KM_LAT = 111;
const KM_LON = 111 * Math.cos((28.03 * Math.PI) / 180);

export function makeCatchment(seed = 7, n = 72): Village[] {
  const r = rng(seed);
  const out: Village[] = [];
  for (let i = 0; i < n; i++) {
    const d = 3 + 47 * Math.sqrt(r.next());
    const a = r.next() * 2 * Math.PI;
    const dx = d * Math.cos(a);
    const dy = d * Math.sin(a);
    out.push({
      id: `BDN-V${String(i + 1).padStart(2, "0")}`,
      lat: PLANT.lat + dy / KM_LAT,
      lon: PLANT.lon + dx / KM_LON,
      distKm: Math.round(d * 1.25 * 10) / 10, // road-distance factor
      paddyHa: Math.round(r.uniform(700, 3200)), // paddy ha per village cluster
      ndvi: r.uniform(0.55, 0.86),
      rainMm: r.uniform(620, 1120),
      sowShift: r.normal(0, 0.9),
      soil: r.uniform(0.2, 0.95),
      burnRate: r.uniform(0.25, 0.75),
    });
  }
  return out;
}

// hidden "true" agronomy used to simulate history (the NN never sees this formula)
function trueYield(v: Village, seasonRain: number, noise: number) {
  const rain = v.rainMm + seasonRain;
  return Math.max(
    0.6,
    2.0 +
      4.2 * (v.ndvi - 0.55) +
      0.0011 * (rain - 850) -
      0.28 * Math.abs(v.sowShift) +
      0.4 * v.soil +
      0.9 * (v.ndvi - 0.7) * ((rain - 850) / 300) +
      noise,
  ); // collectable t straw / ha
}
function trueHarvestDay(v: Village, seasonRain: number, noise: number) {
  const rain = v.rainMm + seasonRain;
  return 14 + 6.5 * v.sowShift + 0.012 * (rain - 850) + 9 * (0.72 - v.ndvi) + noise; // days after 1 Oct
}

/* ---------------- tiny MLP (pure TS, Adam) ---------------- */
type Mat = number[][];
const zeros = (r: number, c: number): Mat => Array.from({ length: r }, () => new Array(c).fill(0));

export interface MLP {
  W: Mat[];
  b: number[][];
  xMean: number[];
  xStd: number[];
  yMean: number[];
  yStd: number[];
}

function initMLP(sizes: number[], seed: number): MLP {
  const r = rng(seed);
  const W: Mat[] = [];
  const b: number[][] = [];
  for (let l = 0; l < sizes.length - 1; l++) {
    const s = Math.sqrt(2 / (sizes[l] + sizes[l + 1]));
    W.push(Array.from({ length: sizes[l + 1] }, () => Array.from({ length: sizes[l] }, () => r.normal(0, s))));
    b.push(new Array(sizes[l + 1]).fill(0));
  }
  return { W, b, xMean: [], xStd: [], yMean: [], yStd: [] };
}

function forward(m: MLP, x: number[]) {
  const acts: number[][] = [x];
  let a = x;
  for (let l = 0; l < m.W.length; l++) {
    const z = m.W[l].map((row, i) => row.reduce((s, w, j) => s + w * a[j], m.b[l][i]));
    a = l < m.W.length - 1 ? z.map(Math.tanh) : z;
    acts.push(a);
  }
  return acts;
}

export const FEATURES = ["NDVI peak", "Monsoon rain", "Sowing shift", "Soil index", "Season rain anomaly", "Distance"];

function featurize(v: Village, seasonRain: number) {
  return [v.ndvi, v.rainMm + seasonRain, v.sowShift, v.soil, seasonRain, v.distKm];
}

export interface TrainResult {
  model: MLP;
  lossCurve: { epoch: number; train: number; val: number }[];
  r2Yield: number;
  maeYield: number;
  maeDay: number;
  residSdYield: number;
  scatter: { actual: number; predicted: number }[];
}

export function trainForecaster(villages: Village[], seed = 11, epochs = 600): TrainResult {
  const r = rng(seed);
  const seasons = [-90, 40, -30, 110, 15]; // 2021..2025 season rainfall anomalies (mm)
  const X: number[][] = [];
  const Y: number[][] = [];
  for (const sr of seasons)
    for (const v of villages) {
      X.push(featurize(v, sr));
      Y.push([trueYield(v, sr, r.normal(0, 0.14)), trueHarvestDay(v, sr, r.normal(0, 1.6))]);
    }
  // split: last season = validation
  const nVal = villages.length;
  const Xtr = X.slice(0, X.length - nVal),
    Ytr = Y.slice(0, Y.length - nVal);
  const Xva = X.slice(-nVal),
    Yva = Y.slice(-nVal);

  const m = initMLP([6, 16, 10, 2], seed);
  const mean = (cols: number[][], j: number) => cols.reduce((s, x) => s + x[j], 0) / cols.length;
  const std = (cols: number[][], j: number, mu: number) =>
    Math.sqrt(cols.reduce((s, x) => s + (x[j] - mu) ** 2, 0) / cols.length) || 1;
  m.xMean = Xtr[0].map((_, j) => mean(Xtr, j));
  m.xStd = Xtr[0].map((_, j) => std(Xtr, j, m.xMean[j]));
  m.yMean = Ytr[0].map((_, j) => mean(Ytr, j));
  m.yStd = Ytr[0].map((_, j) => std(Ytr, j, m.yMean[j]));
  const nx = (x: number[]) => x.map((v, j) => (v - m.xMean[j]) / m.xStd[j]);
  const ny = (y: number[]) => y.map((v, j) => (v - m.yMean[j]) / m.yStd[j]);
  const XtrN = Xtr.map(nx),
    YtrN = Ytr.map(ny),
    XvaN = Xva.map(nx),
    YvaN = Yva.map(ny);

  // Adam state
  const mW = m.W.map((w) => zeros(w.length, w[0].length)),
    vW = m.W.map((w) => zeros(w.length, w[0].length));
  const mB = m.b.map((b) => new Array(b.length).fill(0)),
    vB = m.b.map((b) => new Array(b.length).fill(0));
  const lr = 0.01,
    b1 = 0.9,
    b2 = 0.999,
    eps = 1e-8;
  const mse = (Xs: number[][], Ys: number[][]) =>
    Xs.reduce((s, x, i) => {
      const o = forward(m, x).at(-1)!;
      return s + o.reduce((t, v, j) => t + (v - Ys[i][j]) ** 2, 0) / o.length;
    }, 0) / Xs.length;

  const lossCurve: TrainResult["lossCurve"] = [];
  for (let ep = 1; ep <= epochs; ep++) {
    const gW = m.W.map((w) => zeros(w.length, w[0].length));
    const gB = m.b.map((b) => new Array(b.length).fill(0));
    for (let i = 0; i < XtrN.length; i++) {
      const acts = forward(m, XtrN[i]);
      let delta = acts.at(-1)!.map((o, j) => (2 * (o - YtrN[i][j])) / 2);
      for (let l = m.W.length - 1; l >= 0; l--) {
        const aPrev = acts[l];
        for (let a = 0; a < m.W[l].length; a++) {
          gB[l][a] += delta[a];
          for (let c = 0; c < aPrev.length; c++) gW[l][a][c] += delta[a] * aPrev[c];
        }
        if (l > 0) {
          const nd = new Array(aPrev.length).fill(0);
          for (let c = 0; c < aPrev.length; c++) {
            let s = 0;
            for (let a = 0; a < m.W[l].length; a++) s += m.W[l][a][c] * delta[a];
            nd[c] = s * (1 - aPrev[c] * aPrev[c]);
          }
          delta = nd;
        }
      }
    }
    const N = XtrN.length;
    for (let l = 0; l < m.W.length; l++) {
      for (let a = 0; a < m.W[l].length; a++) {
        for (let c = 0; c < m.W[l][a].length; c++) {
          const g = gW[l][a][c] / N + 1e-4 * m.W[l][a][c];
          mW[l][a][c] = b1 * mW[l][a][c] + (1 - b1) * g;
          vW[l][a][c] = b2 * vW[l][a][c] + (1 - b2) * g * g;
          m.W[l][a][c] -= (lr * (mW[l][a][c] / (1 - b1 ** ep))) / (Math.sqrt(vW[l][a][c] / (1 - b2 ** ep)) + eps);
        }
        const g = gB[l][a] / N;
        mB[l][a] = b1 * mB[l][a] + (1 - b1) * g;
        vB[l][a] = b2 * vB[l][a] + (1 - b2) * g * g;
        m.b[l][a] -= (lr * (mB[l][a] / (1 - b1 ** ep))) / (Math.sqrt(vB[l][a] / (1 - b2 ** ep)) + eps);
      }
    }
    if (ep === 1 || ep % 20 === 0)
      lossCurve.push({ epoch: ep, train: +mse(XtrN, YtrN).toFixed(4), val: +mse(XvaN, YvaN).toFixed(4) });
  }

  const preds = Xva.map((x) => predictRaw(m, x));
  const yAct = Yva.map((y) => y[0]);
  const yPred = preds.map((p) => p[0]);
  const mu = yAct.reduce((s, v) => s + v, 0) / yAct.length;
  const ssRes = yAct.reduce((s, v, i) => s + (v - yPred[i]) ** 2, 0);
  const ssTot = yAct.reduce((s, v) => s + (v - mu) ** 2, 0);
  const maeYield = yAct.reduce((s, v, i) => s + Math.abs(v - yPred[i]), 0) / yAct.length;
  const maeDay = Yva.reduce((s, y, i) => s + Math.abs(y[1] - preds[i][1]), 0) / Yva.length;
  return {
    model: m,
    lossCurve,
    r2Yield: 1 - ssRes / ssTot,
    maeYield,
    maeDay,
    residSdYield: Math.sqrt(ssRes / yAct.length),
    scatter: yAct.map((a, i) => ({ actual: +a.toFixed(2), predicted: +yPred[i].toFixed(2) })),
  };
}

function predictRaw(m: MLP, x: number[]) {
  const xn = x.map((v, j) => (v - m.xMean[j]) / m.xStd[j]);
  const o = forward(m, xn).at(-1)!;
  return o.map((v, j) => v * m.yStd[j] + m.yMean[j]);
}

export interface VillageForecast extends Village {
  yieldTHa: number;
  tonnes: number;
  harvestDay: number;
  sdTonnes: number;
}

export const CURRENT_SEASON_RAIN = -55; // 2026 kharif anomaly (simulated)

export function forecastSeason(villages: Village[], tr: TrainResult): VillageForecast[] {
  return villages.map((v) => {
    const [y, d] = predictRaw(tr.model, featurize(v, CURRENT_SEASON_RAIN));
    return {
      ...v,
      yieldTHa: +y.toFixed(2),
      tonnes: Math.round(y * v.paddyHa),
      harvestDay: Math.round(d),
      sdTonnes: Math.round(tr.residSdYield * v.paddyHa),
    };
  });
}

/* ---------------- straw-bank location optimiser (greedy p-median) ---------------- */
export interface Bank {
  id: string;
  lat: number;
  lon: number;
  distToPlant: number;
  assigned: string[];
  tonnes: number;
}

const distBetween = (a: { lat: number; lon: number }, b: { lat: number; lon: number }) =>
  1.25 * Math.hypot((a.lat - b.lat) * KM_LAT, (a.lon - b.lon) * KM_LON);

export function optimiseBanks(fc: VillageForecast[], k: number, radiusKm = 50): Bank[] {
  const pool = fc.filter((v) => v.distKm <= radiusKm);
  if (k <= 0) {
    return [
      {
        id: "Plant yard",
        lat: PLANT.lat,
        lon: PLANT.lon,
        distToPlant: 0,
        assigned: pool.map((v) => v.id),
        tonnes: pool.reduce((s, v) => s + v.tonnes, 0),
      },
    ];
  }
  const cand = pool;
  const chosen: VillageForecast[] = [];
  const costWith = (sites: VillageForecast[]) =>
    pool.reduce((s, v) => {
      let best = v.distKm * COST.fieldKm; // direct to plant
      for (const c of sites) best = Math.min(best, distBetween(v, c) * COST.fieldKm + c.distKm * COST.trunkKm);
      return s + best * v.tonnes;
    }, 0) +
    sites.length * COST.bankFixed;
  for (let i = 0; i < k; i++) {
    let best: VillageForecast | null = null;
    let bestCost = Infinity;
    for (const c of cand) {
      if (chosen.includes(c)) continue;
      const cst = costWith([...chosen, c]);
      if (cst < bestCost) {
        bestCost = cst;
        best = c;
      }
    }
    if (best) chosen.push(best);
  }
  const banks: Bank[] = chosen.map((c, i) => ({
    id: `Bank ${String.fromCharCode(65 + i)}`,
    lat: c.lat,
    lon: c.lon,
    distToPlant: c.distKm,
    assigned: [],
    tonnes: 0,
  }));
  for (const v of pool) {
    let bi = -1;
    let best = v.distKm * COST.fieldKm;
    banks.forEach((b, i) => {
      const c = distBetween(v, b) * COST.fieldKm + b.distToPlant * COST.trunkKm;
      if (c < best) {
        best = c;
        bi = i;
      }
    });
    if (bi >= 0) {
      banks[bi].assigned.push(v.id);
      banks[bi].tonnes += v.tonnes;
    }
  }
  return banks;
}

function haulCostPerT(v: VillageForecast, banks: Bank[]) {
  let best = v.distKm * COST.fieldKm;
  for (const b of banks) {
    if (b.id === "Plant yard") continue;
    best = Math.min(best, distBetween(v, b) * COST.fieldKm + b.distToPlant * COST.trunkKm);
  }
  return best;
}

/* ---------------- Monte Carlo season simulator ---------------- */
export interface Scenario {
  name: string;
  banks: number; // 0 = single yard at plant
  radiusKm: number;
  balers: number;
  participation: number; // share of farmers selling straw
  covered: boolean; // covered storage + IoT sensors
  forecastGuided: boolean; // AI baler dispatch
}

export const BASELINE: Scenario = {
  name: "Today (ad-hoc)",
  banks: 0,
  radiusKm: 25,
  balers: 20,
  participation: 0.35,
  covered: false,
  forecastGuided: false,
};
export const STRAWSENSE: Scenario = {
  name: "StrawSense AI",
  banks: 3,
  radiusKm: 45,
  balers: 18,
  participation: 0.55,
  covered: true,
  forecastGuided: true,
};

export interface RunResult {
  collected: number;
  burned: number;
  lost: number;
  consumed: number;
  utilisation: number;
  stockoutDays: number;
  costPerTConsumed: number;
  cbgT: number;
  revenueCr: number;
  marginCr: number;
  fire: boolean;
}

export interface SimSummary {
  scenario: Scenario;
  runs: number;
  util: { p10: number; p50: number; p90: number; mean: number };
  pAbove80: number;
  stockoutDaysP50: number;
  costP50: number;
  burnedP50: number;
  collectedP50: number;
  lostP50: number;
  co2AvoidedP50: number;
  revenueP50: number;
  marginP50: number;
  fireRate: number;
  hist: { bin: string; count: number }[];
  inventory: { day: number; label: string; stock: number; harvest: number }[];
  banks: Bank[];
}

const pct = (arr: number[], p: number) => {
  const s = [...arr].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.max(0, Math.floor(p * s.length)))];
};

const MONTHS = ["Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep"];
const dayLabel = (d: number) => {
  const lens = [31, 30, 31, 31, 28, 31, 30, 31, 30, 31, 31, 30];
  let m = 0;
  while (m < 11 && d >= lens[m]) {
    d -= lens[m];
    m++;
  }
  return `${d + 1} ${MONTHS[m]}`;
};

function simulateOnce(
  fc: VillageForecast[],
  sc: Scenario,
  banks: Bank[],
  r: ReturnType<typeof rng>,
  trace: boolean,
): { res: RunResult; inv?: SimSummary["inventory"] } {
  const pool = fc.filter((v) => v.distKm <= sc.radiusKm);
  // uncertain realised straw per village (NN error) and harvest timing
  const realised = pool.map((v) => {
    const part = Math.min(0.95, Math.max(0.05, r.normal(sc.participation, 0.06)));
    const t = Math.max(0, r.normal(v.tonnes, v.sdTonnes * (sc.forecastGuided ? 1 : 1.8))) * part;
    const start = Math.max(0, Math.round(v.harvestDay + r.normal(0, 2.5)));
    return { v, t, start, end: start + 18, left: t, haul: haulCostPerT(v, banks) };
  });
  const rainDays = new Set<number>();
  const nRain = r.poisson(4);
  for (let i = 0; i < nRain; i++) rainDays.add(Math.floor(r.uniform(5, 50)));
  const eff = sc.forecastGuided ? r.uniform(0.9, 0.98) : r.uniform(0.62, 0.8);
  const dailyCap = sc.balers * COST.balerCapTPD * eff;

  const L = sc.covered ? r.uniform(0.05, 0.1) : r.uniform(0.15, 0.25);
  const decay = 1 - Math.pow(1 - L, 1 / 300);
  const fireP = sc.covered ? 0.05 : 0.25;
  const fire = r.next() < fireP;
  const fireDay = Math.floor(r.uniform(70, 210));
  const fireLoss = r.uniform(0.1, 0.3);

  let stock = 2000; // carry-over from last season (t)
  let collected = 0,
    burned = 0,
    lost = 0,
    consumed = 0,
    stockout = 0,
    haulCost = 0,
    spot = 0;
  const inv: SimSummary["inventory"] = [];
  const maint = new Set(Array.from({ length: 15 }, (_, i) => 230 + i)); // 15-day shutdown in May

  for (let d = 0; d < 365; d++) {
    let harvestToday = 0;
    if (d < 75) {
      let cap = rainDays.has(d) ? 0 : dailyCap;
      const open = realised.filter((x) => d >= x.start && d <= x.end && x.left > 0);
      // AI: earliest-deadline-first; baseline: arbitrary order
      if (sc.forecastGuided) open.sort((a, b) => a.end - b.end);
      else open.sort(() => r.next() - 0.5);
      for (const x of open) {
        if (cap <= 0) break;
        const daysLeft = x.end - d + 1;
        const want = sc.forecastGuided ? Math.min(x.left, Math.max(x.left / daysLeft, x.left * 0.25)) : x.left / daysLeft;
        const take = Math.min(cap, want);
        x.left -= take;
        cap -= take;
        harvestToday += take;
        haulCost += take * x.haul;
      }
      for (const x of realised)
        if (d === x.end + 3 && x.left > 0) {
          burned += x.left;
          x.left = 0;
        }
    }
    collected += harvestToday;
    stock += harvestToday;
    const decayLoss = stock * decay;
    stock -= decayLoss;
    lost += decayLoss;
    if (fire && d === fireDay) {
      lost += stock * fireLoss;
      stock *= 1 - fireLoss;
    }
    if (!maint.has(d)) {
      if (d >= 75 && stock < PLANT.strawTPD) {
        const buy = Math.min(COST.spotMaxTPD, PLANT.strawTPD - stock);
        stock += buy;
        spot += buy;
      }
      const use = Math.min(PLANT.strawTPD, stock);
      if (use < PLANT.strawTPD * 0.6) stockout++;
      consumed += use;
      stock -= use;
    }
    if (trace && d % 5 === 0) inv.push({ day: d, label: dayLabel(d), stock: Math.round(stock), harvest: Math.round(harvestToday) });
  }
  const storageCost = collected * (sc.covered ? COST.coveredStorage : COST.openStorage);
  const fixed = banks.filter((b) => b.id !== "Plant yard").length * COST.bankFixed;
  const totalCost = collected * COST.baling + haulCost + storageCost + fixed + spot * COST.spotPrice;
  const cbgT = consumed * PLANT.cbgYield;
  const revenue = cbgT * PLANT.cbgPricePerT + consumed * PLANT.fomYield * PLANT.fomValuePerT;
  return {
    res: {
      collected,
      burned,
      lost,
      consumed,
      utilisation: Math.min(1, consumed / PLANT.annualNeed),
      stockoutDays: stockout,
      costPerTConsumed: consumed > 0 ? totalCost / consumed : 0,
      cbgT,
      revenueCr: revenue / 1e7,
      marginCr: (revenue - totalCost) / 1e7,
      fire,
    },
    inv: trace ? inv : undefined,
  };
}

export function runMonteCarlo(fc: VillageForecast[], sc: Scenario, runs = 1000, seed = 2026): SimSummary {
  const banks = optimiseBanks(fc, sc.banks, sc.radiusKm);
  const r = rng(seed);
  const results: RunResult[] = [];
  let inventory: SimSummary["inventory"] = [];
  for (let i = 0; i < runs; i++) {
    const { res, inv } = simulateOnce(fc, sc, banks, r, i === 0);
    if (inv) inventory = inv;
    results.push(res);
  }
  const util = results.map((x) => x.utilisation * 100);
  const bins = Array.from({ length: 10 }, (_, i) => ({ bin: `${i * 10}-${i * 10 + 10}%`, count: 0 }));
  util.forEach((u) => bins[Math.min(9, Math.floor(u / 10))].count++);
  const p = (f: (x: RunResult) => number, q = 0.5) => pct(results.map(f), q);
  return {
    scenario: sc,
    runs,
    util: { p10: pct(util, 0.1), p50: pct(util, 0.5), p90: pct(util, 0.9), mean: util.reduce((s, v) => s + v, 0) / runs },
    pAbove80: util.filter((u) => u >= 80).length / runs,
    stockoutDaysP50: p((x) => x.stockoutDays),
    costP50: p((x) => x.costPerTConsumed),
    burnedP50: p((x) => x.burned),
    collectedP50: p((x) => x.collected),
    lostP50: p((x) => x.lost),
    co2AvoidedP50: p((x) => x.collected * COST.co2PerTBurned),
    revenueP50: p((x) => x.revenueCr),
    marginP50: p((x) => x.marginCr),
    fireRate: results.filter((x) => x.fire).length / runs,
    hist: bins,
    inventory,
    banks,
  };
}

/* ---------------- harvest-window supply curve ---------------- */
export function harvestCurve(fc: VillageForecast[], sc: Scenario) {
  const pool = fc.filter((v) => v.distKm <= sc.radiusKm);
  const days = Array.from({ length: 60 }, (_, d) => ({ day: d, label: dayLabel(d), available: 0, capacity: 0 }));
  for (const v of pool)
    for (let d = v.harvestDay; d <= v.harvestDay + 18; d++)
      if (d >= 0 && d < 60) days[d].available += (v.tonnes * sc.participation) / 19;
  const cap = sc.balers * COST.balerCapTPD * (sc.forecastGuided ? 0.94 : 0.71);
  days.forEach((x) => {
    x.available = Math.round(x.available);
    x.capacity = Math.round(cap);
  });
  return days;
}

/* ---------------- bale-yard IoT monitor (simulated sensors) ---------------- */
export interface StackReading {
  stack: string;
  bank: string;
  moisture: number; // %
  coreTemp: number; // °C
  risk: "Low" | "Watch" | "High";
  action: string;
  trend: { day: number; temp: number; moisture: number }[];
}

export function storageStatus(banks: Bank[], seed = 99): StackReading[] {
  const r = rng(seed);
  const out: StackReading[] = [];
  const names = banks.filter((b) => b.id !== "Plant yard").map((b) => b.id);
  const list = names.length ? names : ["Plant yard"];
  for (const b of list)
    for (let s = 1; s <= 3; s++) {
      const hot = r.next() < 0.18;
      const wet = r.next() < 0.22;
      let t = r.uniform(28, 36);
      let m = r.uniform(10, 15);
      const trend = [];
      for (let d = 0; d < 14; d++) {
        t += hot ? r.uniform(0.8, 2.2) : r.normal(0, 0.6);
        m += wet ? r.uniform(0.3, 0.9) : r.normal(0, 0.25);
        trend.push({ day: d + 1, temp: +t.toFixed(1), moisture: +m.toFixed(1) });
      }
      const risk = t > 50 || m > 20 ? "High" : t > 42 || m > 17 ? "Watch" : "Low";
      out.push({
        stack: `${b}-S${s}`,
        bank: b,
        moisture: +m.toFixed(1),
        coreTemp: +t.toFixed(1),
        risk,
        action:
          risk === "High"
            ? t > 50
              ? "Break open stack, ventilate; move to plant first (FIFO)"
              : "Re-tarp and dispatch to plant within 5 days"
            : risk === "Watch"
              ? "Probe daily; schedule for next dispatch"
              : "No action",
        trend,
      });
    }
  return out;
}

export const fmtCr = (x: number) => `₹${x.toFixed(1)} cr`;
export const fmtT = (x: number) => `${Math.round(x).toLocaleString("en-IN")} t`;

/* ---------------- truck route optimiser (CVRP: Clarke–Wright savings + 2-opt) ---------------- */
export interface RouteStop {
  id: string;
  lat: number;
  lon: number;
  load: number; // t picked up
}
export interface TruckRoute {
  truck: string;
  depot: string;
  depotLat: number;
  depotLon: number;
  stops: RouteStop[];
  km: number;
  load: number;
  trips: number;
}
export interface RoutePlan {
  day: number;
  label: string;
  truckCapT: number;
  routes: TruckRoute[];
  shuttles: { village: string; depot: string; lat: number; lon: number; depotLat: number; depotLon: number; trips: number; km: number }[];
  trucksNeeded: number;
  trunk: { from: string; lat: number; lon: number; km: number; trips: number; tonnes: number }[];
  optimisedKm: number;
  naiveKm: number;
  savingPct: number;
  dieselSavedL: number;
  co2SavedKg: number;
  activeVillages: number;
  tonnes: number;
}

type P = { lat: number; lon: number };
const routeKm = (depot: P, stops: P[]) => {
  if (!stops.length) return 0;
  let k = distBetween(depot, stops[0]);
  for (let i = 1; i < stops.length; i++) k += distBetween(stops[i - 1], stops[i]);
  return k + distBetween(stops[stops.length - 1], depot);
};

function twoOpt<T extends P>(depot: P, stops: T[]): T[] {
  let best = [...stops];
  let improved = true;
  while (improved) {
    improved = false;
    for (let i = 0; i < best.length - 1; i++)
      for (let j = i + 1; j < best.length; j++) {
        const cand = [...best.slice(0, i), ...best.slice(i, j + 1).reverse(), ...best.slice(j + 1)];
        if (routeKm(depot, cand) + 1e-9 < routeKm(depot, best)) {
          best = cand;
          improved = true;
        }
      }
  }
  return best;
}

function clarkeWright(depot: P, stops: RouteStop[], cap: number): RouteStop[][] {
  // split oversized pickups into full-truck shuttles + remainder
  const nodes: RouteStop[] = [];
  for (const s of stops) {
    let left = s.load;
    while (left > cap) {
      nodes.push({ ...s, load: cap });
      left -= cap;
    }
    if (left > 0.5) nodes.push({ ...s, load: left });
  }
  let routes = nodes.map((n) => [n]);
  const savings: { i: number; j: number; s: number }[] = [];
  for (let i = 0; i < nodes.length; i++)
    for (let j = i + 1; j < nodes.length; j++)
      savings.push({ i, j, s: distBetween(depot, nodes[i]) + distBetween(depot, nodes[j]) - distBetween(nodes[i], nodes[j]) });
  savings.sort((a, b) => b.s - a.s);
  const routeOf = (n: RouteStop) => routes.findIndex((r) => r.includes(n));
  for (const { i, j } of savings) {
    const a = nodes[i],
      b = nodes[j];
    const ra = routeOf(a),
      rb = routeOf(b);
    if (ra < 0 || rb < 0 || ra === rb) continue;
    const A = routes[ra],
      B = routes[rb];
    if (A.reduce((s, x) => s + x.load, 0) + B.reduce((s, x) => s + x.load, 0) > cap) continue;
    let merged: RouteStop[] | null = null;
    if (A[A.length - 1] === a && B[0] === b) merged = [...A, ...B];
    else if (B[B.length - 1] === b && A[0] === a) merged = [...B, ...A];
    else if (A[0] === a && B[0] === b) merged = [...A.reverse(), ...B];
    else if (A[A.length - 1] === a && B[B.length - 1] === b) merged = [...A, ...B.reverse()];
    if (!merged) continue;
    routes = routes.filter((_, k) => k !== ra && k !== rb);
    routes.push(merged);
  }
  return routes.map((r) => twoOpt(depot, r));
}

export function planTruckRoutes(fc: VillageForecast[], sc: Scenario, day: number, truckCapT = 12): RoutePlan {
  const banks = optimiseBanks(fc, sc.banks, sc.radiusKm);
  const depots = banks.map((b) => ({ id: b.id, lat: b.lat, lon: b.lon, dist: b.distToPlant, villages: new Set(b.assigned) }));
  const active = fc.filter((v) => v.distKm <= sc.radiusKm && day >= v.harvestDay && day <= v.harvestDay + 18);
  const routes: TruckRoute[] = [];
  const shuttles: RoutePlan["shuttles"] = [];
  const trunk: RoutePlan["trunk"] = [];
  let naiveKm = 0;
  let tonnes = 0;
  let truckNo = 1;
  for (const d of depots) {
    const vs = active.filter((v) => d.villages.has(v.id));
    if (!vs.length) continue;
    const remainders: RouteStop[] = [];
    let dayT = 0;
    for (const v of vs) {
      const load = (v.tonnes * sc.participation) / 19;
      dayT += load;
      // today: every load driven straight to the plant yard and back
      naiveKm += Math.ceil(load / truckCapT) * 2 * v.distKm;
      const full = Math.floor(load / truckCapT);
      if (full > 0) {
        const km = full * 2 * distBetween(d, v);
        shuttles.push({ village: v.id, depot: d.id, lat: v.lat, lon: v.lon, depotLat: d.lat, depotLon: d.lon, trips: full, km: +km.toFixed(1) });
      }
      const rem = load - full * truckCapT;
      if (rem > 0.5) remainders.push({ id: v.id, lat: v.lat, lon: v.lon, load: rem });
    }
    tonnes += dayT;
    for (const r of clarkeWright(d, remainders, truckCapT))
      routes.push({
        truck: `T-${String(truckNo++).padStart(2, "0")}`,
        depot: d.id,
        depotLat: d.lat,
        depotLon: d.lon,
        stops: r.map((x) => ({ ...x, load: +x.load.toFixed(1) })),
        km: +routeKm(d, r).toFixed(1),
        load: +r.reduce((t, x) => t + x.load, 0).toFixed(1),
        trips: 1,
      });
    if (d.id !== "Plant yard") {
      const trips = Math.ceil(dayT / 25); // 25 t trucks bank -> plant
      trunk.push({ from: d.id, lat: d.lat, lon: d.lon, km: +(trips * 2 * d.dist).toFixed(1), trips, tonnes: Math.round(dayT) });
    }
  }
  const optimisedKm =
    routes.reduce((t, r) => t + r.km, 0) + shuttles.reduce((t, x) => t + x.km, 0) + trunk.reduce((t, x) => t + x.km, 0);
  const saved = Math.max(0, naiveKm - optimisedKm);
  return {
    day,
    label: dayLabel(day),
    truckCapT,
    routes,
    shuttles,
    trucksNeeded: Math.ceil(optimisedKm / 180), // ~180 km per truck-day
    trunk,
    optimisedKm: Math.round(optimisedKm),
    naiveKm: Math.round(naiveKm),
    savingPct: naiveKm > 0 ? +((saved / naiveKm) * 100).toFixed(1) : 0,
    dieselSavedL: Math.round(saved * 0.3), // ~0.3 L/km loaded tractor-trolley / truck
    co2SavedKg: Math.round(saved * 0.3 * 2.68),
    activeVillages: active.length,
    tonnes: Math.round(tonnes),
  };
}

/* ---------- circular loop: what the plant gives back ---------- */
// Straw-for-Soil: every farmer who sells straw gets fermented organic manure (FOM)
// back from the plant. The rest of the FOM is sold through fertiliser partners
// with Market Development Assistance (₹1,500/t). CO2 stripped during upgrading is
// captured for industrial / food-grade use or carbon credits.
export const LOOP = {
  fomReturnPerTStraw: 0.25, // t FOM returned free per t straw sold (≈38% of FOM made)
  fomRetailValue: 3000, // ₹/t farmer-side value of FOM (assumption: ₹2–5/kg market range)
  mdaPerT: 1500, // ₹/t Market Development Assistance on FOM sold
  co2PerTCbg: 2.2, // t biogenic CO2 removed per t CBG (raw biogas ~45% CO2 by volume)
  strawPerAcre: 2.4, // t paddy straw per acre
  ureaKgPerTFom: 6, // kg urea-equivalent N per t FOM (~1.2% N, ~50% available)
};

export function circularLoop(s: SimSummary) {
  const used = (s.util.p50 / 100) * PLANT.annualNeed;
  const fom = used * PLANT.fomYield;
  const toFarmers = Math.min(fom, s.collectedP50 * LOOP.fomReturnPerTStraw);
  const sold = fom - toFarmers;
  const cbg = used * PLANT.cbgYield;
  const fomPerAcre = LOOP.strawPerAcre * LOOP.fomReturnPerTStraw;
  return {
    strawUsedT: Math.round(used),
    fomMadeT: Math.round(fom),
    fomToFarmersT: Math.round(toFarmers),
    fomSoldT: Math.round(sold),
    fomToFarmersValueCr: +((toFarmers * LOOP.fomRetailValue) / 1e7).toFixed(2),
    mdaCr: +((sold * LOOP.mdaPerT) / 1e7).toFixed(2),
    co2CapturableT: Math.round(cbg * LOOP.co2PerTCbg),
    farmerFomPerAcreT: +fomPerAcre.toFixed(2),
    farmerValuePerAcre: Math.round(fomPerAcre * LOOP.fomRetailValue),
    ureaSavedT: Math.round((toFarmers * LOOP.ureaKgPerTFom) / 1000),
  };
}
