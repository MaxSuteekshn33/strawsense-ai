"use client";
import { PLANT, type VillageForecast, type Bank, type RoutePlan } from "@/lib/engine";

const W = 560;
const H = 460;
const KM_LAT = 111;
const KM_LON = 111 * Math.cos((28.03 * Math.PI) / 180);
const SCALE = 4.2; // px per km

const proj = (lat: number, lon: number) => ({
  x: W / 2 + (lon - PLANT.lon) * KM_LON * SCALE,
  y: H / 2 - (lat - PLANT.lat) * KM_LAT * SCALE,
});

const ROUTE_COLORS = ["#d9480f", "#7048e8", "#1971c2", "#0c8599", "#e8590c", "#9c36b5", "#2f9e44", "#c2255c", "#5c940d", "#364fc7"];

function dayColor(d: number) {
  // early harvest = yellow, late = deep green
  const t = Math.max(0, Math.min(1, d / 28));
  const r = Math.round(250 - t * 200);
  const g = Math.round(190 - t * 40);
  const b = Math.round(40 + t * 40);
  return `rgb(${r},${g},${b})`;
}

export default function CatchmentMap({
  fc,
  banks,
  plan,
  showRoutes,
}: {
  fc: VillageForecast[];
  banks: Bank[];
  plan: RoutePlan | null;
  showRoutes: boolean;
}) {
  const plant = proj(PLANT.lat, PLANT.lon);
  const maxT = Math.max(...fc.map((v) => v.tonnes));
  const active = new Set(plan ? plan.shuttles.map((s) => s.village).concat(plan.routes.flatMap((r) => r.stops.map((x) => x.id))) : []);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto rounded-xl bg-[#f3f7ef]" role="img" aria-label="Catchment map with straw banks and truck routes">
      <defs>
        <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" fill="#1b4332" />
        </marker>
      </defs>
      {[15, 30, 45].map((km) => (
        <g key={km}>
          <circle cx={plant.x} cy={plant.y} r={(km / 1.25) * SCALE} fill="none" stroke="#95b48a" strokeDasharray="4 4" />
          <text x={plant.x + (km / 1.25) * SCALE * 0.71 + 3} y={plant.y - (km / 1.25) * SCALE * 0.71} fontSize="10" fill="#5f7a55">
            {km} km road
          </text>
        </g>
      ))}
      {/* villages */}
      {fc.map((v) => {
        const p = proj(v.lat, v.lon);
        const r = 3 + 9 * Math.sqrt(v.tonnes / maxT);
        const on = active.has(v.id);
        return (
          <circle key={v.id} cx={p.x} cy={p.y} r={r} fill={dayColor(v.harvestDay)} fillOpacity={showRoutes && plan ? (on ? 0.95 : 0.25) : 0.8} stroke={on && showRoutes ? "#1b4332" : "white"} strokeWidth={on && showRoutes ? 1.5 : 0.8}>
            <title>{`${v.id}: ${v.tonnes.toLocaleString("en-IN")} t forecast, harvest ~day ${v.harvestDay} after 1 Oct, ${v.distKm} km`}</title>
          </circle>
        );
      })}
      {/* routes */}
      {showRoutes && plan && (
        <g>
          {plan.shuttles.map((s, i) => {
            const a = proj(s.lat, s.lon);
            const b = proj(s.depotLat, s.depotLon);
            return <line key={`s${i}`} x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke="#495057" strokeWidth={Math.min(5, 1.2 + s.trips * 0.5)} strokeOpacity={0.55} />;
          })}
          {plan.routes.filter((r) => r.km > 0.5).map((r, i) => {
            const d = proj(r.depotLat, r.depotLon);
            const pts = [d, ...r.stops.map((s) => proj(s.lat, s.lon)), d];
            return (
              <polyline
                key={r.truck}
                points={pts.map((p) => `${p.x},${p.y}`).join(" ")}
                fill="none"
                stroke={ROUTE_COLORS[i % ROUTE_COLORS.length]}
                strokeWidth={2.4}
                strokeLinejoin="round"
                markerMid="url(#arrow)"
              >
                <title>{`${r.truck}: ${r.depot} → ${r.stops.map((s) => s.id).join(" → ")} → ${r.depot} · ${r.load} t · ${r.km} km`}</title>
              </polyline>
            );
          })}
          {plan.trunk.map((t) => {
            const a = proj(t.lat, t.lon);
            return <line key={t.from} x1={a.x} y1={a.y} x2={plant.x} y2={plant.y} stroke="#1b4332" strokeWidth={3.5} strokeDasharray="10 5" markerEnd="url(#arrow)" />;
          })}
        </g>
      )}
      {/* banks */}
      {banks
        .filter((b) => b.id !== "Plant yard")
        .map((b) => {
          const p = proj(b.lat, b.lon);
          return (
            <g key={b.id}>
              <rect x={p.x - 8} y={p.y - 8} width={16} height={16} rx={3} fill="#1b4332" stroke="white" strokeWidth={2} />
              <text x={p.x + 11} y={p.y + 4} fontSize="11" fontWeight={700} fill="#1b4332">
                {b.id}
              </text>
            </g>
          );
        })}
      {/* plant */}
      <g>
        <circle cx={plant.x} cy={plant.y} r={12} fill="#f08c00" stroke="white" strokeWidth={3} />
        <text x={plant.x} y={plant.y + 4} textAnchor="middle" fontSize="11" fontWeight={800} fill="white">
          CBG
        </text>
        <text x={plant.x + 15} y={plant.y + 22} fontSize="11" fontWeight={700} fill="#7a4b00">
          Badaun plant
        </text>
      </g>
      {/* legend */}
      <g transform={`translate(10, ${H - 74})`} fontSize="10" fill="#344e41">
        <rect width="196" height="66" rx="6" fill="white" fillOpacity={0.85} />
        <circle cx="12" cy="13" r="5" fill={dayColor(0)} />
        <circle cx="24" cy="13" r="5" fill={dayColor(14)} />
        <circle cx="36" cy="13" r="5" fill={dayColor(28)} />
        <text x="46" y="16">Village: early → late harvest</text>
        <rect x="7" y="25" width="10" height="10" rx="2" fill="#1b4332" />
        <text x="24" y="34">Straw bank (optimised)</text>
        <line x1="6" y1="49" x2="20" y2="49" stroke="#d9480f" strokeWidth={2.4} />
        <text x="24" y="52">Truck route</text>
        <line x1="92" y1="49" x2="106" y2="49" stroke="#1b4332" strokeWidth={3} strokeDasharray="5 3" />
        <text x="110" y="52">Trunk to plant</text>
      </g>
    </svg>
  );
}
