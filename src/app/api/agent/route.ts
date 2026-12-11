import Anthropic from "@anthropic-ai/sdk";
import { betaZodTool } from "@anthropic-ai/sdk/helpers/beta/zod";
import { z } from "zod/v4";
import { plannerRun, toolForecast, toolSimulate, toolBanks, toolStorage, toolRoutes, toolLoop, type TraceStep } from "@/lib/agent";

export const maxDuration = 120;

const SYSTEM = `You are StrawSense, the feedstock-planning agent for HPCL Renewable & Green Energy's compressed-biogas (CBG) plant at Badaun, Uttar Pradesh.
The plant needs 100 t/day of paddy straw for 350 days (35,000 t/yr) but straw can only be collected in a ~3-week harvest window per village in Oct–Nov.
Use your tools to forecast supply, compare scenarios with Monte Carlo simulation, place straw banks, plan optimal truck routes for the peak harvest day, plan the Straw-for-Soil manure loop (manure back to farmers as their incentive) and check bale-yard sensors before you recommend anything.
Always compare against the baseline scenario (banks=0, radiusKm=25, participation=0.35, covered=false, forecastGuided=false).
Write a concise plan for the plant manager: 4–5 numbered actions with the numbers that justify each, then one line on impact (utilisation, margin, CO2 avoided) and one line on risks.
State that the data is simulated and calibrated to public figures. Use ₹ and Indian number formatting.`;

export async function POST(req: Request) {
  const { question } = (await req.json().catch(() => ({}))) as { question?: string };
  const q = question?.trim() || "Plan next season's straw supply to keep the plant above 85% utilisation at the lowest cost.";

  if (!process.env.ANTHROPIC_API_KEY) {
    const { trace, memo } = plannerRun(q);
    return Response.json({ mode: "planner", trace, memo });
  }

  const trace: TraceStep[] = [];
  const log = (tool: string, input: Record<string, unknown>, out: unknown) => {
    const s = JSON.stringify(out);
    trace.push({ tool, input, summary: s.length > 160 ? s.slice(0, 157) + "…" : s });
    return s;
  };

  const tools = [
    betaZodTool({
      name: "forecast_straw_supply",
      description: "Neural-network forecast of collectable paddy straw (tonnes) and harvest timing for the plant's catchment villages, with validation accuracy.",
      inputSchema: z.object({}),
      run: async () => log("forecast_straw_supply", {}, toolForecast()),
    }),
    betaZodTool({
      name: "run_monte_carlo",
      description: "Run 600 Monte Carlo seasons for a supply scenario. Returns utilisation percentiles, probability of >80% utilisation, cost per tonne, storage losses, margin and CO2 avoided.",
      inputSchema: z.object({
        banks: z.number().int().min(0).max(8).describe("Number of straw banks; 0 = single yard at the plant"),
        radiusKm: z.number().min(10).max(50).optional(),
        balers: z.number().int().min(8).max(40).optional(),
        participation: z.number().min(0.1).max(0.9).optional().describe("Share of farmers selling straw"),
        covered: z.boolean().optional().describe("Covered stacks with moisture/temperature sensors"),
        forecastGuided: z.boolean().optional().describe("AI baler dispatch from the forecast"),
      }),
      run: async (input) => log("run_monte_carlo", input, toolSimulate(input)),
    }),
    betaZodTool({
      name: "optimise_straw_banks",
      description: "Choose k straw-bank locations that minimise haulage cost (greedy p-median) and list the villages each serves.",
      inputSchema: z.object({ k: z.number().int().min(1).max(8), radiusKm: z.number().min(10).max(50).optional() }),
      run: async ({ k, radiusKm }) => log("optimise_straw_banks", { k, radiusKm }, toolBanks(k, radiusKm)),
    }),
    betaZodTool({
      name: "check_bale_yard_sensors",
      description: "Latest moisture and core-temperature readings for every straw stack, with risk level and suggested action.",
      inputSchema: z.object({ banks: z.number().int().min(1).max(8) }),
      run: async ({ banks }) => log("check_bale_yard_sensors", { banks }, toolStorage(banks)),
    }),
    betaZodTool({
      name: "plan_manure_loop",
      description: "Straw-for-Soil circular loop for a scenario: fermented organic manure (FOM) made, how much goes back free to farmers who sell straw, how much is sold with Market Development Assistance (₹1,500/t), farmer value per acre, and biogenic CO2 capturable at the upgrader.",
      inputSchema: z.object({ banks: z.number().int().min(0).max(8).optional(), balers: z.number().int().min(8).max(40).optional() }),
      run: async (input) => log("plan_manure_loop", input, toolLoop(input)),
    }),
    betaZodTool({
      name: "plan_truck_routes",
      description: "Optimise truck paths for one harvest day: full-load shuttles from villages to their straw bank, multi-stop routes for part-loads (Clarke-Wright savings + 2-opt), and 25 t trunk runs bank -> plant. Compares km against hauling every load straight to the plant.",
      inputSchema: z.object({
        day: z.number().int().min(0).max(45).describe("Days after 1 October (harvest peak is around day 15-25)"),
        banks: z.number().int().min(1).max(8),
      }),
      run: async ({ day, banks }) => log("plan_truck_routes", { day, banks }, toolRoutes(day, banks)),
    }),
  ];

  try {
    const client = new Anthropic();
    const final = await client.beta.messages.toolRunner({
      model: "claude-opus-5-5",
      max_tokens: 16000,
      output_config: { effort: "medium" },
      betas: ["server-side-fallback-2026-07-01"],
      fallbacks: "default",
      system: SYSTEM,
      tools,
      messages: [{ role: "user", content: q }],
      max_iterations: 14,
    });
    if (final.stop_reason === "refusal") throw new Error("Model declined the request");
    const memo = final.content
      .filter((b) => b.type === "text")
      .map((b) => (b as { text: string }).text)
      .join("\n");
    return Response.json({ mode: "llm", model: final.model, trace, memo });
  } catch (err) {
    const { trace: t2, memo } = plannerRun(q);
    return Response.json({ mode: "planner", error: err instanceof Error ? err.message : String(err), trace: t2, memo });
  }
}
