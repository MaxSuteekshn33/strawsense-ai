# StrawSense AI

Agentic feedstock intelligence for compressed-biogas (CBG) plants. Prototype for **HP Power Lab 3.0 (HPRGE track)**, built around HPCL's 100 TPD paddy-straw CBG plant at Badaun, UP.

**Problem.** The plant needs 100 t of straw a day for 350 days, but each village's straw can only be collected in an ~18-day harvest window. Straw that isn't collected is burned, and stored straw loses 15–25% a year.

## What the dashboard does

| Module | Method |
|---|---|
| Supply forecast | Neural network (MLP 6→16→10→2, tanh, Adam; pure TypeScript) predicts collectable straw t/ha and harvest date per village cluster |
| Season risk | Monte Carlo: 1,000 seasons per scenario with uncertain yield, timing, rain days, farmer participation, storage loss and stack fires |
| Straw banks | Greedy p-median optimiser places banks to minimise haulage cost |
| Truck routes | Capacitated vehicle routing: full-load shuttles, Clarke–Wright savings + 2-opt for part-loads, 25 t trunk runs to the plant |
| Bale-yard monitor | Moisture and core-temperature probes per stack, fire-risk alerts |
| Agent | Claude (`claude-opus-5-5`) calls all of the above as tools and writes the season plan; falls back to a rule-based planner that calls the same tools when no API key is set |

## Run locally

```bash
npm install
npm run dev
```

To enable the LLM agent, set `ANTHROPIC_API_KEY` in your environment (or in the Vercel project settings).

## Data

Village-level data is **simulated**, calibrated to public figures: Badaun plant 100 TPD straw → ~14 TPD CBG (PIB, Jan 2024); CBG price ~₹98/kg (GOBARdhan CBG scheme, Sep 2026); straw collection ₹1,330/t at 15 km → ₹2,500–3,000/t at 50 km and 15–25% storage loss (CEEW, 2025). In a pilot, inputs would come from Sentinel-2 NDVI, IMD rainfall, land records and plant weighbridge data. Not an official HPCL tool.
