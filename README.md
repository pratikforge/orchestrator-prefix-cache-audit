# Prefix-Cache Thrashing in Multi-Model Agentic Orchestration

An empirical audit of prompt prefix caching across **46,771 deduplicated inference calls** (**6.86 billion input tokens**, 546 sessions, October to December 2026), comparing Orchestrator mode, steady-state Single-Model execution, manual model-selector switching, native `/swarm` teams, and direct `invoke_subagent` spawns.

## Paper Downloads

- **[Orchestrator_Caching_Empirical_Whitepaper.pdf](./Orchestrator_Caching_Empirical_Whitepaper.pdf)** (22-page formatted research paper with all 9 figures and 11 tables)
- **[Orchestrator_Caching_Empirical_Whitepaper.md](./Orchestrator_Caching_Empirical_Whitepaper.md)** (Markdown version)
- **[Orchestrator_Caching_Empirical_Whitepaper.docx](./Orchestrator_Caching_Empirical_Whitepaper.docx)** (Microsoft Word version)

## Headline Empirical Findings

- **3.18x to 3.70x Higher Uncached Input Burn:** Active Orchestrator calls (<5 min gap, non-checkpoint, n=5,200) average **23,706** uncached input tokens/call (90.46% hit rate) vs. **6,415** in steady-state single-model mode (97.07% hit rate, n=2,012; Welch `t=15.76`, `p=2.28e-55`), with P95 exploding **16.1x** (182.9k vs. 11.4k).
- **Confounder-Controlled:** The penalty widens to **5.30x** in 300k-450k contexts (91.25% vs. 98.37% hit) and holds in **5 of 5** dual-mode projects run on the exact same codebases (2.13x to 8.08x).
- **Pareto Tail Concentration:** Normal mid-turn tool loops cache cleanly (98.3% hit; 72.8% of calls = 13.0% of burn). Just **15.8%** of active calls cause **83.7%** (103.2M tokens) of Orchestrator's uncached burn.
- **Helium 120-Second Eviction Cliff:** Across 411 Helium-family survival observations, maximum observed cache survival was 106 seconds, dropping to **0/34 hits (0.0%)** at >=2 minutes, directly colliding with 2-5 minute planning turns (84.2% cold misses on Neon-to-Helium switches).
- **Reproducible `Wakeup #1` Prefix-Reversion Defect:** On `gemini-4-hydrogen-medium`, **86.8%** (165/190) of first post-`exit_plan_mode` turn wakeups (<180s) reverted to an older prefix watermark and **46.3%** (88/190) collapsed to the static system prompt (~24k-32k), vs. **0.5%** on Wakeup #2+ (`p=8.85e-33`) and **0.0%** in single-model mode (`p=6.37e-13`).
- **Economic Breakeven Inversion (90% Cache Discount, `alpha = 0.10`):** Observed thrashing requires an executor priced below **0.547x** of the planner (**0.451x** with Helium) just to break even on input cost. Fixing `Wakeup #1` and aligning executor TTLs lifts breakeven to **0.819x**.
- **Manual Selector Switching vs. `/swarm` vs. Direct Subagents:** Mid-thread manual switches share context but isolate prefix caches (**18/18** first-visit switches and **11/12** same-family effort shifts hit 0% cache). Pure `/swarm` workers (94.31%-94.69% active hit) and direct subagents (94.44% all-eras) perform 0 internal switches and start fresh at ~11k-21k tokens, though Helium XHigh swarm workers suffer **100.0% (16/16)** cache eviction on >=2 min `swarm_wait` pauses (`p=4.97e-10` vs. Hydrogen Medium).

## Figures

| Figure | Description |
| --- | --- |
| [fig1_mode_comparison.png](./figures/fig1_mode_comparison.png) | Active cache hit rates (95% bootstrap CI) and heavy-tail uncached token percentiles |
| [fig2_context_and_paired.png](./figures/fig2_context_and_paired.png) | Context-length stratified burn (up to 5.30x) and 5/5 dual-mode paired project comparisons |
| [fig3_attribution_waterfall.png](./figures/fig3_attribution_waterfall.png) | Mutually exclusive Pareto attribution of 123.27M active Orchestrator uncached tokens |
| [fig4_survival_curves.png](./figures/fig4_survival_curves.png) | Per-model prefix-cache survival curves exposing Helium's 120-second eviction cliff |
| [fig5_wakeup1_forensic.png](./figures/fig5_wakeup1_forensic.png) | Forensic breakdown and step-level trace of the `Wakeup #1` prefix-reversion defect |
| [fig6_switch_matrix_and_weekly.png](./figures/fig6_switch_matrix_and_weekly.png) | Planner-to-executor handoff asymmetry and 6-week longitudinal persistence |
| [fig7_cost_breakeven.png](./figures/fig7_cost_breakeven.png) | Parametric input cost breakeven curves and context-by-price heatmap (`alpha = 0.10`) |
| [fig8_manual_selector_switches.png](./figures/fig8_manual_selector_switches.png) | Manual model-selector switch outcomes and `Neon High -> Helium High -> Neon High` trace |
| [fig9_swarm_vs_subagent.png](./figures/fig9_swarm_vs_subagent.png) | `/swarm` vs. direct `invoke_subagent` comparison and `swarm_wait` idle cache eviction |
