# Prefix-Cache Thrashing in Multi-Model Agentic Orchestration
*An Empirical Audit of Orchestrator Mode, /swarm, Direct Subagents, Manual Model Switching, and Single-Model Execution*

December 22, 2026  |  46,771 deduplicated inference calls across 546 conversations (6.86B input tokens, Oct-Dec 2026)

---

## Abstract

Multi-model agentic orchestration ('Orchestrator mode') aims to reduce inference cost and latency by pairing a high-reasoning planner model with a cheaper, faster executor model across the same conversation history. This architecture implicitly assumes that prompt prefix caching remains effective across planner-to-executor handoffs. To test that assumption empirically and benchmark it against alternative multi-model workflows, we audited 46,771 deduplicated model inference calls spanning 546 local agentic conversations (6.86 billion input tokens) recorded between October and December 2026. In active work windows (<5 min inter-call gap, excluding compaction checkpoints), Orchestrator mode (n=5,200 calls, 12 root conversations) achieved a 90.46% token-weighted cache hit rate versus 96.60% in contemporary single-model sessions (n=2,021) and 97.07% in steady-state single-model sessions (n=2,012). Although median uncached input per call is nearly identical (3,158 vs. 3,096 tokens), Orchestrator exhibits a severe heavy-tail cache failure distribution: mean uncached input burn is 23,706 vs. 6,415 tokens/call (3.70x higher; Welch t=15.76, p=2.28e-55; 3.18x vs. all labeled single-model calls, p=8.64e-44), and P95 uncached burn reaches 182,931 vs. 11,392 tokens (16.1x). The penalty persists across every context-size stratum (widening to 5.30x at 300k-450k tokens) and within all 5 dual-mode projects (2.13x to 8.08x). Forensic analysis attributes 83.7% (103.2M tokens) of Orchestrator's active uncached burn to 15.8% of calls, driven by three structural defects: (1) non-shared per-model prefix caches with asymmetric dormancy expiry, (2) a ~120-second hard cache eviction cliff on the Helium model family (0/34 hits at >=2 min, causing 84.2% cold misses on Neon-to-Helium switches), and (3) a reproducible Orchestrator-only 'Wakeup #1' prefix-reversion bug on gemini-4-hydrogen-medium (86.8% reversion and 46.3% system-prompt-only collapse on first turn wakeup vs. 0.5% on subsequent wakeups, Fisher p=8.85e-33, and 0.0% in single-model mode, p=6.37e-13). Extending the audit to manual model-selector switches (n=35 mid-thread switches >40k context), native /swarm workers (n=111 workers), and direct invoke_subagent spawns (n=321 workers) confirms that manual switching shares conversation context but never shares prefix cache (18/18 first-visit switches hit 0% cache, mean 224.1k uncached), whereas both /swarm workers (94.69% active hit all eras; 94.31% labeled) and direct subagents (94.44% active hit all eras) avoid internal model switching entirely and start fresh at ~11k-21k tokens, though Helium XHigh swarm workers suffer 100.0% (16/16) cache expiry on board-wait pauses >=2 min (Fisher p=4.97e-10). Parametric cost modeling at a standard 90% cache-read discount (alpha=0.10) demonstrates that an Orchestrator executor must be priced below 0.547x of the planner (0.451x in the Helium era) merely to break even on input cost, whereas fixing the Wakeup #1 defect and aligning executor TTLs raises the breakeven threshold to 0.819x.

## Key Findings

- 3.18x to 3.70x Higher Uncached Input Burn: Active Orchestrator calls average 23,706 uncached input tokens/call vs. 7,461 for all contemporary single-model calls (3.18x, Welch p=8.64e-44), 6,415 for steady-state single-model calls (3.70x, p=2.28e-55), and 4,749 for the historical single-model baseline (4.99x).
- Heavy-Tail Thrashing Masked by Medians: While P50 uncached input is virtually identical (3,158 vs. 3,096 tokens), Orchestrator P95 explodes to 182,931 vs. 11,392 tokens (16.1x), and catastrophic <50%-hit calls occur 5.03x more frequently (8.37% vs. 1.78%, Fisher p=9.87e-30).
- Confounder-Proof Across Context Size and Same-Project Pairs: Stratifying by prompt size shows the gap widens to 5.30x in the 300k-450k agentic zone (31,938 vs. 6,021 uncached/call). Across 5 dual-mode projects run on identical codebases, Orchestrator burned 2.13x to 8.08x more uncached input in 5 out of 5 projects.
- Reproducible 'Wakeup #1' Prefix-Reversion Bug: On gemini-4-hydrogen-medium, 86.8% (165/190) of first post-switch turn wakeups (<180s) reverted to an older prefix watermark and 46.3% (88/190) collapsed to the static system prompt alone (~24k-32k tokens), compared with 0.5% (1/204) on Wakeup #2+ (p=8.85e-33) and 0.0% (0/54) in single-model mode (p=6.37e-13).
- Helium 120-Second Hard Eviction Cliff: Across 411 Helium-family calls, maximum observed cache survival was 106 seconds, with 0/34 hits (0.0%) at >=2 minutes. Because planner turns typically keep the executor idle for 2-5 minutes, 84.2% of Neon-High-to-Helium-Medium handoffs suffer complete cold misses (13.8% hit rate).
- Manual Model-Selector Switching Shares Context, Never Cache: Across 35 mid-thread labeled selector switches (>40k context), 18/18 (100.0%) first-visit switches and 11/12 (91.7%) same-family effort shifts returned 0 cached tokens (e.g., Neon High -> Helium High at step 1930 of conv. 9ebc264e: 336,939 uncached, 0 cached), while returning to Neon High 59 minutes later matched its own 372,553-token cache (97.4% hit).
- /swarm & Direct Subagents Beat Orchestrator Per-Call, With Two Caveats: Pure /swarm workers (85 labeled, 94.31% active hit, 6,163 uncached/call) and direct invoke_subagent spawns (321 all-eras, 94.44% active hit) perform 0 internal switches and start fresh at ~11k-21k tokens (16x cheaper than a 340k selector switch). However, /swarm multiplies aggregate burn by K parallel workers and Helium XHigh swarm workers suffer 100.0% (16/16) cache eviction on >=2 min board waits (vs. 21.3% on Hydrogen Medium, Fisher p=4.97e-10).
- Economic Breakeven Inversion: At a 90% cache-read discount (alpha=0.10), observed cache thrashing forces the Orchestrator executor to be priced below 0.547x of the planner (0.451x with Helium) just to break even on input cost. At a 0.50x executor price ratio, Helium-era Orchestrator costs 6.1% MORE than running the frontier model continuously.

## 1. Introduction and Problem Statement

### 1.1 The Multi-Model Orchestration Premise

Modern coding agents increasingly rely on multi-model orchestration ('Orchestrator mode'): a high-reasoning frontier planner model analyzes requirements, inspects the repository, and drafts an execution plan, then invokes an explicit handoff tool (such as exit_plan_mode) to delegate file edits, terminal verification, and iterative debugging to a faster, lower-cost executor model. On paper, offloading 60% to 70% of agentic turns to a model priced at a fraction of the frontier planner appears strictly dominant on both monetary cost and quota consumption.

However, long-horizon coding agents operate in a radically different economic regime from single-turn chat. Because every tool invocation re-sends the full conversation transcript, system instructions, tool schemas, and accumulated file observations, steady-state agentic inference depends overwhelmingly on server-side KV prefix caching. When a model maintains a 97% to 98% prefix cache hit rate at a 90% cache-read discount (alpha = 0.10), effective input billing drops by nearly an order of magnitude. Conversely, a single full cache miss on a 300,000-token context forces the user to pay the equivalent of roughly 10 to 15 normal cached turns in a single step.

### 1.2 Research Questions

Motivated by user-reported quota anomalies in long-running Orchestrator sessions and practical questions about alternative multi-model workflows, this study conducts a large-scale forensic audit of locally persisted Antigravity conversation transcripts to answer six empirical questions:

- RQ1 (Empirical Overhead): How do token-weighted cache hit rates, mean uncached input burn, and tail-burn percentiles (P90, P95, P99) compare between Orchestrator mode and equivalent single-model execution across a large multi-project sample?
- RQ2 (Confounder Control): Does the caching gap persist after controlling for prompt context window size and comparing Orchestrator vs. single-model segments within the exact same projects and codebases?
- RQ3 (Failure Attribution): Which exact events account for the excess uncached tokens in Orchestrator mode, and how much stems from unavoidable cross-model switching vs. fixable harness or serving-layer defects?
- RQ4 (Cache Survival Physics): What are the empirical per-model prefix-cache survival curves (time-to-live and eviction cliffs) across model families (Neon, Hydrogen, Helium) and manual effort switches?
- RQ5 (Economic Breakeven): Under standard cache-read discounts, how cheap must an executor model be relative to the planner for Orchestrator mode to achieve net input cost savings rather than a net penalty?
- RQ6 (Multi-Agent & Manual Switching Topologies): How do manual model-selector switches (e.g., Neon High to Helium High), native /swarm worker teams, and direct invoke_subagent spawns compare on context sharing, prefix-cache isolation, cold-start duplication, and board-wait cache expiry?

## 2. Corpus, Telemetry Schema, and Methodology

### 2.1 Local Telemetry Inventory and Deduplication

We scanned all 710 locally stored transcript.jsonl logs under the Antigravity application data directory alongside conversation_summaries.db to classify root conversations versus spawned subagents. Exactly 546 conversations contained token-bearing PLANNER_RESPONSE records (76 root conversations and 470 subagents), spanning October 7, 2026 to December 21, 2026 and totaling 47,447 raw model calls.

To ensure dataset integrity, we excluded the active analysis session and audited cross-conversation call tuples (created_at, model, input_tokens, cache_read_tokens, output_tokens) for forked conversation histories. This check identified one forked conversation pair: conv. a25c11a6 (a user-forked thread) inherited 676 exact pre-fork calls from parent conv. 9ebc264e. All 676 duplicated pre-fork rows were removed prior to analysis, leaving a canonical corpus of 46,771 unique inference calls processing 6.858 billion input tokens (6.387 billion cached reads and 471.27 million uncached input tokens). No user prompt text, source code, internal paths, or secrets were retained in the analytical datasets.

### 2.2 Cohort Taxonomy and Active-Window Filtering

Per-call model identifiers (e.g., gemini-4-neon-high, gemini-4-hydrogen-medium, gemini-helium-medium) began appearing in local transcript telemetry on November 19, 2026. We partition the deduplicated corpus into four mutually exclusive cohorts based on conversation lineage, model-label availability, and runtime switching behavior within each user Model Selection segment:

- Orchestrator (Labeled Contemporary, Nov 19 - Dec 21): 12 root conversations, 5,584 total calls (5,200 active), and 776 model switches (640 active) across planner/executor handoffs.
- Single-Model (Labeled Contemporary, Nov 19 - Dec 21): 31 root conversations, 2,119 total calls (2,021 active). Because 9 active calls represent explicit user-initiated setting switches into a new single model, we report both Single-Model (All Labeled, n=2,021) and Single-Model (Steady-State, n=2,012).
- Historical Single-Model Baseline (Pre-Label Era, Oct 7 - Nov 18): 41 root conversations, 19,677 total calls (19,275 active), providing a high-volume single-model stability benchmark.
- Subagents (All Eras): 470 child conversations, 19,362 total calls (18,469 active).

### 2.3 Isolating Active Execution and Statistical Methodology

Overnight pauses, multi-hour breaks, and manual context compaction checkpoints legitimately expire prefix caches regardless of execution mode. To isolate structural caching efficiency during continuous work, our primary comparisons filter to active calls: calls occurring strictly within 300 seconds (5 minutes) of the immediately preceding call in the same conversation, within the same compaction epoch (after_checkpoint = False), and excluding the cold initial call of a conversation.

A critical methodological finding of this study is that non-parametric median/rank tests alone (such as Mann-Whitney U on per-call hit rate) can severely obscure cache thrashing. Because 72.8% of active Orchestrator calls occur inside normal mid-turn tool loops with 98.3% cache hits, the median Orchestrator call looks nearly identical to a single-model call. Economic cost, however, is governed by the mean and right tail of uncached tokens. We therefore pair non-parametric tests with Welch's unequal-variance t-tests on mean uncached input, 4,000-iteration bootstrap 95% confidence intervals for both token-weighted hit rate and mean uncached tokens, Wilson 95% binomial confidence intervals for survival probabilities, and Fisher's exact tests for categorical failure rates.

## 3. Empirical Comparison: Orchestrator vs. Equivalent Single-Model

### 3.1 Corpus-Wide Active Performance and Right-Tail Explosion

Across all active calls in the contemporary labeled cohort, Orchestrator mode achieved a 90.46% token-weighted cache hit rate (95% CI: [89.72%, 91.20%]), trailing contemporary Single-Model All by 6.14 percentage points (96.60%) and Single-Model Steady-State by 6.61 percentage points (97.07%). Because uncached input equals (1 - hit_rate) times total prompt length, a 6.61 percentage-point drop at ~248k average context triples uncached token exposure.

Specifically, Orchestrator burned 23,706.3 uncached input tokens per active call (95% CI: [21,951, 25,638]), compared with 7,461.1 in Single-Model All (3.18x; Welch t=13.92, p=8.64e-44), 6,414.9 in Single-Model Steady-State (3.70x; Welch t=15.76, p=2.28e-55), and 4,748.6 in the 19,275-call Historical Single-Model baseline (4.99x). As illustrated in Figure 1, the divergence is almost entirely concentrated in the upper tail: median uncached input is 3,158 vs. 3,096 tokens (1.02x), yet P90 jumps 4.5x (31.5k vs. 6.9k), P95 jumps 16.1x (182.9k vs. 11.4k), and P99 reaches 358.8k vs. 58.2k (6.2x). Complete 0%-cache calls occurred 3.13x more often (5.23% vs. 1.73%, Fisher p=1.07e-12), and catastrophic <50%-hit calls occurred 5.03x more often (8.37% vs. 1.78%, Fisher p=9.87e-30).

**Table 1: Corpus-Wide Active Call Cache Efficiency by Execution Mode (<5 min gap, non-checkpoint, deduplicated)**

| Execution Mode | Root/Sub Convs | Active Calls | Switches | Weighted Hit % (95% CI) | Mean Uncached (95% CI) | Median (P50) | P95 Uncached | 0%-Cache % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Orchestrator (Labeled) | 12 | 5,200 | 640 | 90.46% [89.72, 91.20] | 23,706 [21,951, 25,638] | 3,158 | 182,931 | 5.23% |
| Single-Model (All Labeled) | 30 | 2,021 | 9 | 96.60% [95.97, 97.16] | 7,461 [6,205, 8,856] | 3,100 | 12,519 | 1.73% |
| Single-Model (Steady-State) | 30 | 2,012 | 0 | 97.07% [96.53, 97.54] | 6,415 [5,408, 7,537] | 3,096 | 11,392 | 1.29% |
| Historical Single-Model (Pre-Label) | 41 | 19,275 | 0 | 96.76% [96.60, 96.91] | 4,749 [4,528, 4,981] | 2,665 | 5,913 | 0.89% |
| Subagents (All Eras) | 468 | 18,469 | 30 | 94.59% [94.37, 94.80] | 6,117 [5,873, 6,366] | 2,883 | 17,238 | 1.31% |

![Figure 1: Empirical active cache hit rates with 95% bootstrap confidence intervals (Panel A) and heavy-tail uncached token explosion across percentiles (Panel B). Identical medians (3.2k vs. 3.1k) mask a 3.7x mean and 16.1x P95 uncached prefill penalty in Orchestrator mode.](figures/fig1_mode_comparison.png)
*Figure 1: Empirical active cache hit rates with 95% bootstrap confidence intervals (Panel A) and heavy-tail uncached token explosion across percentiles (Panel B). Identical medians (3.2k vs. 3.1k) mask a 3.7x mean and 16.1x P95 uncached prefill penalty in Orchestrator mode.*

### 3.2 Context-Length Stratified Comparison

A natural objection is that Orchestrator mode might simply have been used on longer conversations than single-model mode (mean active total prompt was 248,470 tokens in Orchestrator vs. 219,395 in Single-Model). Table 2 and Figure 2A test this directly by stratifying active calls into five prompt-length bins from <50k to 450k+ tokens.

Orchestrator burns substantially more uncached input in every single context stratum, and the penalty compounds sharply as context grows. At <50k tokens, Orchestrator burns 1.61x more uncached input (7,009 vs. 4,362 tokens/call). At 50k-150k, the ratio widens to 2.55x (14,441 vs. 5,654). At 150k-300k, it widens to 3.10x (22,912 vs. 7,383). In the core long-horizon agentic operating zone of 300k-450k tokens (n=1,551 Orchestrator calls vs. n=558 Steady-State Single-Model calls), Single-Model achieves an exceptional 98.37% cache hit rate (6,021 uncached tokens/call), whereas Orchestrator drops to 91.25% (31,938 uncached tokens/call, 5.30x higher, with P95 = 321,742 tokens). Thus, prompt length does not explain away the Orchestrator penalty; rather, large contexts dramatically amplify the dollar and quota cost of every cache failure.

**Table 2: Context-Length Stratified Active Uncached Input Comparison (Orchestrator vs. Steady-State Single-Model)**

| Context Size Bin | ORCH n | ORCH Hit % | ORCH Mean Uncached | ORCH P95 | Single (Clean) n | Single Hit % | Single Mean Uncached | ORCH / Single Ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| <50k | 82 | 83.24% | 7,009 | 34,716 | 198 | 88.00% | 4,362 | 1.61x |
| 50k-150k | 1,118 | 86.30% | 14,441 | 96,854 | 571 | 94.02% | 5,654 | 2.55x |
| 150k-300k | 2,234 | 89.80% | 22,912 | 199,373 | 607 | 96.74% | 7,383 | 3.10x |
| 300k-450k | 1,551 | 91.25% | 31,938 | 321,742 | 558 | 98.37% | 6,021 | 5.30x |
| 450k+ | 215 | 94.33% | 27,125 | 74,704 | 78 | 97.36% | 12,478 | 2.17x |

### 3.3 Within-Conversation Paired Project Comparisons

To eliminate residual confounding from differences in repository size, tool usage, or task complexity, we isolated all five dual-mode root conversations that executed at least 15 active calls in both Orchestrator mode and Single-Model mode within the same project thread. Table 3 and Figure 2B summarize the paired results.

In 5 out of 5 dual-mode projects, Orchestrator segments burned 2.13x to 8.08x more uncached input tokens per active call than Single-Model segments in the very same conversation. On the two largest dual-mode threads, the differences are overwhelming: Project 490d3361 (2,373 Orchestrator vs. 829 Single-Model clean calls) recorded 23,390 vs. 5,728 uncached tokens/call (4.08x, Welch p=2.37e-33); Project 8561a587 (992 vs. 546 calls) recorded 27,951 vs. 5,845 uncached tokens/call (4.78x, Welch p=1.12e-15). Even Project f734004f showed an 8.08x ratio (35,633 vs. 4,411, p=1.11e-05).

**Table 3: Within-Conversation Paired Comparison Across All 5 Dual-Mode Root Conversations**

| Project ID | ORCH Active n | ORCH Hit % | ORCH Mean Unc. | Single (Clean) n | Single Hit % | Single Mean Unc. | Burn Ratio | Welch p-value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 490d3361 | 2,373 | 91.15% | 23,390 | 829 | 97.78% | 5,728 | 4.08x | 2.37e-33 |
| 8561a587 | 992 | 88.81% | 27,951 | 546 | 97.85% | 5,845 | 4.78x | 1.12e-15 |
| 9ebc264e | 831 | 89.73% | 24,825 | 48 | 96.92% | 9,474 | 2.62x | 1.19e-02 |
| f734004f | 165 | 84.58% | 35,633 | 26 | 92.57% | 4,411 | 8.08x | 1.11e-05 |
| 9cdc693a | 39 | 90.76% | 19,958 | 42 | 91.56% | 9,374 | 2.13x | 1.41e-01 (n=39) |

![Figure 2: Confounder-controlled comparisons. Panel A demonstrates that the Orchestrator uncached token penalty holds across every context window stratum and peaks at 5.30x in the 300k-450k range. Panel B confirms 2.13x to 8.08x higher burn inside all 5 dual-mode projects.](figures/fig2_context_and_paired.png)
*Figure 2: Confounder-controlled comparisons. Panel A demonstrates that the Orchestrator uncached token penalty holds across every context window stratum and peaks at 5.30x in the 300k-450k range. Panel B confirms 2.13x to 8.08x higher burn inside all 5 dual-mode projects.*

### 3.4 Equivalent Single-Model Role Degradation

Comparing the exact same underlying model inside Single-Model mode versus Orchestrator mode isolates the pure orchestration penalty from model-specific characteristics (Table 4). Most strikingly, gemini-4-hydrogen-medium achieved a 96.59% active hit rate, 3,438 uncached tokens/call, and just 0.4% zero-cache calls when used standalone (n=256), but degraded to an 89.48% hit rate, 27,362 uncached tokens/call (7.96x higher), and 5.4% zero-cache calls when serving as the Orchestrator executor (n=3,070). Similarly, gemini-4-neon-medium degraded from 97.69% (5,167 uncached/call) standalone to 91.80% (16,027 uncached/call, 3.10x) inside Orchestrator, while gemini-helium-medium suffered an 84.43% active hit rate, 37,927 uncached tokens/call, and 14.4% complete zero-cache calls inside Orchestrator (n=291). Notably, high-effort single models such as gemini-4-hydrogen-xhigh (97.90% hit rate, 5,804 uncached/call, n=880) and gemini-4-hydrogen-high (97.03% hit rate, 7,122 uncached/call, n=376) maintained rock-solid caching.

**Table 4: Equivalent Single-Model vs. Orchestrator Performance Across All Labeled Model Variants (Active Calls)**

| Model Variant | Single-Model n | Single Hit % | Single Mean Unc. | ORCH n | ORCH Hit % | ORCH Mean Unc. | ORCH 0%-Cache % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gemini-4-hydrogen-medium | 256 | 96.59% | 3,438 | 3,070 | 89.48% | 27,362 | 5.4% |
| gemini-4-hydrogen-high | 376 | 97.03% | 7,122 | - | - | - | - |
| gemini-4-hydrogen-xhigh | 880 | 97.90% | 5,804 | - | - | - | - |
| gemini-4-neon-high | 44 | 86.31% | 12,764 | 1,691 | 93.42% | 15,482 | 3.5% |
| gemini-4-neon-medium | 153 | 97.69% | 5,167 | 94 | 91.80% | 16,027 | 3.2% |
| gemini-helium-medium | 15 | 92.20% | 2,435 | 291 | 84.43% | 37,927 | 14.4% |
| gemini-helium-xhigh | 53 | 90.78% | 16,744 | - | - | - | - |
| gemini-helium-tiered-xhigh | 107 | 92.92% | 7,076 | - | - | - | - |
| gemini-4-argon-medium | 39 | 95.56% | 10,544 | - | - | - | - |
| gemini-4-argon-high | 35 | 94.96% | 14,440 | - | - | - | - |
| gemini-4-carbon-high | 36 | 90.10% | 5,911 | - | - | - | - |

## 4. Failure-Mode Taxonomy and Forensic Root-Cause Audit

### 4.1 Complete Pareto Attribution of 123.27M Uncached Tokens

To pinpoint exactly where Orchestrator mode loses prefix cache, we partitioned all 5,200 active Orchestrator calls (123,272,724 uncached input tokens) into 12 mutually exclusive event categories (Table 5 and Figure 3). The Pareto concentration is extreme:

- Normal mid-turn incremental tool loops account for 72.79% of all calls (3,785 calls, 98.3% cache hit rate, 4,220 uncached/call) yet generate only 12.96% (15.97M) of uncached token burn.
- Conversely, cross-model switches, Wakeup #1 prefix wipes, and same-model cold misses represent just 15.8% of active calls (822 calls) yet generate 83.7% (103.2M tokens) of all uncached input burn.
- Two single failure modes dominate half of the entire budget: Planner-to-Executor Cold 0% Misses (3.13% of calls -> 30.31% of burn, 37.36M tokens) and Wakeup #1 SYS_ONLY Prefix Wipes (1.85% of calls -> 17.26% of burn, 21.27M tokens).

**Table 5: Mutually Exclusive Attribution of Active Uncached Input Tokens in Orchestrator Mode (n=5,200)**

| Attribution Category (Active Orchestrator) | Calls | % Calls | Uncached Tokens | % Uncached | Hit Rate % | Mean Uncached |
| --- | --- | --- | --- | --- | --- | --- |
| Switch: Planner -> Executor (Cold 0% Miss) | 163 | 3.13% | 37,360,344 | 30.31% | 0.0% | 229,205 |
| Wakeup #1 Prefix Wipe (SYS_ONLY) | 96 | 1.85% | 21,271,421 | 17.26% | 11.4% | 221,577 |
| Normal Mid-Turn Incremental Growth (>=50%) | 3,785 | 72.79% | 15,972,193 | 12.96% | 98.3% | 4,220 |
| Same-Model Turn-Wakeup Cold 0% Miss | 45 | 0.87% | 11,090,274 | 9.00% | 0.0% | 246,450 |
| Switch: Planner -> Executor (SYS_ONLY / <50%) | 49 | 0.94% | 10,612,526 | 8.61% | 10.0% | 216,582 |
| Switch: Executor -> Planner (Cold 0% Miss) | 34 | 0.65% | 8,238,212 | 6.68% | 0.0% | 242,300 |
| Same-Model Mid-Turn Cold 0% Miss | 29 | 0.56% | 4,872,878 | 3.95% | 0.0% | 168,030 |
| Switch: Executor -> Planner (Warm Delta) | 220 | 4.23% | 4,642,255 | 3.77% | 92.9% | 21,101 |
| Normal Turn-Wakeup Incremental Growth (>=50%) | 590 | 11.35% | 4,075,637 | 3.31% | 97.5% | 6,908 |
| Same-Model Other Partial Miss (<50%) | 15 | 0.29% | 2,729,150 | 2.21% | 15.3% | 181,943 |
| Switch: Planner -> Executor (Warm Delta) | 171 | 3.29% | 2,061,793 | 1.67% | 95.9% | 12,057 |
| Switch: Other / Manual Boundary | 3 | 0.06% | 346,041 | 0.28% | 62.5% | 115,347 |

![Figure 3: Pareto attribution of 123.27M active uncached input tokens in Orchestrator mode. While normal mid-turn tool execution comprises 72.8% of calls and only 13.0% of burn, switching misses, Wakeup #1 wipes, and cold evictions comprise 15.8% of calls and 83.7% of burn.](figures/fig3_attribution_waterfall.png)
*Figure 3: Pareto attribution of 123.27M active uncached input tokens in Orchestrator mode. While normal mid-turn tool execution comprises 72.8% of calls and only 13.0% of burn, switching misses, Wakeup #1 wipes, and cold evictions comprise 15.8% of calls and 83.7% of burn.*

### 4.2 Failure Mode 1: Isolated Per-Model Caches and Bidirectional Double-Prefill

Direct inspection of token trajectories across all 640 active cross-model switches confirms that planner and executor models maintain strictly isolated KV prefix caches. Across every handoff in the corpus, Model B's cache_read_tokens never exceeds the total token footprint of Model B's own most recent prior call (prev_same_tot). Moreover, planner and executor prompts carry systematically different token counts (typically differing by 15k to 30k tokens due to distinct toolsets, system wrappers, and thought-signature serialization).

This architectural isolation imposes two compounding costs. First, even on a 'warm' switch where both models' caches remain resident, every token generated during planning must be prefilled uncached by the executor (mean 12,057 tokens), and every token generated during execution must be prefilled uncached when control returns to the planner (mean 21,101 tokens). Second, as shown in Table 6 and Figure 6A, handoff outcomes are starkly asymmetric: switches returning into Neon High achieve 66.8% to 84.2% hit rates (13.4% to 24.0% miss rate), whereas switches from Neon into Hydrogen Medium fail 51.7% to 53.6% of the time (42.54M uncached tokens), and switches from Neon High into Helium Medium fail 84.2% of the time (31/38 cold zero-cache misses, 13.8% hit rate, 7.24M uncached tokens across just 38 handoffs).

**Table 6: Active Cross-Model Handoff Outcome Matrix in Orchestrator Mode (<5 min gap, non-checkpoint)**

| Handoff Direction (Active <5m) | n | Warm (>=50%) | SYS_ONLY | Zero (0%) | Miss Rate % | Hit Rate % | Uncached Burn | Median dt_same |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemini-4-neon-high -> gemini-4-hydrogen-medium | 315 | 152 | 42 | 121 | 51.7% | 53.2% | 40.32M | 256s |
| gemini-4-hydrogen-medium -> gemini-4-neon-high | 209 | 181 | 2 | 26 | 13.4% | 84.2% | 10.11M | 266s |
| gemini-4-neon-high -> gemini-helium-medium | 38 | 6 | 1 | 31 | 84.2% | 13.8% | 7.24M | 535s |
| gemini-4-neon-medium -> gemini-4-hydrogen-medium | 28 | 13 | 6 | 9 | 53.6% | 52.0% | 2.22M | 230s |
| gemini-helium-medium -> gemini-4-neon-high | 25 | 19 | 0 | 6 | 24.0% | 66.8% | 1.94M | 216s |
| gemini-4-hydrogen-medium -> gemini-4-neon-medium | 20 | 17 | 1 | 2 | 15.0% | 77.2% | 0.83M | 292s |

### 4.3 Failure Mode 2: Asymmetric Model Cache TTLs and the Helium 120-Second Cliff

Why do switches INTO executors fail 52% to 84% of the time while switches BACK to the Neon planner fail only 13% to 24% of the time? Constructing empirical prefix-cache survival curves P(cache_read > 0 | dt_same) across 7,969 same-epoch root calls (Figure 4) exposes dramatically different cache retention horizons across model families:

- Neon Family (gemini-4-neon-high, n=2,155; gemini-4-neon-medium, n=259): Long-lived retention. Neon High maintains 90.6% to 100.0% survival through 7 minutes, 74.4% to 86.2% from 7 to 30 minutes, and 41.9% even beyond 30 minutes. This explains why Neon survives multi-minute execution runs and hits warm upon return.
- Hydrogen Family (hydrogen-xhigh, n=909; hydrogen-high, n=383; hydrogen-medium, n=3,740): Intermediate 4 to 7 minute horizon. Hydrogen XHigh holds 99% to 100% survival through 5 minutes, drops to 70.0% at 5-7 minutes, and hits 0.0% (0/19) beyond 7 minutes. Hydrogen Medium drops sharply in the 3-7 minute window (81.6% at 3-4m, 50.0% at 4-5m, 37.1% at 5-7m).
- Helium Family (gemini-helium-medium, n=412; gemini-helium-tiered-xhigh, n=111): Severe ~120-second hard eviction cliff. Combining all 411 deduplicated Helium-family survival observations, survival degrades from 98.8% (0-30s) to 87.5% (30-60s) and 75.0% (60-90s), with a maximum observed cache hit at exactly 106 seconds. Past 120 seconds (2 minutes), survival collapses to exactly 0 out of 34 calls (0.0%).

This ~120-second eviction cliff directly collides with Orchestrator's control loop. Because a typical Neon planning turn (including file reads, plan drafting, and user review) keeps the executor dormant for 2 to 5 minutes (median dt_same = 535s on Neon-to-Helium switches, 257s on Neon-to-Hydrogen switches), Helium's KV cache is almost deterministically evicted before control returns to it. Even during active Helium-only turns, 20.5% of turn wakeups (<3 min) missed cold.

![Figure 4: Empirical prefix-cache survival curves by model family (non-zero cache read probability vs. dt_same within the same compaction epoch; 95% Wilson CI shown for Neon High). Helium suffers a vertical eviction cliff at 120 seconds (0/34 hits >= 2 min), directly inside the 2-5 minute planner dormancy window.](figures/fig4_survival_curves.png)
*Figure 4: Empirical prefix-cache survival curves by model family (non-zero cache read probability vs. dt_same within the same compaction epoch; 95% Wilson CI shown for Neon High). Helium suffers a vertical eviction cliff at 120 seconds (0/34 hits >= 2 min), directly inside the 2-5 minute planner dormancy window.*

### 4.4 Failure Mode 3: The Orchestrator 'Wakeup #1' Prefix-Reversion Defect

The most consequential harness-level defect uncovered in this audit is a deterministic cache-reversion anomaly that strikes exclusively on Wakeup #1: the very first turn wakeup (after the executor completes its initial post-exit_plan_mode response with tool_calls = []) when a background command, subagent message, or user input resumes execution on gemini-4-hydrogen-medium.

Across all 190 deduplicated active (<180s, non-checkpoint) Wakeup #1 calls on gemini-4-hydrogen-medium spanning all 9 Hydrogen-using Orchestrator conversations, only 14 calls (7.4%) matched the immediately preceding step's KV cache normally. Exactly 165 calls (86.8%) suffered exact prefix reversion as if every KV block written during the initial post-exit_plan_mode turn had become unreachable: 76 (40.0%) collapsed to the exact static system prompt (~24k-32k tokens, e.g., exactly 31,915 tokens in conv. 490d3361 even across compaction boundaries, 30,310 in conv. 9ebc264e, 24,362 in conv. 8561a587); 58 (30.5%) reverted to the exact pre-switch cache watermark (w1_ca == sw_ca down to the single token); and 31 (16.3%) reverted to an even earlier cached turn watermark, while 11 (5.8%) returned zero cached tokens. Overall, 88/190 (46.3%) fell below 50% hit rate (SYS_ONLY), wasting 23.57M excess uncached tokens.

Epistemic Audit (Observed Facts vs. Ruled-Out Causes vs. Inferred Mechanism): Directly observed statistics rule out three intuitive explanations with extreme statistical certainty. First, background-message wakeups and random replica load balancing are ruled out: on Wakeup #2+ (identical message wakeups after tool_calls = [] on the same model), SYS_ONLY collapse plunges from 46.3% (88/190) to 0.49% (1/204; Fisher p=8.85e-33), and in Single-Model mode on the exact same gemini-4-hydrogen-medium model, SYS_ONLY collapse is 0.0% (0/54; Fisher p=6.37e-13). Second, user PreInvocation hooks are ruled out: Wakeup #1 collapsed to SYS_ONLY in 18/30 (60.0%) of calls where no PreInvocation hook fired at all (including conv. 9ebc264e step 952, which dropped from 345,865 to 30,310 cached tokens 5 seconds after step 950 with only a single background-task completion message). Third, when the initial handoff switch was cold (sw_ca = 0, n=75), 74.7% (56/75) collapsed to SYS_ONLY on Wakeup #1 (creating catastrophic back-to-back ~300k double-prefills, as traced in Figure 5B), whereas when the switch was warm (sw_ca > 0, n=115), Wakeup #1 frequently reverted to sw_ca rather than SYS_ONLY.

Based on these invariants (particularly repeated reversions to identical earlier watermarks such as 319,777 at steps 7898 and 7990 in conv. 490d3361 while intermediate switch step 7976 matched 470,504), we infer as a leading engineering hypothesis that the orchestration layer transitions prompt serialization, cache-breakpoint markers, or sticky cache-routing affinity specifically once between the exit_plan_mode handoff turn and the first resumed execution turn (Wakeup #1). Confirming the exact code path requires server-side or harness source inspection beyond local transcripts, but the behavioral signature is 100% reproducible across all 9 Hydrogen Orchestrator conversations.

![Figure 5: Forensic dissection of the Wakeup #1 defect. Panel A contrasts the 86.8% prefix-reversion / 46.3% SYS_ONLY rate on Orchestrator Wakeup #1 against 0.5% on Wakeup #2+ and 0.0% in Single-Model mode. Panel B traces conv. 9ebc264e steps 913-966, illustrating a back-to-back 307.3k cold switch followed 5 seconds after turn end by a 319.4k SYS_ONLY wipe.](figures/fig5_wakeup1_forensic.png)
*Figure 5: Forensic dissection of the Wakeup #1 defect. Panel A contrasts the 86.8% prefix-reversion / 46.3% SYS_ONLY rate on Orchestrator Wakeup #1 against 0.5% on Wakeup #2+ and 0.0% in Single-Model mode. Panel B traces conv. 9ebc264e steps 913-966, illustrating a back-to-back 307.3k cold switch followed 5 seconds after turn end by a 319.4k SYS_ONLY wipe.*

### 4.5 Failure Mode 4: Manual Effort Switches, Compaction, Subagents, and Longitudinal Persistence

Four additional empirical patterns complete the caching risk profile across the 546-conversation corpus:

- Cache Invalidation on Manual Effort Changes: Across all 16 active manual Model Selection switches inside Single-Model conversations, 16/16 (100.0%) produced exactly 0 cached tokens (mean 238,718 uncached prefill), including same-family reasoning-effort shifts such as gemini-4-hydrogen-medium -> high (363k uncached), high -> xhigh (197k), xhigh -> high (471k), neon-high -> xhigh, and argon-medium -> high (274k). Section 6.1 expands this audit to all 35 mid-thread labeled selector switches across both Single-Model and Orchestrator threads.
- Compaction Checkpoints: Across 46 labeled root compaction events (CHECKPOINT), 40 (87.0%) returned 0 cached tokens (7.5% weighted hit rate), but compaction compressed median context from 428,810 down to 49,299 tokens (an 88.5% reduction), rapidly amortizing its one-time ~49k prefill cost.
- Subagent & Multi-Agent Cache Dynamics: Across all 468 non-root conversations (18,469 active calls), overall active hit rate was healthy at 94.59% (6,117 uncached/call). All 43 internal switches in this cohort occurred inside 3 non-swarm forked threads (4aebec9c, 72cfe20c, c42b2ec8), whereas pure /swarm workers and direct invoke_subagent spawns performed 0 internal switches (analyzed in detail in Sections 6.2 and 6.3).
- Six-Week Longitudinal Persistence (Figure 6B): Across every week from November 16 through December 21, 2026, active Orchestrator uncached burn remained stubbornly flat at 21.3k to 29.5k tokens/call while Single-Model stayed at 4.7k to 11.1k tokens/call (a persistent 2.3x to 4.7x gap across client updates).

![Figure 6: Panel A quantifies the severe planner-to-executor switch asymmetry (52%-84% miss rates entering executors vs. 13%-24% returning to Neon). Panel B confirms that the 2.3x-4.7x Orchestrator uncached penalty persisted unresolved across all 6 observed weeks.](figures/fig6_switch_matrix_and_weekly.png)
*Figure 6: Panel A quantifies the severe planner-to-executor switch asymmetry (52%-84% miss rates entering executors vs. 13%-24% returning to Neon). Panel B confirms that the 2.3x-4.7x Orchestrator uncached penalty persisted unresolved across all 6 observed weeks.*

## 5. Parametric Economic and Quota Breakeven Analysis

### 5.1 Cost Formulation

Because Antigravity's internal quota weights are not publicly disclosed, we evaluate economic efficiency parametrically in planner-equivalent uncached input token units. Let alpha denote the cached-read price multiplier relative to uncached input (standard frontier API cache pricing uses alpha = 0.10, representing a 90% discount; we also test alpha in {0.05, 0.20, 0.25}), and let r denote the executor's base uncached input price divided by the planner's base input price (r in [0.10, 1.00]).

For any given prompt context size C, a Steady-State Single-Model session with empirical cache hit rate h_sm = 97.07% incurs effective input cost Cost_SM = C * [(1 - h_sm) + alpha * h_sm]. In our deduplicated active Orchestrator corpus, planner calls comprise w_p = 34.7% of calls (hit rate h_p = 93.32%) and executor calls comprise w_e = 65.3% of calls (hit rate h_e = 89.09% overall; 84.43% in the Helium era). Effective Orchestrator input cost is Cost_ORCH = C * [w_p * ((1 - h_p) + alpha * h_p) + w_e * r * ((1 - h_e) + alpha * h_e)]. Setting Cost_ORCH = Cost_SM yields the exact breakeven executor price ratio r*.

### 5.2 Breakeven Thresholds and Sensitivity Heatmap

Table 7 and Figure 7 reveal a striking economic inversion. Under naive zero-cache-penalty assumptions, delegating 65.3% of calls to an executor priced at r = 0.50x of the planner would save 32.6% of input cost (0.673x). Under empirically observed Orchestrator caching at alpha = 0.10, however, effective input cost per planner call jumps from 0.1263 to 0.1601 and per executor call jumps to 0.1982 (0.2402 for Helium). As a result:

- Observed Overall Orchestrator requires r < 0.547x merely to break even. At r = 0.50x, net savings collapse from a theoretical 32.6% down to just 4.8% (0.952x). At r = 0.75x, Orchestrator costs 20.8% MORE than staying on the frontier model.
- Observed Helium-Era Orchestrator requires r < 0.451x to break even. At r = 0.50x, Helium-era Orchestrator incurs a 6.1% net input cost PENALTY (1.061x) over running the single frontier model 100% of the time, and a 37.1% penalty at r = 0.75x.
- Counterfactual Fixed Orchestrator: Eliminating the Wakeup #1 defect and harmonizing executor TTLs (raising h_p -> 95.5%, h_e -> 95.0%, leaving only unavoidable warm switch deltas) lifts the breakeven threshold from 0.547x to 0.819x, slashing Orchestrator input cost by 20% to 28% across realistic executor pricing (0.761x vs. 0.952x-1.061x at r = 0.50x).
- Context-Size Heatmap (Figure 7B): Across every context bin from <50k to 450k+, executor ratios of r >= 0.75x universally lose money (1.08x to 1.56x), while r = 0.50x hovers right at break-even (0.94x to 1.02x). Genuine savings of 35% to 55% materialize only when r <= 0.25x and context sits in the 150k-450k band.

**Table 7: Parametric Input Cost Multipliers (Cost_ORCH / Cost_SM) and Breakeven Ratios at alpha = 0.10**

| Scenario (alpha = 0.10, 90% Cache Discount) | Planner Hit | Executor Hit | Breakeven r* | Cost @ r=0.20 | Cost @ r=0.33 | Cost @ r=0.50 | Cost @ r=0.75 | Cost @ r=1.00 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Observed Overall Orchestrator | 93.32% | 89.09% | 0.547x | 0.645x | 0.778x | 0.952x | 1.208x | 1.464x |
| Observed Helium-Era Orchestrator | 93.32% | 84.43% | 0.451x | 0.688x | 0.850x | 1.061x | 1.371x | 1.681x |
| Counterfactual Fixed Orchestrator | 95.50% | 95.00% | 0.819x | 0.536x | 0.633x | 0.761x | 0.948x | 1.135x |
| Naive Theoretical (No Cache Penalty) | 97.07% | 97.07% | 1.000x | 0.478x | 0.562x | 0.673x | 0.837x | 1.000x |

![Figure 7: Parametric economic breakeven analysis at 90% cache-read discount (alpha = 0.10). Panel A contrasts observed overall and Helium-era Orchestrator curves against a counterfactual fixed harness. Panel B maps the exact cost multiplier across prompt context bins and executor price ratios.](figures/fig7_cost_breakeven.png)
*Figure 7: Parametric economic breakeven analysis at 90% cache-read discount (alpha = 0.10). Panel A contrasts observed overall and Helium-era Orchestrator curves against a counterfactual fixed harness. Panel B maps the exact cost multiplier across prompt context bins and executor price ratios.*

## 6. Multi-Agent Topologies and Manual Model-Selector Switching

### 6.1 Manual Model-Selector Switching: Shared Context, Strictly Isolated Cache

A central operational question for practitioners is whether manually changing the active model mid-conversation via the Model Selector (for example, switching from Neon High to Helium High) shares the accumulated context and prefix cache, or duplicates all prompt tokens as uncached prefill. Auditing all 35 deduplicated mid-conversation model-labeled selector switches with prior context >40k tokens (extracted via USER_SETTINGS_CHANGE Model Selection events across the full corpus) yields an unambiguous answer: conversation context IS shared, while KV prefix caches are strictly NOT shared (Table 8 and Figure 8).

Specifically, across all 35 mid-thread switches, 31 (88.6%) suffered complete 0%-cache cold re-prefills (mean 199,569 uncached tokens). Breaking down by switch history reveals three crisp invariants:

- First Visit to a New Model (18/18 = 100.0% cold re-prefill): Every single time a user switched to a model not previously executed in that thread, cache_read_tokens was exactly 0, duplicating the entire conversation history as uncached input (mean 224,142, median 197,890 tokens).
- Same-Family Reasoning-Effort Shifts (11/12 = 91.7% cold re-prefill): Changing reasoning effort within the exact same model family (such as hydrogen-medium -> hydrogen-high at 459,095 uncached, hydrogen-high -> xhigh at 197,078, hydrogen-xhigh -> high at 471,266, or argon-medium -> high at 273,837) invalidated the prefix cache in 11 of 12 cases (mean 240,417 uncached). The single warm hit occurred when returning to a previously warm neon-medium tier.
- Returning to a Previously Run Model (4/17 = 23.5% warm hits): If the user switches back to an earlier model whose own server-side cache has not yet expired, that model matches its own old prefix watermark and prefills only the incremental delta (mean 71,066 uncached on warm returns vs. 205,084 on expired returns). Notably, 4 out of 4 warm return hits in the corpus occurred when returning to Neon High (3) or Neon Medium (1), reflecting Neon's 15 to 60+ minute cache survival horizon.

Figure 8B traces a canonical end-to-end proof from conv. 9ebc264e (steps 1925 to 1943). At step 1927, gemini-4-neon-high was caching cleanly at 99.41% (370,344 cached / 372,555 total). Following a manual selector switch to gemini-helium-high at step 1930, Helium received the full shared conversation (336,939 tokens, slightly shorter due to wrapper/tokenizer differences) with exactly 0 cached tokens (0.0% hit). Once prefilled, Helium High cached smoothly at 98.85% to 99.39% across steps 1932 to 1936. When the user manually switched back to gemini-4-neon-high 59 minutes later at step 1939, Neon High hit its own exact pre-switch watermark (372,553 cached vs. 372,555 prior total, 97.37% hit), paying only 10,067 uncached tokens for the Helium detour. Thus, a single deliberate manual migration on a 340k thread incurs one upfront cold prefill followed by 97%-99% steady-state caching, outperforming Orchestrator mode's repeated handoff thrashing.

**Table 8: Mid-Thread Manual Model-Selector Switch Outcomes (Context > 40k Tokens, Deduplicated Labeled Corpus)**

| Manual Switch Category (Context > 40k) | Switches (n) | 0%-Cache Cold Misses | Cold Miss % | Warm Hits (>0%) | Mean Uncached Prefill | Observed Behavior |
| --- | --- | --- | --- | --- | --- | --- |
| All Mid-Thread Labeled Switches | 35 | 31 | 88.6% | 4 | 199,569 | Context shared; prefix cache strictly isolated |
| First Visit to New Model in Thread | 18 | 18 | 100.0% | 0 | 224,142 | 100% full-history uncached duplication |
| Same-Family Effort-Tier Shift | 12 | 11 | 91.7% | 1 | 240,417 | Effort tiers do not share KV prefixes (1 warm Neon return) |
| Cross-Family Model Switch | 23 | 20 | 87.0% | 3 | 178,257 | 3 warm returns (all Neon High) |
| Return to Previously Warm Model | 17 | 13 | 76.5% | 4 | 71,066 (hit) / 205,084 (miss) | 4/4 warm hits were Neon High (3) or Neon Med (1) |

![Figure 8: Manual model-selector switching. Panel A quantifies zero-cache re-prefill rates across all 35 labeled mid-thread switches (>40k context), confirming 100% cold duplication on first-visit switches and 91.7% on same-family effort changes. Panel B traces conv. 9ebc264e steps 1925-1943: Neon High -> Helium High duplicates 336.9k tokens uncached, while returning to Neon High 59 minutes later hits its own 372.6k watermark (97.4% hit).](figures/fig8_manual_selector_switches.png)
*Figure 8: Manual model-selector switching. Panel A quantifies zero-cache re-prefill rates across all 35 labeled mid-thread switches (>40k context), confirming 100% cold duplication on first-visit switches and 91.7% on same-family effort changes. Panel B traces conv. 9ebc264e steps 1925-1943: Neon High -> Helium High duplicates 336.9k tokens uncached, while returning to Neon High 59 minutes later hits its own 372.6k watermark (97.4% hit).*

### 6.2 Native /swarm vs. Direct invoke_subagent vs. Orchestrator and Single-Model

Beyond single-thread switching, Antigravity offers two explicit multi-agent delegation primitives: direct subagents launched via invoke_subagent, and coordinated peer teams launched via /swarm (which communicate over a shared message board using post_message, read_board, and swarm_wait). Strictly classifying child transcripts by native <swarm_worker> markers and board tools (while excluding non-swarm user-forked threads that happen to share a parent_id) isolates 111 pure /swarm workers across all eras (85 in the model-labeled era, 2,473 calls) and 321 direct invoke_subagent spawns across all eras (117 labeled, 1,675 calls). Table 9 and Figure 9A compare all four architectures side by side.

Three structural findings differentiate multi-agent delegation from both Orchestrator mode and manual selector switching:

- Zero Internal Switching Eliminates Orchestrator Thrashing: Neither pure /swarm workers (0 switches across 2,473 labeled calls) nor direct invoke_subagent spawns (0 switches across 1,675 labeled calls) switch models mid-worker. Consequently, per-call active cache efficiency matches steady-state single-model execution: labeled /swarm workers hold a 94.31% active hit rate (6,163 uncached/call, 1.32% zero-cache), and across all eras /swarm workers (94.69%, 5,416 uncached/call) and direct invoke_subagent workers (94.44%, 5,814 uncached/call; self subagents n=120 at 94.48%; DeepCoderWorkerL0 at 96.97%) are statistically indistinguishable. The lower 90.93% active hit rate on labeled direct subagents is a pure length-mix artifact: 68 of the 117 labeled spawns were brief 4-call gemini-4-hydrogen-tiered-high tasks (median max context 8.6k) where initial warmup dilutes the ratio.
- 16x Smaller Cold-Start Footprint Than Mid-Thread Model Switching: Every logged /swarm worker (0 of 111 used fork:'coordinator') and direct subagent began with a lean fresh prompt (median call-0 cold start: 20,900 tokens for /swarm workers; 11,059 tokens for labeled direct subagents; 20,321 tokens all-eras). Spawning one focused subagent or worker burns ~176k to 238k uncached tokens across its ENTIRE multi-step lifetime, which is LESS than a single mid-thread manual selector switch on a 340k conversation (337k-471k in one call), while leaving the parent conversation's 300k prefix cache completely intact.
- Aggregate K-Way Fan-Out & Coordinator Mode Coupling in /swarm: While individual /swarm workers cache cleanly, total session uncached burn scales with worker count K plus shared board chatter ingested by every awake worker. For instance, in single-model swarm 6ec7352c (8 Helium XHigh workers), the coordinator (1.42M uncached) plus 8 workers (2.61M across 242 calls) burned 4.03M uncached tokens total; in 48000c92 (7 flash workers), coordinator + workers burned 4.58M uncached. Furthermore, when the swarm coordinator itself ran in Orchestrator mode (490d3361: 92.18M coordinator vs. 3.33M across 16 workers; 8561a587: 40.87M coordinator vs. 6.55M across 28 workers; 9ebc264e: 25.95M coordinator vs. 2.24M across 20 workers), the coordinator's Orchestrator cache thrashing dwarfed total worker burn by 6x to 28x. Finally, although fork:'coordinator' was unused in this corpus (0 calls), passing fork:'coordinator' on a 300k thread with a different worker model would immediately trigger a full 300k cold re-prefill per forked worker.

**Table 9: Cache Efficiency Across Multi-Agent Delegation (/swarm, Direct invoke_subagent) vs. Root Single-Model and Orchestrator**

| Architecture / Worker Class | Convs | All Calls | Switches | All-Calls Hit % | Active Hit % (95% CI) | Active Uncached / Call | Active 0%-Cache % | Median Call-0 Cold | Mean Total Unc. / Worker |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Root Single-Model (Steady-State, Labeled) | 31 | 2,103 | 0 | 94.52% | 97.07% [96.55, 97.53] | 6,415 | 1.29% | 26,747 | 806k |
| Swarm Workers (/swarm, Labeled) | 85 | 2,473 | 0 | 92.24% | 94.31% [93.72, 94.83] | 6,163 | 1.32% | 20,900 | 238k |
| Direct invoke_subagent (Labeled*) | 117 | 1,675 | 0 | 85.81% | 90.93% [90.05, 91.73] | 8,544 | 1.53% | 11,059 | 176k |
| Root Orchestrator (Labeled) | 12 | 5,584 | 776 | 87.85% | 90.46% [89.70, 91.18] | 23,706 | 5.23% | 30,196 | 14.01M |
| Swarm Workers (/swarm, All Eras) | 111 | 3,870 | 0 | 92.76% | 94.69% [94.27, 95.06] | 5,416 | 1.57% | 20,900 | 252k |
| Direct invoke_subagent (All Eras) | 321 | 11,223 | 0 | 93.16% | 94.44% [94.23, 94.65] | 5,814 | 1.06% | 20,321 | 243k |

### 6.3 Board-Polling (swarm_wait) Cache Expiry by Model Family

A subtle interaction emerges between /swarm's asynchronous coordination loop and model-specific cache TTLs (Section 4.3). Because swarm workers periodically pause in swarm_wait waiting for peer or coordinator posts on the message board, 8.1% (193/2,388) of post-startup labeled swarm worker calls incur an inter-call gap >= 2 minutes (Table 10 and Figure 9B).

Stratifying these >=2 minute board waits by worker model reproduces the Helium 120-second eviction cliff inside multi-agent swarms with decisive statistical separation: on gemini-4-hydrogen-medium swarm workers (n=54 workers, 1,451 post-startup calls), 21.3% (26/122) of >=2 minute waits expired to 0% cache (holding overall active hit rate at 94.22% and active zero-cache at 0.84%). On gemini-helium-xhigh swarm workers (n=8 workers, 234 post-startup calls), exactly 16 out of 16 (100.0%) board waits >=2 minutes suffered complete zero-cache eviction (Fisher exact p = 4.97e-10 vs. Hydrogen Medium), driving active zero-cache up 7.8x to 6.52% and depressing active hit rate to 89.41% (9,216 uncached/call vs. 4,826 on Hydrogen Medium workers). By contrast, gemini-4-hydrogen-xhigh swarm workers (n=6, 267 calls) maintained a 95.89% active hit rate with only 0.39% active zero-cache. Pinning /swarm workers to models with >2-minute cache lifetimes (Hydrogen or Neon rather than Helium) is therefore essential whenever workers synchronize over the board.

**Table 10: Post-Startup Idle / Board-Wait Cache Expiry Comparison (Short Gap <2 min vs. Board Wait >=2 min)**

| Worker Cohort (Labeled, Post-Startup call_seq > 0) | Post-Start Calls | Waits >=2m (n) | % >=2m | 0%-Cache (<2m) | 0%-Cache (>=2m) | All Post-Start 0%-Cache % |
| --- | --- | --- | --- | --- | --- | --- |
| Swarm Workers (All Labeled) | 2,388 | 193 | 8.1% | 0.64% (14) | 26.4% (51/193) | 2.72% |
| Swarm: gemini-4-hydrogen-medium | 1,451 | 122 | 8.4% | 0.68% (9) | 21.3% (26/122) | 2.41% |
| Swarm: gemini-helium-xhigh | 234 | 16 | 6.8% | 1.38% (3) | 100.0% (16/16) | 8.12% |
| Direct Subagents (All Labeled) | 1,558 | 146 | 9.4% | 3.97% (56) | 45.9% (67/146) | 7.89% |

![Figure 9: Multi-agent delegation topology comparison. Panel A shows that both /swarm workers and direct invoke_subagent spawns maintain 94.3%-94.7% active hit rates with zero internal model switches and a 16x smaller cold-start footprint than mid-thread manual selector switches. Panel B demonstrates the 100.0% (16/16) >=2 min board-wait cache eviction cliff on Helium XHigh swarm workers vs. 21.3% on Hydrogen Medium (Fisher p=4.97e-10).](figures/fig9_swarm_vs_subagent.png)
*Figure 9: Multi-agent delegation topology comparison. Panel A shows that both /swarm workers and direct invoke_subagent spawns maintain 94.3%-94.7% active hit rates with zero internal model switches and a 16x smaller cold-start footprint than mid-thread manual selector switches. Panel B demonstrates the 100.0% (16/16) >=2 min board-wait cache eviction cliff on Helium XHigh swarm workers vs. 21.3% on Hydrogen Medium (Fisher p=4.97e-10).*

## 7. Architectural Recommendations and Operational Mitigations

### 7.1 Platform and Harness Engineering Fixes (High Priority)

The empirical evidence shows that the majority of Orchestrator's cache penalty is engineering-remediable rather than an inherent law of multi-model systems. Five targeted fixes would recover most of the lost efficiency:

- Fix 1 (Immediate, Highest ROI): Eliminate the Wakeup #1 Prefix-Reversion Defect on exit_plan_mode handoffs. Audit the exact prompt serialization, cache-breakpoint markers, and sticky backend routing keys sent during the first post-switch execution turn versus Wakeup #1. Ensuring deterministic prefix continuity across that single boundary directly eliminates 21.3M to 23.6M wasted uncached tokens (17.3% of all Orchestrator active burn) and prevents back-to-back double prefills.
- Fix 2 (Critical for Helium in Orchestrator and /swarm): Align Executor and Swarm Worker KV-Cache TTLs with Multi-Minute Coordination Windows. A ~120-second cache eviction cliff is structurally incompatible with both Orchestrator planner turns (2 to 5 minutes) and /swarm board-wait cycles (>=2 minutes). Extending minimum prefix retention for Helium pools to >= 5-10 minutes (or issuing lightweight cache-refresh pings when context > 150k) would collapse Neon-to-Helium cold misses from 84.2% and eliminate Helium's 100.0% swarm_wait eviction cliff.
- Fix 3: Context-Aware Dynamic Switching Hysteresis. When active context exceeds 150k tokens and the executor's cache is warm, avoid switching back to the planner for minor follow-ups, clarifications, or one-step verification edits. Route back to the planner only when genuine architectural re-planning justifies a 250k+ cross-model prefill.
- Fix 4: Decouple Reasoning-Effort Metadata from Base Prefix Cache Keys. Because reasoning effort (Medium / High / XHigh) operates over identical base model weights and conversation prefixes, sharing base KV prefixes across effort levels would eliminate the 91.7% zero-cache penalty observed on manual effort adjustments.
- Fix 5: Surface Live Cache Telemetry and Fork Cost Warnings in the IDE UI. Exposing per-turn cache hit rate, cumulative uncached burn, and upfront warnings before high-context manual selector switches or cross-model fork:'coordinator' swarm spawns enables practitioners and automated routing policies to prevent accidental 300k+ prefill spikes.

### 7.2 Immediate Operational Guidelines for Practitioners

Until platform-level fixes land, users working on large codebases can immediately cut uncached quota burn by matching execution topology (Single-Model, Orchestrator, Direct Subagent, /swarm, or Manual Selector Switch) to context length and interaction cadence (Table 11). In particular, staying on a single high-capability model during interactive 150k-450k sessions sustains 97% to 98.4% cache hit rates, while delegating bounded cross-model subtasks to a fresh invoke_subagent preserves the main thread's prefix cache at 1/16th the cold-start cost of toggling the Model Selector.

**Table 11: Practitioner Decision Matrix Across Single-Model, Orchestrator, Direct Subagents, /swarm, and Manual Switching**

| Workload Profile | Context Window | Turn / Delegation Cadence | Recommended Mode | Expected Cache & Token Impact |
| --- | --- | --- | --- | --- |
| Short exploratory or greenfield coding | < 100k tokens | Infrequent switches | Orchestrator or Single | Cache penalties small (<15k/miss); cheap executor can save 15%-30% |
| Deep multi-file engineering & debugging | 150k - 450k tokens | Frequent user feedback / rapid turns | Single Model (Steady-State) | Eliminates 3.1x-5.3x uncached burn and avoids double-prefill stalls |
| Bounded subtask needing a different model | > 150k tokens | Self-contained side task | Direct invoke_subagent (or lean /swarm worker) | Pays ~11k-21k fresh start (16x smaller than a 340k selector switch) and keeps main thread cache intact |
| Permanent model migration mid-thread | > 150k tokens | 20+ continuous turns on new model | Single Manual Selector Switch | Pays one ~224k-340k cold prefill, then sustains 97%-99% caching (beats Orchestrator ping-pong) |
| Parallel multi-stream execution | Any (lean K workers) | Shared board coordination | /swarm pinned to Hydrogen or Neon (avoid Helium) | Avoids Helium's 100% >=2m swarm_wait expiry cliff; keep K small and avoid cross-model fork:'coordinator' |
| Long unattended execution batch | 150k - 450k tokens | One plan -> 30+ continuous tool calls | Orchestrator (with caution) | Initial switch + Wakeup #1 cost amortized across long tool loop |
| Mid-thread effort adjustment | > 150k tokens | Ad-hoc reasoning boost | Keep current effort or /compact first | Avoids near-certain 0%-cache full re-prefill (91.7% cold miss rate, avg 240k tokens) |

## 8. Threats to Validity and Methodological Limitations

### 8.1 Scope, Pricing Abstraction, and Latency Considerations

Several boundaries govern the interpretation of these results:

- Single-Operator Corpus: Although the dataset is large (46,771 unique calls across 546 conversations and diverse repositories), all sessions originated from a single developer workstation. Different usage cadences (for instance, 100% autonomous overnight runs with a single initial plan and zero user interruptions) will incur fewer planner/executor switches and higher amortization than interactive development.
- Input-Only Cost Modeling: Section 5 models input-token economics exclusively. Output tokens are priced higher per token than input tokens, and executors often decode faster than frontier planners. However, at 250k-400k prompt sizes, uncached input tokens outnumber output tokens by roughly 10:1 to 50:1 on cold misses, and full 300k uncached prefills also introduce substantial time-to-first-token (TTFT) latency penalties that erode executor speed advantages.
- No Observed fork:'coordinator' Swarm Spawns: Because 0 of the 111 logged /swarm workers used fork:'coordinator', our warning regarding cross-model forked swarm prefills is an inference from the directly observed 18/18 (100%) zero-cache isolation on first-visit manual switches rather than a direct measurement of forked workers.
- Black-Box Inference of Backend Mechanics: Local transcripts record exact token counts, timestamps, model labels, and step metadata, but do not expose server-side KV-cache cluster topology, routing keys, or raw wire-level prompt bytes. Accordingly, all token ratios, survival curves, switch outcomes, and Wakeup #1 reversion frequencies are directly observed facts, whereas our explanation of Wakeup #1's internal routing/serialization transition is explicitly presented as an empirically constrained hypothesis.

## 9. Conclusion

### 9.1 Summary of Empirical Findings

Multi-model orchestration is only as economical as its prefix-cache continuity. Across 46,771 deduplicated inference calls spanning 6.86 billion input tokens, Orchestrator mode consistently maintained high mid-turn caching (98.3%) yet burned 3.18x to 3.70x more uncached input tokens per active call than equivalent single-model execution (widening to 5.30x in the 300k-450k context zone and holding across 5 of 5 dual-mode projects). Three concrete mechanisms explain this gap: non-shared per-model caches with bidirectional prefill, a ~120-second hard eviction cliff on the Helium family that causes 84.2% cold misses on planner-to-Helium switches, and a reproducible Orchestrator-only Wakeup #1 prefix-reversion bug that wipes history on 46.3% of first post-switch turn wakeups on Hydrogen Medium.

Extending the audit to alternative workflows establishes a clear operational hierarchy: manual model-selector switching shares conversation context but strictly isolates prefix caches (18/18 cold re-prefills on first-visit models; 11/12 on same-family effort shifts), making a one-time manual migration cheaper than repeated Orchestrator ping-ponging but expensive for brief side tasks. Conversely, direct invoke_subagent spawns and pure /swarm workers perform zero internal model switches, hold 94.3% to 94.7% active cache hit rates, and start fresh at ~11k to 21k tokens (16x smaller than a 340k selector switch), provided swarm teams keep worker count K disciplined and avoid Helium workers whose cache evicts 100.0% of the time on >=2-minute board waits. Until the Wakeup #1 defect is patched and executor TTLs are aligned with multi-minute coordination windows, steady-state single-model execution paired with targeted subagent delegation remains the most cache-efficient architecture for long-context engineering.
