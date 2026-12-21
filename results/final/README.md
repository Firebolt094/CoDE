# CoDE — Final Paper Results (`results/final/`)

This directory contains all final experimental results, LaTeX tables, publication figures (PDF + 300-DPI PNG with bottom legends), copy-pasteable captions (`*_caption.txt`), and raw JSON artifacts for the paper.

Every CoDE makespan policy in this directory was synthesized **strictly zero-shot** on 48 small mixed synthetic instances (`data/mixed_train_0`: $6\times 6$–$15\times 10$) and selected on 60 mixed validation instances (`data/mixed_val_0`), using `deepseek/deepseek-v4.1-flash` (`reasoning_effort=medium`), stall-gated counterexample summaries (`hint_stall=3`, `hint_refresh_every=2`, `max_stall=15`, `summary_max_words=400`), `max_ce_itr=60`, `max_ver_itr=10`, and formal Z3 verification unless explicitly ablated.

---

## Directory Structure

```text
results/final/
├── README.md                              # This guide
├── multiseed_makespan/                    # Primary 5-seed makespan suite (max_experts <= 4, seed_0..4)
│   ├── multiseed_summary.json             # Mean ± Std and best seed (seed_2)
│   └── seed_{0..4}/                       # Checkpoints, best_moe_spec.json, logs, plots/*_caption.txt
├── exp1_makespan/                         # Main Benchmark Comparison: Taillard (80) & DMU (80)
│   ├── tab_taillard.tex                   # Paper table: Taillard (PDRs + INSA + GPHH/EoH/L2D/SeEvo/Self-Labeling + CoDE + CP-SAT)
│   ├── tab_dmu.tex                        # Paper table: DMU (same columns)
│   ├── perf_profile_{ta,dmu}.{pdf,png}    # Individual Dolan–Moré profiles (per-instance methods)
│   ├── perf_profile_combined_{vertical,horizontal}.{pdf,png}  # Combined 2-panel profiles (1 shared legend)
│   ├── perf_profile_*_caption.txt         # Copy-paste captions + protocols
│   ├── exp1_results.json                  # Full grouped + per-seed metrics
│   └── insa_cache.json                    # Cached exact disjunctive-graph INSA makespans
├── exp3_scalability/                      # Scalability Study (225 ops → 1,000,000 ops)
│   ├── tab_scalability.tex                # Paper table across 10 ta + tai scales (up to 1000×1000)
│   ├── scalability_curves.{pdf,png}       # Horizontal 1×2 two-column scalability plot (1-row legend)
│   ├── scalability_curves_vertical.{pdf,png}  # Vertical 2×1 single-column scalability plot
│   ├── scalability_curves_caption.txt     # Copy-paste caption + exact CP-SAT feasibility audit
│   ├── exp3_results.json                  # Per-scale metrics & runtimes (incl. GPHH & EoH)
│   ├── cpsat_scalability_cache.json       # Cached 60s CP-SAT results (with n_solved counts)
│   └── insa_scalability_cache.json        # Cached INSA results (<= 2,000 ops)
├── ablations/
│   ├── ablations_summary.json             # Master ablation summary
│   ├── experts/                           # Soft (<= K) & Hard Exact (= K) capacity for K ∈ {1..8} (seed 0)
│   │   ├── k_{1..8}/ & k_{2..8}_exact/    # All 16 runs (K=4 soft reuses seed_0; K=1 exact == K=1 soft)
│   │   ├── ablation_experts.{pdf,png} & _caption.txt           # 2-panel (Quality + Self-Pruning/Active)
│   │   ├── ablation_experts_combined.{pdf,png} & _caption.txt  # Single combined plot (Soft vs. Exact + soft used)
│   │   ├── tab_ablation_experts.tex & ablation_experts.json
│   ├── feedback/                          # Full 2×2 CEX Feedback × Z3 Verifier ablation (seed 0)
│   │   ├── raw_gap_only/                  # No CEX + Z3
│   │   ├── raw_gap_only_no_z3/            # No CEX + No Z3 (stub verifier)
│   │   ├── ablation_feedback.{pdf,png} & _caption.txt
│   │   ├── tab_ablation_feedback.tex & ablation_feedback.json
│   ├── llms/                              # 11 OpenRouter LLM writer configurations (seed 0)
│   │   ├── {gpt62_astra,gpt5_mini,gemini25_flash_lite,inkling2_mini,qwen38_27b,
│   │   │    deepseek_v41_flash_low,deepseek_v41_flash_noreason,
│   │   │    llama33_70b,llama31_8b,qwen35_9b}/  # (DeepSeek v4.1 Flash medium reuses seed_0)
│   │   ├── ablation_llms.{pdf,png} & _caption.txt
│   │   ├── tab_ablation_llms.tex & ablation_llms.json
│   ├── interpretability/                  # Z3 vs. Stub + full seed_2 interpretability package
│   │   ├── verifier_stub/                 # CEX + No Z3 (seed 0)
│   │   ├── tab_ablation_verifier.tex & ablation_verifier.json
│   │   ├── final_policy_spec.tex          # Full LaTeX specification of best policy (seed_2)
│   │   ├── tab_z3_claims.tex & z3_claims_report.json  # 8/8 formal claims & proof tiers (seed_2)
│   │   └── moe_routing_map.{pdf,png} & moe_routing_map_vertical.{pdf,png} & _caption.txt
│   ├── es/                                # 5,000-step ES baseline (hard routing, seed_0 topology)
│   │   ├── best_es_moe_spec.json, es_summary.json, es_convergence.{pdf,png} & _caption.txt
│   └── es_soft/                           # 5,000-step ES baseline (soft routing, seed_2 topology)
│       ├── best_es_moe_spec.json, es_summary.json, es_convergence.{pdf,png} & _caption.txt
└── appendix/
    ├── tab_all_classical.tex              # Best policy (seed_2) across all 8 classical families (242 inst)
    ├── classical_results.json
    └── evolution_curves/                  # All collected synthesis convergence plots
```

---

## Policy Selection Protocol (`seed_2` vs. `seed_0`)

- **Best Policy (`seed_2`)** — `8.44%` val, **`14.31%` Taillard**, **`21.98%` DMU**, `40` non-zero params, `4` experts (`MWKR`, `bottleneck`, `SPT_bottleneck`, `early`; 3 active), `soft` routing, **8/8 Z3 claims proved**:
  - Used for **Main Makespan Comparison (`CoDE Best`)**, **Scalability Study**, **Interpretability Package** (`final_policy_spec.tex`, `tab_z3_claims.tex`, `moe_routing_map`), **Supplementary 8-Dataset Table** (`tab_all_classical.tex`), and **`es_soft`**.
- **Controlled Single-Seed Anchor (`seed_0`)** — `8.66%` val, **`14.80%` Taillard**, **`23.62%` DMU**, `26` params, `3/4` experts:
  - Used as the shared `--seed 0` baseline for all four controlled single-seed ablations (`experts`, `feedback`, `llms`, `verifier`) so every comparison matches the exact same seed without best-of-5 cherry-picking.

---

## Summary of Key Results

### 1. Multi-Seed Synthesis (`multiseed_makespan/`) & Main Benchmarks (`exp1_makespan/`)
- **5-Seed Summary (Soft Cap $\le 4$):** Mean **`9.30 ± 0.79%`** Val | **`17.06 ± 2.31%`** TA (`2725.1`) | **`26.15 ± 2.88%`** DMU (`5863.2`); Best (`seed_2`): **`8.44%` Val / `14.31%` TA (`2657.6`) / `21.98%` DMU (`5654.9`)**.
- **Taillard (80) Mean Gap to BKS:** Self-Labeling `13.44%` | **CoDE Best `14.31%`** | GPHH `15.96%` | **CoDE 5-Seed Mean `17.06%`** | SeEvo (lit) `19.0%` | EoH `21.68%` | L2D `25.43%` | MOPNR `25.88%` | MWKR `26.07%` | FIFO `32.17%` | INSA `34.91%` | SPT `67.30%` | CP-SAT (10 s) `1.54%`.
- **DMU (80) Mean Gap to BKS:** Self-Labeling `20.40%` | GPHH `21.37%` | **CoDE Best `21.98%`** | **CoDE 5-Seed Mean `26.15%`** | EoH `31.38%` | SeEvo (lit) `31.5%` | MWKR `37.26%` | L2D `37.60%` | MOPNR `41.73%` | FIFO `42.83%` | INSA `42.90%` | SPT `71.62%` | CP-SAT (10 s) `5.10%`.
- **Worst-Case Robustness (Performance Profiles):** CoDE attains the tightest worst-case ratio of all heuristic/learned methods on both suites (**$\tau_{\max} = 1.23$ on TA**, **$1.25$ on DMU**), solving 100% of instances before both Self-Labeling ($1.29$ / $1.32$) and GPHH ($1.25$ / $1.26$).

### 2. Scalability (`exp3_scalability/`, 225 → 1,000,000 ops)
- Evaluated zero-shot (`seed_2`) alongside `GPHH`, `EoH`, `MWKR`, `MOPNR`, `FIFO`, `SPT`, `INSA` ($\le 2{,}000$ ops), and 60 s `CP-SAT` across 10 real scales (`ta:15×15`..`tai:1000×1000`, 10 instances each), strictly ordered by operation count ($J \times M$).
- **At `ta:100×20` (2,000 ops):** CoDE (`5.37%`, `188 ms`) outperforms 60 s CP-SAT (`5.56%`, `60.1 s` — 319× faster), GPHH (`7.43%`), and EoH (`8.39%`).
- **At `tai:1000×1000` (1,000,000 ops — 6,667× transfer):** CoDE ranks **#1 at `9.90%`** (`76.1 s/inst` on GPU), ahead of GPHH (`11.02%`), MWKR (`25.18%`), MOPNR (`25.39%`), EoH (`28.11%`), FIFO (`32.36%`), and SPT (`50.89%`). 60 s CP-SAT solves only 5/10 on `tai:100×100` and 0/10 on `tai:1000×10`.

### 3. Ablations, Interpretability & Classical Suites (`ablations/`, `appendix/`)
- **Expert Capacity (`ablations/experts/`):** Soft cap ($\le K$) self-regularizes to 2–3 experts in 7/8 runs and peaks at $K \le 4$ (`14.80%` TA / `23.62%` DMU), consistently outperforming hard exact $= K$.
- **2×2 CEX × Z3 (`ablations/feedback/`):** `CEX + Z3` (`14.80%` / `23.62%`) > `CEX + No Z3` (`15.42%` / `24.50%`) >> `No CEX + No Z3` (`22.03%` / `34.57%`) and `No CEX + Z3` (`22.67%` / `34.45%`).
- **11 LLM Backbones (`ablations/llms/`):** `GPT-6.2 Astra` (`14.79%` / `22.86%`) matches `DeepSeek v4.1 Flash` (`14.80%` / `23.62%`); same-model causal reasoning control drops monotonically (`Medium` `14.80%` → `Low` `15.76%` → `None` Failed `0/10`).
- **Interpretability (`ablations/interpretability/`):** `seed_2` proves **8/8 formal claims** and routes consistently across TA (`49%` MWKR / `39%` bottleneck / `13%` early) and DMU (`52%` / `35%` / `13%`).
- **All 8 Classical Families (`appendix/tab_all_classical.tex`, 242 instances):** `seed_2` ranks #1 among non-exact heuristics on every single family (`ft` 15.72%, `la` 9.38%, `abz` 13.88%, `orb` 16.06%, `swv` 19.91%, `yn` 18.62%, `ta` 14.31%, `dmu` 21.98%).

---

## Re-rendering Figures from Cache

```bash
.venv/bin/python experiments/replot_all_and_captions.py \
  --our-name "CoDE (Ours)" \
  --exclude-methods FIFO ReEvo \
  --legend-ncol 5 \
  --smooth 2.0
```
