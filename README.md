# CoDE: Counterexample-Guided Dispatching Experts for Job Shop Scheduling

Official anonymous code and artifact repository for **CoDE**, a Counterexample-Guided Inductive Synthesis (CEGIS) framework that synthesizes compact, interpretable, Z3-verified Mixture-of-Experts (`NamedGatedMoE`) dispatching policies for the Job Shop Scheduling Problem (JSSP).

CoDE alternates between:
1. **Stage 1 (Synthesis & Formal Checking):** An LLM Writer proposes a named MoE policy in JSON alongside mandatory behavioral claims, checked by a single-pass schema validator and an SMT verifier (Z3) in a bounded repair loop.
2. **Stage 2 (Evaluation, Stall-Gated Oracle & Summarization):** Verified candidates are evaluated in a GPU-vectorized Giffler–Thompson (`GTSim`) active-schedule simulator. While validation gap improves, the writer receives only lightweight incumbent diagnostics; upon stalling for $k$ consecutive rejections, CoDE lazily runs an exact CP-SAT reachability oracle (`OracleTraceChecker`) to extract decision-level counterexamples, clusters them deterministically, and passes a strictly factual $\le W_{\max}$-word paragraph from an LLM Summarizer Agent (refreshed every $k_{\mathrm{ref}}$ further rejections) back to the writer.

---

## Paper-to-Codebase Terminology & Symbol Key

Because the repository uses internal engineering names (e.g., `CEGIS-Dispatch`, `NamedGatedMoE`, `stall_gated`), the table below maps every paper term and symbol directly to its codebase identifier, CLI flag, and default value in the paper's 5-seed makespan runs.

| Paper Term / Symbol | Codebase Identifier / CLI Flag | Paper Default | Primary Source File |
| :--- | :--- | :--- | :--- |
| **CoDE** (framework) | `CEGIS-Dispatch` / `main.py` | — | `main.py` |
| Named MoE dispatching policy | `NamedGatedMoE` (`--model moe`) | `moe` | `models/moe.py` |
| Giffler–Thompson simulator | `GTSim` | active schedule | `simulator.py` |
| Conflict set $C_t$, candidate $x_i$, context $c$ | `conflict`, `CANDIDATE_FEATURES` (16), `CONTEXT_FEATURES` (4) | makespan (`--no-due-dates`) | `models/policy.py`, `simulator.py` |
| Writer Agent | `OpenRouterLLMWriter` (`--llm openrouter --llm-model ...`) | `deepseek/deepseek-v4.1-flash` (`medium`) | `llm.py`, `prompt/system_prompt.txt` |
| Summarizer Agent | `LLMCounterexampleSummarizer` | same model (`medium`) | `summarizer.py`, `prompt/summarizer_prompt.txt` |
| Schema validator (RC1) | `validate_spec` / `validate_claims` | enabled | `models/moe.py` |
| SMT verifier (RC2 + soft warnings) | `Z3` (`--verifier z3`) | `z3` (`5s` / `1.5s`) | `verifiers.py` |
| CP-SAT reachability oracle | `OracleTraceChecker` / `CPSAT` | OR-Tools `9.15.6755`, `4` workers | `oracle.py` |
| Attribution & 3-layer report | `attribute_counterexample`, `cluster_attributions`, `build_feedback_report` | deterministic | `feedback.py` |
| Minimal incumbent diagnostics | `MinimalFeedback` (`build_minimal_feedback`) | active when `stall < k` | `feedback.py` |
| Outer CE iteration budget $N_{\mathrm{iter}}$ | `--max-ce-itr` | `60` | `main.py` |
| Repair attempts per iteration $N_{\mathrm{repair}}$ | `--max-ver-itr` | `10` | `main.py` |
| Target validation gap $\epsilon$ | `--target-gap` | `0.01` (`1%`) | `main.py`, `oracle.py` |
| Soft-stall CEX trigger $k$ | `--hint-stall` (with `--feedback-mode stall_gated`) | `3` | `main.py` |
| Adaptive hint refresh interval $k_{\mathrm{ref}}$ | `--hint-refresh-every` | `2` | `main.py` |
| Hard-stall termination $k_{\max}$ | `--max-stall` | `15` | `main.py` |
| Accepted policy history cap $N_{\mathrm{acc}}$ | `--max-accepted-history` (`PolicyHistory`) | `5` (rejected purged on accept) | `utils/llm_utils.py` |
| Summarizer word cap $W_{\max}$ | `--summary-max-words` | `400` | `summarizer.py` |
| Expert budget $K$ (soft / exact) | `--max-experts`, `--min-experts`, `--exact-experts` | `1..4` (soft cap $\le 4$) | `models/moe.py` |
| Unread discriminator threshold $\delta_{\mathrm{unread}}$ | `DEFAULT_TAU_UNREAD` | `0.75` | `feedback.py` |
| Report top clusters $K_c$ / reps $n_{\mathrm{rep}}$ | `--n-clusters` / `--n-rep` | `5` / `2` | `feedback.py` |
| Training set $\mathcal{T}$ / Validation set $\mathcal{V}$ | `--train-path` / `--val-path` | `./data/mixed_train_0` (48) / `./data/mixed_val_0` (60) | `utils/data.py` |

---

## Repository Structure

```text
.
├── README.md                           # This guide (includes paper-to-codebase key)
├── requirements.txt                    # Pinned Python dependencies
├── main.py                             # Main CoDE synthesis loop (Stage 1 + Stage 2)
├── evaluate.py                         # Standalone zero-shot policy evaluator & plotter
├── scorer.py                           # Unified Scorer wrapper around NamedGatedMoE
├── simulator.py                        # Batched GPU/CPU Giffler–Thompson simulator (GTSim)
├── llm.py                              # OpenRouter, Ollama, and offline Stub LLM writers
├── verifiers.py                        # Schema check (RC1), 3-tier Z3 verifier (RC2), soft warnings
├── oracle.py                           # CP-SAT active-schedule reachability & regret oracle
├── feedback.py                         # Attribution, clustering, 3-layer report, MinimalFeedback
├── summarizer.py                       # Strictly factual LLM Summarizer Agent + word-cap guard
├── models/
│   ├── moe.py                          # NamedGatedMoE, deterministic compiler, schema & budgets
│   ├── policy.py                       # Candidate/relative/context features & linear condition parser
│   └── ...                             # Additional scorer modules (MLP, TRM, EQL)
├── baselines/
│   ├── insa.py                         # Exact disjunctive-graph INSA constructive heuristic
│   └── external_scorers.py             # GPU-vectorized bit-exact EoH and GPHH scorers for scalability
├── prompt/
│   ├── system_prompt.txt               # Writer Agent system prompt
│   ├── context_prompt.txt              # JSSP setting and feature schema context
│   └── summarizer_prompt.txt           # Strictly descriptive Summarizer Agent prompt
├── experiments/
│   ├── common.py                       # Shared hyperparameters, parallel runner, IEEE plotters
│   ├── run_multiseed.py                # 5-seed parallel synthesis & zero-shot TA/DMU aggregation
│   ├── exp1_makespan.py                # Exp 1: TA & DMU tables + Dolan–Moré performance profiles
│   ├── exp3_scalability.py             # Exp 3: Zero-shot scalability (225 to 1,000,000 ops)
│   ├── run_ablations.py                # Ablations (experts, 2x2 feedback/Z3, 11 LLMs, interpretability, appendix)
│   ├── es_baseline.py                  # OpenAI-ES continuous weight baseline on NamedGatedMoE
│   └── replot_all_and_captions.py      # Re-render all paper plots & captions from cached JSONs
├── utils/
│   ├── data.py                         # Synthetic mixed/uniform dataset generator & loader
│   ├── benchmark.py                    # Public JSSP benchmark & BKS loader
│   ├── eval_utils.py                   # Classical PDRs, policy loading, LaTeX/CSV exporters
│   ├── async_eval.py                   # Non-blocking background held-out test evaluator
│   ├── llm_utils.py                    # Prompt formatting, PolicyHistory, JSON parsing
│   ├── logger.py                       # Experiment & policy evolution logging
│   └── plotting.py                     # Convergence plots and 2D MoE routing maps
├── data/
│   ├── mixed_train_0/                  # 48 mixed synthetic training instances (6x6..15x10)
│   ├── mixed_val_0/                    # 60 mixed synthetic validation instances (6x6..15x10)
│   ├── instances/                      # Standard benchmarks (ft, la, abz, orb, swv, yn, ta, dmu, tai)
│   └── solutions/                      # Unified BKS (bks.json) & cached CP-SAT solutions
├── results/
│   ├── final/                          # All final paper tables, figures, checkpoints & JSONs
│   ├── baseline_results/               # Per-instance baseline JSONs for Exp 1 profiles
│   └── additional_baseline_results/    # GPHH (Nguyen) & EoH artifacts for Exp 1 & Exp 3
└── tests/                              # Unit & integration test suite (20 tests)
```

---

## Setup & Installation

### Tested Environment
- **OS:** Ubuntu 22.04.4 LTS (Linux 6.8)
- **Hardware:** AMD Ryzen 9 7950X (16 cores / 32 threads), 128 GB RAM, NVIDIA GeForce RTX 4090 (24 GB VRAM)
- **Key Versions:** Python 3.12, PyTorch 2.15.0, OR-Tools 9.15.6755, `z3-solver` 5.4.1.0

### Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### API Key (Only Required for New LLM Synthesis Runs)
All evaluation, scalability, plotting, and unit tests run completely offline. To run new LLM synthesis via OpenRouter, export your key (or place it in `.env`, which is gitignored):
```bash
export OPENROUTER_API_KEY="sk-or-..."
```

### Quick Offline Verification (Tests & Stub Run)
Run the full unit and integration test suite (20 tests, ~25 s on CPU):
```bash
.venv/bin/python -m unittest discover -s tests -v
```

Run an offline end-to-end smoke synthesis with the deterministic stub writer:
```bash
.venv/bin/python main.py \
  --model moe --llm stub --verifier z3 \
  --train-path ./data/mixed_train_0 --val-path ./data/mixed_val_0 \
  --max-ce-itr 4 --max-stall 3 --test-benchmark none --device cpu
```

---

## Reproducing Paper Experiments

### 1. Multi-Seed Synthesis (5 Seeds)
Synthesizes 5 independent policies (`seed` $\in \{0,1,2,3,4\}$) in parallel using our paper configuration (`DeepSeek v4.1 Flash`, medium reasoning, `stall_gated`, $N_{\mathrm{iter}}=60, k=3, k_{\mathrm{ref}}=2, k_{\max}=15, W_{\max}=400, K\le 4$) and evaluates every seed zero-shot on Taillard (80) and DMU (80):
```bash
.venv/bin/python experiments/run_multiseed.py --max-parallel 5
```
Pre-computed checkpoints, specs, logs, and summaries are stored in `results/final/multiseed_makespan/`.

### 2. Main Makespan Benchmark Comparison & Performance Profiles (Taillard & DMU)
Evaluates the 5-seed CoDE policies, classical PDRs, exact INSA, cached 10 s CP-SAT, and per-instance baselines on Taillard (80) and DMU (80), generating LaTeX tables and Dolan–Moré profiles:
```bash
.venv/bin/python experiments/exp1_makespan.py \
  --our-name "CoDE (Ours)" \
  --exclude-methods FIFO ReEvo \
  --legend-ncol 5 \
  --smooth 2.0
```
Outputs are written to `results/final/exp1_makespan/`.

### 3. Zero-Shot Scalability ($225 \to 1{,}000{,}000$ Operations)
Evaluates the best policy (`seed_2`) zero-shot across 10 real scales (`ta:15x15` through `tai:1000x1000`, 10 instances each) against `GPHH`, `EoH`, `MWKR`, `MOPNR`, `FIFO`, `SPT`, `INSA` ($\le 2{,}000$ ops), and 60 s `CP-SAT`:
```bash
.venv/bin/python experiments/exp3_scalability.py \
  --policy results/final/multiseed_makespan/seed_2 \
  --our-name "CoDE (Ours)" \
  --device cuda
```
Outputs are written to `results/final/exp3_scalability/`.

### 4. Ablation Studies, Interpretability & Classical Benchmarks
Run all ablations (or a single study via `--study {experts,feedback,llms,interpretability,appendix}`):
```bash
# Re-evaluate and replot all completed ablations offline (zero LLM calls)
.venv/bin/python experiments/run_ablations.py --study all --eval-only

# Or launch fresh ablation synthesis runs in parallel
.venv/bin/python experiments/run_ablations.py --study all --max-parallel 4
```
- **Expert Capacity ($K \in \{1..8\}$, Soft $\le K$ vs. Hard Exact $= K$):** `results/final/ablations/experts/`
- **2×2 Counterexample Feedback × Z3 Verification:** `results/final/ablations/feedback/`
- **11 LLM Writer Backbones & Causal Reasoning Control:** `results/final/ablations/llms/`
- **Interpretability (`seed_2` 2D Gate Routing Map, Spec & 8 Z3 Claims):** `results/final/ablations/interpretability/`
- **8 Classical JSSP Suites (242 instances: FT, LA, ABZ, ORB, SWV, YN, TA, DMU):** `results/final/appendix/`

Optional Evolution Strategies (OpenAI-ES) continuous baseline on the same MoE topology:
```bash
.venv/bin/python experiments/es_baseline.py \
  --template-spec results/final/multiseed_makespan/seed_2/best_moe_spec.json \
  --steps 5000 --pop-size 32 --out-dir results/final/ablations/es_soft
```

### 5. Standalone Policy Evaluation & Instant Figure Re-rendering
Evaluate any saved policy spec or directory on arbitrary benchmarks:
```bash
.venv/bin/python evaluate.py \
  --policy results/final/multiseed_makespan/seed_2 \
  --datasets ft la abz orb swv yn ta dmu
```

Re-render all paper figures and captions from cached JSON results (zero LLM or GPU recomputation):
```bash
.venv/bin/python experiments/replot_all_and_captions.py \
  --our-name "CoDE (Ours)" \
  --exclude-methods FIFO ReEvo \
  --legend-ncol 5 \
  --smooth 2.0
```

---

## Summary of Main Results (`results/final/`)

- **Main Benchmarks (Zero-Shot from 48 Small Instances):**
  - **CoDE Best (`seed_2`, 40 non-zero params, 8/8 Z3 claims proved):** **14.31%** mean gap on Taillard (80) and **21.98%** on DMU (80), achieving the tightest worst-case performance ratio among all heuristic/learned baselines ($\tau_{\max} = 1.23$ on TA, $1.25$ on DMU).
  - **CoDE 5-Seed Mean ± Std:** **17.06 ± 2.31%** on TA and **26.15 ± 2.88%** on DMU (9.30 ± 0.79% validation gap, using only 2–5 lazy CP-SAT calls per 60-iteration run).
  - **All 8 Classical Suites (242 instances):** Ranks #1 among non-exact heuristics on every family (`ft` 15.72%, `la` 9.38%, `abz` 13.88%, `orb` 16.06%, `swv` 19.91%, `yn` 18.62%, `ta` 14.31%, `dmu` 21.98%).
- **Scalability ($1000\times 1000$, $10^6$ ops — 6,667× transfer):** CoDE ranks **#1 at 9.90% gap** (76.1 s/inst on GPU), beating GPHH (11.02%), MWKR (25.18%), MOPNR (25.39%), EoH (28.11%), and SPT (50.89%), while 60 s CP-SAT fails to solve 5/10 instances at $100\times 100$ and 10/10 at $1000\times 10$.
- **2×2 Feedback × Verifier Ablation (`seed_0` anchor):** `CEX + Z3` (**14.80%** TA / **23.62%** DMU) vs. `CEX + No Z3` (15.42% / 24.50%), `No CEX + No Z3` (22.03% / 34.57%), and `No CEX + Z3` (22.67% / 34.45%).
- **LLM Backbone & Causal Reasoning Ablation:** `GPT-6.2 Astra` (14.79% / 22.86%) and `DeepSeek v4.1 Flash` (14.80% / 23.62%) match closely, while turning reasoning off on `DeepSeek v4.1 Flash` degrades monotonically (`Medium` 14.80% $\to$ `Low` 15.76% $\to$ `None` 0/10 verified).

See `results/final/README.md` for a detailed file-by-file manifest of all saved tables, figures, and captions.
