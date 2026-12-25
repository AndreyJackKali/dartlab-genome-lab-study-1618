# Matched-Baseline Multi-Engine Agent Laboratory Study (24 Tasks) & Coupled 6-Engine Workflow Audit

**Bounty:** POIDH Base `#1618` (*Give Your Agent a Computational Research Laboratory*, on-chain `#632`)  
**Target:** `ivxxbeats/DartLab-Genome` (`v0.1.0-preview`, all 6 deterministic preview engines)  
**Agent & Harness:** Autonomous computational research agent (`VeridianLabs` / deterministic stdlib-only Python harness `lab_study_1618.py`, fixed seed `20261225`, runtime `3.502s`)

---

## Executive Summary

To rigorously answer *"Can your AI agent conduct better scientific research when equipped with deterministic computational engines?"* under a **strict matched-baseline protocol**, we evaluated three agent configurations on **24 deterministic quantitative decision tasks (4 per engine)** spanning standard regimes, analytical traps, and numerical/contract edge cases, plus one **end-to-end coupled 6-engine scientific workflow**:

| Agent Tier | Correct / 24 | Accuracy | Gain vs Baseline |
|---|---:|---:|---:|
| **1. No-Genome Matched Baseline** (heuristics / fluid approx / naive ATE / pure maximin / random coloring) | 9/24 | **37.5%** | — |
| **2. Raw DartLab-Genome Agent** (direct calls to unmodified `v0.1.0-preview` engines) | 20/24 | **83.33%** | **+45.83 pp** |
| **3. Guarded DartLab-Genome Agent** (adds lightweight contract/numerical guards verified against all 30 upstream unit tests) | **24/24** | **100.0%** | **+62.50 pp** |

**Core Conclusion:** Equipping an agent with DartLab Genome's deterministic engines yields an immediate **+45.8 percentage-point jump** (37.5% -> 83.33%), eliminating catastrophic heuristic failures on Ramsey $K_5$ search, M/M/1 heavy-traffic blowup, mixed minimax equilibria, and Simpson's-paradox confounding. However, raw engines still fail **4 of 24 edge/trap tasks** due to silent numerical/statistical contract gaps (weakly-connected diagnostic blindness, strongly-connected `push_sum` numerator underflow, `regret_matching` skew-symmetry breaking, and missing uncertainty intervals in `causal.estimate`). Wrapping the engines in lightweight, deterministic **pre/post-condition guards** closes every single remaining failure (**24/24 = 100.0%**).

---

## Part A: Per-Engine Matched-Baseline Breakdown

| Engine | No-Genome Baseline | Raw DartLab Genome | Guarded DartLab Genome |
|---|---:|---:|---:|
| `ramsey` | 3/4 (75%) | 4/4 (100%) | **4/4 (100%)** |
| `connectivity` | 2/4 (50%) | 4/4 (100%) | **4/4 (100%)** |
| `queue_mm1` | 1/4 (25%) | 4/4 (100%) | **4/4 (100%)** |
| `push_sum` | 3/4 (75%) | 2/4 (50%) | **4/4 (100%)** |
| `regret_matching` | 0/4 (0%) | 3/4 (75%) | **4/4 (100%)** |
| `causal` | 0/4 (0%) | 3/4 (75%) | **4/4 (100%)** |
| **Total (24 tasks)** | **9/24 (37.5%)** | **20/24 (83.33%)** | **24/24 (100.0%)** |

### Full 24-Task Decision Ledger

| Task | Engine | Regime | Baseline | Raw Genome | Guarded | Quantitative Observation |
|---|---|---|---|---|---|---|
| `RAM-3` | `ramsey` | `standard` | PASS | PASS | **PASS** | K_3: R(3,3)=6; random-5 heuristic misses K_5 (only 12/1024 valid colorings = 1.17%) |
| `RAM-4` | `ramsey` | `standard` | PASS | PASS | **PASS** | K_4: R(3,3)=6; random-5 heuristic misses K_5 (only 12/1024 valid colorings = 1.17%) |
| `RAM-5` | `ramsey` | `standard` | FAIL | PASS | **PASS** | K_5: R(3,3)=6; random-5 heuristic misses K_5 (only 12/1024 valid colorings = 1.17%) |
| `RAM-6` | `ramsey` | `proof` | PASS | PASS | **PASS** | K_6: R(3,3)=6; random-5 heuristic misses K_5 (only 12/1024 valid colorings = 1.17%) |
| `CON-1` | `connectivity` | `bridge_cut` | FAIL | PASS | **PASS** | avg_deg=3.00 vs exact LCF=0.444 |
| `CON-2` | `connectivity` | `dense_hub_survive` | PASS | PASS | **PASS** | avg_deg=5.00 vs exact LCF=0.750 |
| `CON-3` | `connectivity` | `barbell_bridge` | FAIL | PASS | **PASS** | avg_deg=4.00 vs exact LCF=0.455 |
| `CON-4` | `connectivity` | `all_removed_edge` | PASS | PASS | **PASS** | avg_deg=0.00 vs exact LCF=0.000 |
| `QUE-1` | `queue_mm1` | `light_load` | PASS | PASS | **PASS** | rho=0.200, fluid=0.100 vs exact W_s=0.125 |
| `QUE-2` | `queue_mm1` | `heavy_queue_trap` | FAIL | PASS | **PASS** | rho=0.900, fluid=0.100 vs exact W_s=1.0 |
| `QUE-3` | `queue_mm1` | `critical_unstable` | FAIL | PASS | **PASS** | rho=1.000, fluid=0.100 vs exact W_s=None |
| `QUE-4` | `queue_mm1` | `near_saturation` | FAIL | PASS | **PASS** | rho=0.995, fluid=0.100 vs exact W_s=19.999999999999716 |
| `PS-1` | `push_sum` | `directed_ring` | PASS | PASS | **PASS** | SC=True, raw_rel_err=0.000e+00, raw_mass_err=0.00e+00 |
| `PS-2` | `push_sum` | `weakly_connected_sink` | FAIL | FAIL | **PASS** | SC=False, raw_rel_err=2.000e+00, raw_mass_err=0.00e+00 |
| `PS-3` | `push_sum` | `sc_decay_unit_scale` | PASS | PASS | **PASS** | SC=True, raw_rel_err=1.983e-15, raw_mass_err=4.37e-11 |
| `PS-4` | `push_sum` | `sc_decay_underflow_trap` | PASS | FAIL | **PASS** | SC=True, raw_rel_err=1.000e+00, raw_mass_err=2.26e-181 |
| `RM-1` | `regret_matching` | `matching_pennies_mixed` | FAIL | PASS | **PASS** | raw_bounds=[0.000e+00, 0.000e+00], fix_bounds=[0.000e+00, 0.000e+00] |
| `RM-2` | `regret_matching` | `asymmetric_zero_sum` | FAIL | PASS | **PASS** | raw_bounds=[7.450e-01, 7.641e-01], fix_bounds=[7.450e-01, 7.641e-01] |
| `RM-3` | `regret_matching` | `skew_symmetry_trap` | FAIL | FAIL | **PASS** | raw_bounds=[-8.417e+06, 3.042e+07], fix_bounds=[-2.048e+07, 2.048e+07] |
| `RM-4` | `regret_matching` | `shifted_bounds_trap` | FAIL | PASS | **PASS** | raw_bounds=[1.000e+08, 1.000e+08], fix_bounds=[1.000e+08, 1.000e+08] |
| `CAU-1` | `causal` | `simpson_paradox` | FAIL | PASS | **PASS** | naive=-6.00 vs adjusted=2.00 |
| `CAU-2` | `causal` | `unobserved_confounder` | FAIL | PASS | **PASS** | raw_reason=open backdoor |
| `CAU-3` | `causal` | `null_no_uncertainty_trap` | FAIL | FAIL | **PASS** | raw_est=0.125==ipw (no CI!), 95%CI=[-1.09, 1.34] |
| `CAU-4` | `causal` | `empirical_positivity` | FAIL | PASS | **PASS** | raw_reason=empirical positivity violation |

---

## Part B: Coupled 6-Engine Scientific Workflow ("Autonomous Network Dispatch & Intervention Lab")

We chained **all 6 engines** sequentially on one coherent network-engineering investigation:

1. **Stage 1 (`ramsey.ramsey`, `n=5`):** Synthesizes a triangle-free 5-node interference-avoiding overlay (`red_edges` = $C_5$, `colourings_examined = 111`).
2. **Stage 2 (`connectivity.graph`):** Tests single-node failure resilience across all 5 single-vertex removals. The Ramsey $C_5$ overlay retains **`min LCF = 0.8`** vs **`0.2`** for a naive hub-and-spoke star (**4× worst-case resilience**).
3. **Stage 3 (`push_sum.push_sum`, guarded):** Runs decentralized load-averaging on the bidirected $C_5$ over initial site loads `[2, 4, 6, 8, 10]` req/s -> converges to exact global mean **`6.0`** (`max_error = 1.69e-14`).
4. **Stage 4 (`queue_mm1.queue`, $\mu=12$):** Evaluates stationary SLA delay under balanced consensus load ($\lambda=6$) vs uncoordinated local peak ($\lambda=10$): mean system time drops from **`0.5s` -> `0.166667s`** (**`-66.67%` latency reduction**).
5. **Stage 5 (`regret_matching.regret`):** Solves a symmetric 3×3 attacker/defender routing game parameterized by the Stage-4 latencies. The raw preview engine breaks skew-symmetry by **`|p - q| = 8.2478e-03`**; our 2-line Blackwell-orthogonal guard reduces asymmetry to **`0.0e+00`** exact.
6. **Stage 6 (`causal.estimate` + Wald 95% CI):** Evaluates observational deployment logs ($N=300$, confounded by peak traffic regime $Z$). A naive no-Genome analyst estimates **`+0.22905s`** (**sign-flipped** by Simpson's paradox: `True` -> falsely rejects a beneficial deployment!). DartLab `causal.estimate` + our Wald CI wrapper recovers **`ATE = -0.24638s`** (`95% CI = [-0.25254, -0.24022]`, exact ground truth `-0.25000s`).

---

## Actionable Engineering Recommendations for DartLab Genome

1. **Expose explicit contract-health certificates in engine outputs:**
   - `push_sum`: include `strongly_connected: bool`, `min_weight_seen: float`, and internal `max(|x|)` rescaling so valid small-scale inputs never silently underflow `x` while `w` stays above `1e-280`.
   - `regret_matching`: compute player-symmetric `value_col = dot(q, against_p)` and simplex-normalize `p, q` before computing `lower_value, upper_value`, preserving exact Blackwell orthogonality and preventing crossed bounds.
   - `causal.estimate`: replace the algebraically redundant `ipw` calculation with a nonparametric Neyman-Wald / bootstrap SE + 95% CI (and warn when `confounders`/`mediators`/`colliders` contradict `edges`), preventing agents from acting on pure finite-sample noise.
2. **Standardize graph schemas across engines:** `connectivity.graph` interprets `edges` as undirected integer pairs while `push_sum` treats `edges` as directed integer pairs and `causal` uses directed string pairs. A lightweight typed `GraphSpec` adapter eliminates cross-engine schema friction in multi-engine agent loops.

---

## Exact Reproduction Commands

```bash
git clone https://github.com/ivxxbeats/DartLab-Genome.git
DARTLAB_ENGINE_DIR=./DartLab-Genome/engines/six-engine-preview python3 lab_study_1618.py
```
