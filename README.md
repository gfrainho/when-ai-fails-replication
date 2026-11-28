# Computational Replication Package
**Dissertation:** *When AI Fails: Rework and Queue Congestion in Human-Validated LLM Workflows*  
**Author:** Gustavo Finotti Rainho (COPPEAD/UFRJ, 2026)

---

## 1. Files Included
- `sim_multiclass_routing.py`: **Primary verification engine**. Computes and prints all numerical results and 95% confidence intervals for:
  - Homogeneous Baseline (Scenarios A, B, C — **Table 6**) & Stochastic Breakevens (`θ ∈ {1.0, 0.8, 0.7}`)
  - Full-Institute Scaling (`M = 5, N = 10,000`)
  - Multi-Class Extension & Selective Routing (Scenarios A, B0, B, D1, D2, D2-Ablation, C — **Table 7**, including mean `CT`, 95th percentile `p95,CT`, and SLA > 8h violation rates)
  - Automatically exports per-replication CSVs: `results_homogeneous_reps.csv` and `results_multiclass_reps.csv` (generated on run; not pre-committed except where noted).
- `run_d2_triage_stress_test.py`: Executes the full **27-configuration factorial DES stress-test** (100 replications each) varying complex-task share (`w3 ∈ {15%, 20%, 25%}`), additive triage time (`T_triage ∈ {0.0, 0.5, 1.0} min`), and Tier-3 misrouting (`q3 ∈ {0%, 10%, 20%}`), exporting summary CIs (`results_d2_stress_test.csv`, archived in repository) and all 2,700 individual replications (`results_d2_stress_test_reps.csv`, generated on run).
- `generate_frontiers_chart.py`: Generates **Figure 3** (`Sources/conceptual_frontiers.png`) showing the two-panel hyperbolic analytical frontiers and breakeven curves $N^*_{s:A}(p_f)$ (consistent with Table 4 variable costs: `R$ 0.150` for B, `R$ 0.225` for C). *(Figures 1 and 2 in the dissertation are the workflow trajectory diagram and experimental suite flowchart.)*
- `generate_backlog_and_beta_check.py`: Generates **Figure 6** (`Sources/backlog_timeseries.png`, transient queue-length trajectories $L_q(t)$ across the 2,000-hour academic year) and executes the supplementary **Beta concentration robustness check** (`0.5x` and `0.25x` concentrations).
- `simulation_model.R` & `run_sensitivity.R`: Alternative Discrete-Event Simulation (DES) implementation of the same conceptual design in R (`simmer` framework) and two-factor sensitivity sweep (`882` grid cells = `21 × 21 × 2`, `5` replications per cell over a `9,600`-min peak window), generating **Figures 4 and 5** (`Sources/sensitivity_utilization_heatmap.png` and `Sources/sensitivity_rhbb_heatmap.png`), `Sources/sensitivity_grid_results.csv`, and `Sources/queuing_validation_results.csv`.
- `requirements.txt`: Exact tested Python package versions.

---

## 2. Verified Environment & Dependencies
Tested on **Python 3.14.0** (Windows 11) and reproduced on **Python 3.12.14** with:
- `numpy==2.3.4`
- `scipy==1.16.3`
- `matplotlib==3.10.7`

Install via:
```bash
pip install -r requirements.txt
```
*(Optional R environment: `R >= 4.2` with packages `simmer`, `dplyr`, `ggplot2`, `tidyr`.)*

---

## 3. Random Seed Protocols & Execution Commands

### Regenerate Tables 6 & 7, Cycle Time Percentiles, and Replication CSVs:
```bash
python sim_multiclass_routing.py
```
- **PRNG & Seeds:** Uses NumPy `default_rng` (PCG64) with Common Random Numbers (CRN) across `R = 100` replications (`T = 120,000` min), using stream-specific deterministic offsets (`10000 + r` through `70000 + r` for `r in 1..100` in the homogeneous engine; `10000 + r` through `60000 + r` for `r in 1..100` in the multi-class engine).
- **Queue Synchronization:** Arrivals generated via exact piecewise-homogeneous NHPP across the 4 seasonal sub-intervals; FCFS queue ordered strictly at human arrival timestamps (`a_i^H = a_i + T_AI,i`).

### Run the 27-Configuration Factorial D2 Stress Test (Table 8):
```bash
python run_d2_triage_stress_test.py
```
- **PRNG & Seeds:** Uses `default_rng(42 + r)` for `r in 0..99`. `T_triage` is modeled as an additive human workload overhead bundled into the service encounter.

### Regenerate Figure 3 (Analytical Frontiers):
```bash
python generate_frontiers_chart.py
```

### Regenerate Figure 6 (Backlog Time Series) & Beta Concentration Check:
```bash
python generate_backlog_and_beta_check.py
```

### Regenerate Figures 4 & 5 (Two-Panel Sensitivity Heatmaps):
```bash
Rscript run_sensitivity.R
```
*(Generates `Sources/sensitivity_utilization_heatmap.png`, `Sources/sensitivity_rhbb_heatmap.png`, `Sources/sensitivity_grid_results.csv`, and `Sources/queuing_validation_results.csv`.)*
