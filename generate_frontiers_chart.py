import os
import matplotlib.pyplot as plt
import numpy as np

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), dpi=300, sharey=True)

p_pct = np.linspace(0, 100, 600)
p = p_pct / 100.0
N_max = 6500
N_ref = 5000

# Fixed system parameters: M = 2 servers, 40% of N in 320 peak hours
# lambda_peak(N) = 0.4 * N / 320
# rho_peak = (lambda_peak * E[S]) / (60 * 2) = N * E[S] / 96000
T_rew = 45.0
T_man = 30.0
W_hr = 60.0
theta = 0.80  # Illustrative capacity-realization factor

configs = [
    {
        'ax': axes[0],
        'title': 'Panel A: Scenario B (Vanilla AI, $T_{\\mathrm{val}} = 5.0$ min)',
        'T_val': 5.0,
        'T_AI': 1.0,
        'C_fixed_ann': 18000.0 / 5.0 + 0.15 * 18000.0,  # 6,300
        'var_cost_req': 0.150,  # R$ 0.060 * 2.5 (consistent with Table 4 & sim_multiclass_routing.py)
        'pf_pt': 42.0,
        'pt_label': 'Baseline B\n($p_f=42\\%, N=5,000$)\n$\\rho_{\\mathrm{peak}}=1.245$',
        'pt_offset': (4, -650),
    },
    {
        'ax': axes[1],
        'title': 'Panel B: Scenario C (Compound AI, $T_{\\mathrm{val}} = 3.0$ min)',
        'T_val': 3.0,
        'T_AI': 1.5,
        'C_fixed_ann': 226666.67 / 5.0 + 0.15 * 226666.67,  # 79,333.33
        'var_cost_req': 0.225,  # R$ 0.090 * 2.5 (consistent with Table 4 & sim_multiclass_routing.py)
        'pf_pt': 4.0,
        'pt_label': 'Baseline C\n($p_f=4\\%, N=5,000$)\n$\\rho_{\\mathrm{peak}}=0.250$',
        'pt_offset': (6, -350),
    }
]

for cfg in configs:
    ax = cfg['ax']
    T_val = cfg['T_val']
    E_S = T_val + p * T_rew

    # Hyperbolic stability frontiers as functions of p_f
    N_rho_100 = np.minimum(N_max + 500, 96000.0 / E_S)
    N_rho_085 = np.minimum(N_max + 500, 81600.0 / E_S)

    # Workload reduction frontier (E[S] = T_man = 30)
    pf_work_pct = ((T_man - T_val) / T_rew) * 100.0

    # Dynamic Capacity-Value Breakeven N*(p_f) vs Manual A (at theta = 0.80)
    # Net hourly gain per req = theta * (T_man - E_S)/60 * W_hr - var_cost_req
    net_gain_req = theta * ((T_man - E_S) / 60.0) * W_hr - cfg['var_cost_req']
    with np.errstate(divide='ignore', invalid='ignore'):
        N_be = np.where(net_gain_req > 0.05, cfg['C_fixed_ann'] / net_gain_req, np.nan)

    # Shaded operational zones
    # 1. Workload Amplification (E[S] > T_man)
    ax.fill_between(p_pct, 0, N_max, where=(p_pct >= pf_work_pct), color='#fc4e2a', alpha=0.22,
                    label='Workload Amplification ($E[S] > T_{\\mathrm{manual}}$)')

    # 2. Transient Peak Overload (rho_peak >= 1.0, E[S] < T_man)
    ax.fill_between(p_pct, N_rho_100, N_max, where=(p_pct < pf_work_pct), color='#fd8d3c', alpha=0.30,
                    label='Transient Peak Overload ($\\rho_{\\mathrm{peak}} \\geq 1.0$)')

    # 3. Elevated Queue-Risk (0.85 <= rho_peak < 1.0, E[S] < T_man)
    ax.fill_between(p_pct, N_rho_085, N_rho_100, where=(p_pct < pf_work_pct), color='#fed976', alpha=0.40,
                    label='Elevated Queue-Risk ($0.85 \\leq \\rho_{\\mathrm{peak}} < 1.0$)')

    # 4. Guardrail-Compliant Zone (rho_peak < 0.85) split by Breakeven N*(p_f)
    N_be_clipped = np.where(np.isnan(N_be), N_max + 500, np.minimum(N_be, N_max + 500))
    upper_feasible = np.minimum(N_rho_085, N_max)
    # Sub-breakeven (below N_be and below guardrail)
    ax.fill_between(p_pct, 0, np.minimum(N_be_clipped, upper_feasible), where=(p_pct < pf_work_pct),
                    color='#d9f0a3', alpha=0.45, label='Guardrail-Compliant, Sub-Breakeven ($N < N^*$)')
    # Feasible Capacity Liberation (above N_be and below guardrail)
    ax.fill_between(p_pct, N_be_clipped, upper_feasible,
                    where=((p_pct < pf_work_pct) & (N_be_clipped < upper_feasible)),
                    color='#78c679', alpha=0.45, label='Feasible Capacity Liberation ($\\rho_{\\mathrm{peak}} < 0.85, N \\geq N^*$)')

    # Plot curves
    ax.plot(p_pct, N_rho_085, color='#238b45', linestyle='--', linewidth=1.8,
            label='Managerial Guardrail ($\\rho_{\\mathrm{peak}} = 0.85$)')
    ax.plot(p_pct, N_rho_100, color='#d95f0e', linestyle='-', linewidth=1.8,
            label='Peak Overload Frontier ($\\rho_{\\mathrm{peak}} = 1.0$)')
    ax.axvline(x=pf_work_pct, color='#a50f15', linestyle='-.', linewidth=1.6,
               label='Workload Frontier ($E[S] = T_{\\mathrm{manual}}$)')
    ax.text(pf_work_pct + 1.5, 5800, f'$p_f={pf_work_pct:.1f}\\%$', color='#a50f15', fontsize=8.5, fontweight='bold')
    ax.plot(p_pct, N_be, color='#02818a', linestyle=':', linewidth=2.4,
            label='Capacity Breakeven $N^*(p_f)$ vs. Manual A ($\\theta=0.80$)')

    # Plot baseline N=5,000 reference line and scenario marker
    ax.axhline(y=N_ref, color='gray', linestyle='--', linewidth=0.9, alpha=0.6)
    ax.scatter([cfg['pf_pt']], [N_ref], color='black', s=65, zorder=6)
    ax.annotate(cfg['pt_label'], xy=(cfg['pf_pt'], N_ref),
                xytext=(cfg['pf_pt'] + cfg['pt_offset'][0], N_ref + cfg['pt_offset'][1]),
                fontsize=10.0, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='black', lw=1.2),
                bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='black', alpha=0.92))

    ax.set_title(cfg['title'], fontsize=12.5, fontweight='bold', pad=10)
    ax.set_xlabel('AI Failure Probability ($p_f$, %)', fontsize=11.5)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, N_max)
    ax.set_xticks(np.arange(0, 101, 10))
    ax.tick_params(axis='both', labelsize=10.5)
    ax.grid(True, linestyle=':', alpha=0.55)

axes[0].set_ylabel('Annual Request Volume ($N$, requests/year)', fontsize=11.5)
axes[0].set_yticks(np.arange(0, N_max + 1, 1000))

# Shared legend at bottom
handles, labels = axes[1].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=9.8, frameon=True, bbox_to_anchor=(0.5, -0.10))

fig.suptitle('Analytical Operational, Peak-Congestion, and Capacity-Breakeven Frontiers ($M=2$, 40% Peak Share in 320h)',
             fontsize=13.5, fontweight='bold', y=0.99)
plt.tight_layout(rect=[0, 0.08, 1, 0.95])
os.makedirs('Sources', exist_ok=True)
plt.savefig('Sources/conceptual_frontiers.png', dpi=300, bbox_inches='tight')
print('Successfully generated corrected two-panel hyperbolic conceptual_frontiers.png!')