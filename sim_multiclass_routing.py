import numpy as np

# ==============================================================================
# UNIFIED VERIFICATION & REPRODUCIBILITY SCRIPT (100 REPLICATIONS)
# Master Thesis - Gustavo Finotti Rainho (COPPEAD/UFRJ)
# ==============================================================================
# Implements:
# 1. Exact piecewise-homogeneous Poisson generator across the 4 seasonal sub-intervals:
#    [0, 9600), [9600, 60000), [60000, 69600), [69600, 120000) minutes.
# 2. Exact lognormal moment parametrization: sigma = sqrt(ln(1 + CV^2)), mu = ln(m) - 0.5*sigma^2.
# 3. Pre-generated 7-stream Common Random Numbers (CRN) per request and component.
# 4. Strict FCFS ordering at the human queue entry timestamp (a_i^H = a_i + T_AI,i).
# 5. Exact horizon auditing at T = 120,000 min: separates within-year resource busy
#    hours [0, T] from cohort waiting times (completed by T vs. full drained cohort)
#    and prices API inference across all generated AI requests.
# 6. 100 replications with 95% Confidence Intervals (t_{0.975, 99} = 1.9842) for:
#    - Baseline Homogeneous Scenarios A, B, C (Table 6) & Stochastic Breakevens (theta in {1.0, 0.8, 0.7})
#    - Full-Institute Scaling (S = 1,000, N = 10,000, M = 5 servers)
#    - Multi-Class Scenarios A, B0, B, D1, D2, D2_NoBonus, C (Table 7)
# ==============================================================================

T_YEAR_MIN = 120000.0
SUB_INTERVALS = [
    (0.0, 9600.0, 9.60),                  # Semester 1 Peak: 6.25 req/h (interval = 9.60 min)
    (9600.0, 60000.0, 1680.0 * 60.0 / 3000.0), # Semester 1 Off-Peak: 3000/1680 req/h (interval = 33.60 min)
    (60000.0, 69600.0, 9.60),             # Semester 2 Peak: 6.25 req/h (interval = 9.60 min)
    (69600.0, 120000.0, 1680.0 * 60.0 / 3000.0) # Semester 2 Off-Peak: 3000/1680 req/h (interval = 33.60 min)
]
PEAK_WINDOWS = [(0.0, 9600.0), (60000.0, 69600.0)]
PEAK_TOTAL_MIN = 19200.0
T_CRIT_99 = 1.9842169515086827 # t_{0.975, df=99} for R = 100 replications

W_TIERS = np.array([0.50, 0.35, 0.15])
T_MAN_MEAN = np.array([15.0, 35.0, 205.0 / 3.0])     # Weighted mean = 30.00 min
T_REW_MEAN = np.array([20.0, 55.0, 105.0])           # Weighted mean = 45.00 min
T_VAL_B_MEAN = np.array([3.0, 5.5, 10.5])            # Weighted mean = 5.00 min
T_VAL_C_MEAN = np.array([1.8, 3.3, 6.3])             # Weighted mean = 3.00 min
PF_B_MEAN = np.array([0.10, 0.68, 0.88])             # Weighted mean = 0.420 (42.0%)
PF_C_MEAN = np.array([0.02, 0.05, 0.25 / 3.0])       # Weighted mean = 0.040 (4.0%)

def lognorm_params(mean_val, cv):
    sigma = np.sqrt(np.log(1.0 + cv ** 2))
    mu = np.log(mean_val) - 0.5 * (sigma ** 2)
    return mu, sigma

def generate_exact_nhpp_arrivals(seed_val, scale_factor=1.0):
    """Generates exact piecewise-homogeneous Poisson arrivals across the 4 regime windows."""
    rng = np.random.default_rng(seed_val)
    arrs = []
    for t_start, t_end, base_interval in SUB_INTERVALS:
        interval = base_interval / scale_factor
        t = t_start
        while True:
            t += rng.exponential(interval)
            if t >= t_end:
                break
            arrs.append(t)
    arrs = np.array(arrs)
    tiers = rng.choice([0, 1, 2], size=len(arrs), p=W_TIERS)
    return arrs, tiers

def simulate_fcfs_queue(arrs, ai_lat, s_times, m_staff=2):
    """Simulates a multi-server FCFS queue ordered strictly by human queue entry time arr_q."""
    n_req = len(arrs)
    arr_q = arrs + ai_lat
    order = np.argsort(arr_q, kind='mergesort')
    
    server_free = np.zeros(m_staff)
    waits = np.zeros(n_req)
    cts = np.zeros(n_req)
    end_times = np.zeros(n_req)
    peak_busy = 0.0
    total_busy_within_T = 0.0
    
    for idx_ord in order:
        aq = arr_q[idx_ord]
        srv = np.argmin(server_free)
        start_s = max(aq, server_free[srv])
        end_s = start_s + s_times[idx_ord]
        waits[idx_ord] = start_s - aq
        cts[idx_ord] = end_s - arrs[idx_ord]
        end_times[idx_ord] = end_s
        server_free[srv] = end_s
        
        if start_s < T_YEAR_MIN:
            total_busy_within_T += max(0.0, min(end_s, T_YEAR_MIN) - start_s)
        for p_start, p_end in PEAK_WINDOWS:
            if end_s > p_start and start_s < p_end:
                peak_busy += max(0.0, min(end_s, p_end) - max(start_s, p_start))
                
    completed_mask = end_times <= T_YEAR_MIN
    n_comp = int(np.sum(completed_mask))
    ongoing_at_T = n_req - n_comp
    
    # Defensive handling: return NaN if no requests completed before T
    if n_comp == 0:
        wait_comp = float('nan')
        ct_comp = float('nan')
        p95_ct_comp = float('nan')
        sla_viol = float('nan')
    else:
        wait_comp = float(np.mean(waits[completed_mask]))
        ct_comp = float(np.mean(cts[completed_mask]))
        p95_ct_comp = float(np.percentile(cts[completed_mask], 95))
        sla_viol = float(np.mean(cts[completed_mask] > 480.0)) * 100.0
    
    return {
        'n_arr': n_req,
        'n_comp': n_comp,
        'ongoing_at_T': int(ongoing_at_T),
        'ongoing_pct': (ongoing_at_T / n_req) * 100.0,
        'E_S': float(np.mean(s_times)),
        'hours_within_T': total_busy_within_T / 60.0,
        'hours_full_cohort': float(np.sum(s_times)) / 60.0,
        'u_peak': (peak_busy / (PEAK_TOTAL_MIN * m_staff)) * 100.0,
        'u_ann': (total_busy_within_T / (T_YEAR_MIN * m_staff)) * 100.0,
        'wait_comp': wait_comp,
        'wait_all': float(np.mean(waits)),
        'ct_comp': ct_comp,
        'p95_ct_comp': p95_ct_comp,
        'sla_24h_viol_pct': sla_viol # > 1 working day (480 min = 8 working hours)
    }

def run_homogeneous_experiment(n_reps=100, scale_factor=1.0, m_staff=2):
    mu_man, sig_man = lognorm_params(30.0, 0.50)
    mu_rew, sig_rew = lognorm_params(45.0, 0.50)
    mu_aib, sig_aib = lognorm_params(1.0, 0.20)
    mu_aic, sig_aic = lognorm_params(1.5, 0.20)
    mu_vb, sig_vb = lognorm_params(5.0, 0.20)
    mu_vc, sig_vc = lognorm_params(3.0, 0.20)
    
    scen_reps = {'A': [], 'B': [], 'C': []}
    
    for r in range(1, n_reps + 1):
        # Stream 1: Exact NHPP Arrivals
        arrs, _ = generate_exact_nhpp_arrivals(10000 + r, scale_factor=scale_factor)
        n_req = len(arrs)
        
        # Stream 7: Replication-level Beta & Beta-PERT parameters
        rng_7 = np.random.default_rng(70000 + r)
        pf_b = rng_7.beta(113.7, 157.1)
        pf_c = rng_7.beta(15.3, 367.7)
        c_fixed_c = 180000.0 + 120000.0 * rng_7.beta(2.3333333333, 3.6666666667)
        
        # Streams 2-6: Pre-generated per-request draws
        rng_2 = np.random.default_rng(20000 + r)
        z_ai = rng_2.standard_normal(n_req)
        ai_b = np.exp(mu_aib + sig_aib * z_ai)
        ai_c = np.exp(mu_aic + sig_aic * z_ai)
        
        rng_3 = np.random.default_rng(30000 + r)
        z_val = rng_3.standard_normal(n_req)
        val_b = np.exp(mu_vb + sig_vb * z_val)
        val_c = np.exp(mu_vc + sig_vc * z_val)
        
        rng_4 = np.random.default_rng(40000 + r)
        u_fail = rng_4.random(n_req)
        
        rng_5 = np.random.default_rng(50000 + r)
        rew = rng_5.lognormal(mu_rew, sig_rew, n_req)
        
        rng_6 = np.random.default_rng(60000 + r)
        man = rng_6.lognormal(mu_man, sig_man, n_req)
        
        # Scenario A
        res_a = simulate_fcfs_queue(arrs, np.zeros(n_req), man, m_staff=m_staff)
        # Scenario B
        s_b = val_b + (u_fail < pf_b) * rew
        res_b = simulate_fcfs_queue(arrs, ai_b, s_b, m_staff=m_staff)
        # Scenario C
        s_c = val_c + (u_fail < pf_c) * rew
        res_c = simulate_fcfs_queue(arrs, ai_c, s_c, m_staff=m_staff)
        
        # Record RHBB relative to both canonical 2500*scale and paired H_A
        for code, res in [('A', res_a), ('B', res_b), ('C', res_c)]:
            res['rhbb_canon'] = (1.0 - res['hours_within_T'] / (2500.0 * scale_factor)) * 100.0
            res['rhbb_paired'] = (1.0 - res['hours_within_T'] / res_a['hours_within_T']) * 100.0
            res['c_fixed_c'] = c_fixed_c
            scen_reps[code].append(res)
            
        # Also compute paired stochastic breakevens for theta in {1.00, 0.80, 0.70}
        fc_c = c_fixed_c * 0.35
        fc_b = 18000.0 * 0.35
        for th in [1.00, 0.80, 0.70]:
            sav_ca = th * 1.0 * (res_a['E_S'] - res_c['E_S']) - 0.225
            sav_cb = th * 1.0 * (res_b['E_S'] - res_c['E_S']) - (0.225 - 0.150)
            res_c[f'n_star_CA_{int(th*100)}'] = fc_c / sav_ca
            res_c[f'n_star_CB_{int(th*100)}'] = (fc_c - fc_b) / sav_cb
            
    return scen_reps

def run_multiclass_experiment(n_reps=100):
    policies = [
        'A_Manual',
        'B0_ZeroCov_Counterfactual',
        'B_PosCov_Vanilla',
        'D1_Selective_LowCost',
        'D2_Smart_Triage_Cascade',
        'D2_NoBonus_Ablation',
        'C_PosCov_Compound'
    ]
    pol_reps = {p: [] for p in policies}
    
    mu_aib, sig_aib = lognorm_params(1.0, 0.20)
    mu_aic, sig_aic = lognorm_params(1.5, 0.20)
    
    for r in range(1, n_reps + 1):
        # Stream 1: Exact NHPP Arrivals and Task Tiers
        arrs, tiers = generate_exact_nhpp_arrivals(10000 + r, scale_factor=1.0)
        n_req = len(arrs)
        
        # Pre-generate synchronized normal/uniform draws per request across all 7 policies
        rng_2 = np.random.default_rng(20000 + r)
        z_ai = rng_2.standard_normal(n_req)
        ai_b_vec = np.exp(mu_aib + sig_aib * z_ai)
        ai_c_vec = np.exp(mu_aic + sig_aic * z_ai)
        
        rng_3 = np.random.default_rng(30000 + r)
        z_val = rng_3.standard_normal(n_req)
        
        rng_4 = np.random.default_rng(40000 + r)
        u_fail = rng_4.random(n_req)
        
        rng_5 = np.random.default_rng(50000 + r)
        z_rew = rng_5.standard_normal(n_req)
        
        rng_6 = np.random.default_rng(60000 + r)
        z_man = rng_6.standard_normal(n_req)
        
        # Pre-compute tier-specific durations per request i
        t_man_i = np.zeros(n_req)
        t_man_d2_i = np.zeros(n_req)
        t_rew_i = np.zeros(n_req)
        t_val_b_i = np.zeros(n_req)
        t_val_c_i = np.zeros(n_req)
        pf_b_i = np.zeros(n_req)
        pf_c_i = np.zeros(n_req)
        
        for k in range(3):
            mask = (tiers == k)
            mu_m, sig_m = lognorm_params(T_MAN_MEAN[k], 0.50)
            t_man_i[mask] = np.exp(mu_m + sig_m * z_man[mask])
            
            mu_md2, sig_md2 = lognorm_params(T_MAN_MEAN[k] * 0.85, 0.45)
            t_man_d2_i[mask] = np.exp(mu_md2 + sig_md2 * z_man[mask])
            
            mu_r, sig_r = lognorm_params(T_REW_MEAN[k], 0.50)
            t_rew_i[mask] = np.exp(mu_r + sig_r * z_rew[mask])
            
            mu_vb, sig_vb = lognorm_params(T_VAL_B_MEAN[k], 0.20)
            t_val_b_i[mask] = np.exp(mu_vb + sig_vb * z_val[mask])
            
            mu_vc, sig_vc = lognorm_params(T_VAL_C_MEAN[k], 0.20)
            t_val_c_i[mask] = np.exp(mu_vc + sig_vc * z_val[mask])
            
            pf_b_i[mask] = PF_B_MEAN[k]
            pf_c_i[mask] = PF_C_MEAN[k]
            
        for pol in policies:
            if pol == 'A_Manual':
                ai_lat = np.zeros(n_req)
                s_times = t_man_i
            elif pol == 'B0_ZeroCov_Counterfactual':
                ai_lat = ai_b_vec
                s_times = t_val_b_i + (u_fail < 0.42) * t_rew_i
            elif pol == 'B_PosCov_Vanilla':
                ai_lat = ai_b_vec
                s_times = t_val_b_i + (u_fail < pf_b_i) * t_rew_i
            elif pol == 'D1_Selective_LowCost':
                ai_lat = np.where(tiers == 0, ai_b_vec, 0.0)
                s_t1 = t_val_b_i + (u_fail < pf_b_i) * t_rew_i
                s_times = np.where(tiers == 0, s_t1, t_man_i)
            elif pol == 'D2_Smart_Triage_Cascade':
                ai_lat = np.where(tiers == 0, ai_b_vec, np.where(tiers == 1, ai_c_vec, 0.0))
                s_t1 = t_val_b_i + (u_fail < pf_b_i) * t_rew_i
                s_t2 = t_val_c_i + (u_fail < pf_c_i) * t_rew_i
                s_times = np.where(tiers == 0, s_t1, np.where(tiers == 1, s_t2, t_man_d2_i))
            elif pol == 'D2_NoBonus_Ablation':
                ai_lat = np.where(tiers == 0, ai_b_vec, np.where(tiers == 1, ai_c_vec, 0.0))
                s_t1 = t_val_b_i + (u_fail < pf_b_i) * t_rew_i
                s_t2 = t_val_c_i + (u_fail < pf_c_i) * t_rew_i
                s_times = np.where(tiers == 0, s_t1, np.where(tiers == 1, s_t2, t_man_i))
            elif pol == 'C_PosCov_Compound':
                ai_lat = ai_c_vec
                s_times = t_val_c_i + (u_fail < pf_c_i) * t_rew_i
                
            res = simulate_fcfs_queue(arrs, ai_lat, s_times, m_staff=2)
            pol_reps[pol].append(res)
            
        # Compute paired RHBB vs A_Manual and vs canonical 2500h
        h_a_rep = pol_reps['A_Manual'][-1]['hours_within_T']
        for pol in policies:
            rec = pol_reps[pol][-1]
            rec['rhbb_canon'] = (1.0 - rec['hours_within_T'] / 2500.0) * 100.0
            rec['rhbb_paired'] = (1.0 - rec['hours_within_T'] / h_a_rep) * 100.0
            rec['diff_wait_vs_A'] = rec['wait_comp'] - pol_reps['A_Manual'][-1]['wait_comp']
            
    return pol_reps

def fmt_ci(vals, decimals=2):
    arr = np.array(vals, dtype=float)
    m = np.mean(arr)
    se = np.std(arr, ddof=1) / np.sqrt(len(arr))
    hw = T_CRIT_99 * se
    return f"{m:.{decimals}f} ± {hw:.{decimals}f}"

if __name__ == '__main__':
    print("=== 1. HOMOGENEOUS BASELINE (100 REPLICATIONS, EXACT NHPP & FCFS) ===")
    hom = run_homogeneous_experiment(n_reps=100, scale_factor=1.0, m_staff=2)
    for s in ['A', 'B', 'C']:
        reps = hom[s]
        print(f"Scenario {s}:")
        print(f"  Arrivals: {fmt_ci([x['n_arr'] for x in reps], 1)} | Completed <= T: {fmt_ci([x['n_comp'] for x in reps], 1)} | Ongoing at T: {fmt_ci([x['ongoing_at_T'] for x in reps], 2)} ({fmt_ci([x['ongoing_pct'] for x in reps], 3)}%)")
        print(f"  E[S] (min): {fmt_ci([x['E_S'] for x in reps], 2)} | Hours [0,T]: {fmt_ci([x['hours_within_T'] for x in reps], 1)} | Hours Cohort: {fmt_ci([x['hours_full_cohort'] for x in reps], 1)}")
        print(f"  U_peak (%): {fmt_ci([x['u_peak'] for x in reps], 1)} | Wait comp (min): {fmt_ci([x['wait_comp'] for x in reps], 1)} | Wait all (min): {fmt_ci([x['wait_all'] for x in reps], 1)} | SLA>1d Viol (%): {fmt_ci([x['sla_24h_viol_pct'] for x in reps], 1)}")
        print(f"  RHBB vs 2500h (%): {fmt_ci([x['rhbb_canon'] for x in reps], 1)} | RHBB paired vs HA (%): {fmt_ci([x['rhbb_paired'] for x in reps], 1)}")
    for th in [100, 80, 70]:
        print(f"  Stochastic Breakeven (theta={th/100:.2f}): N*_C:A = {fmt_ci([x[f'n_star_CA_{th}'] for x in hom['C']], 0)} | N*_C:B = {fmt_ci([x[f'n_star_CB_{th}'] for x in hom['C']], 0)}")

    print("\n=== 2. FULL-INSTITUTE SCALING (S=1,000, N=10,000, M=5 SERVERS, 100 REPS) ===")
    hom5 = run_homogeneous_experiment(n_reps=100, scale_factor=2.0, m_staff=5)
    for s in ['A', 'B', 'C']:
        reps = hom5[s]
        print(f"Scenario {s} (M=5, N=10k): U_peak = {fmt_ci([x['u_peak'] for x in reps], 1)}% | Wait = {fmt_ci([x['wait_comp'] for x in reps], 1)}m | Hours = {fmt_ci([x['hours_within_T'] for x in reps], 1)}h | RHBB = {fmt_ci([x['rhbb_canon'] for x in reps], 1)}%")

    print("\n=== 3. MULTI-CLASS EXTENSION & ROUTING (100 REPLICATIONS, EXACT NHPP & FCFS) ===")
    mc = run_multiclass_experiment(n_reps=100)
    ana_map = {
        'A_Manual': (30.00, 1.563),
        'B0_ZeroCov_Counterfactual': (23.90, 1.245),
        'B_PosCov_Vanilla': (32.95, 1.716),
        'D1_Selective_LowCost': (25.00, 1.302),
        'D2_Smart_Triage_Cascade': (13.33, 0.694),
        'D2_NoBonus_Ablation': (14.87, 0.774),
        'C_PosCov_Compound': (5.48, 0.285)
    }
    for pol, reps in mc.items():
        ea, rhop = ana_map[pol]
        h_m = np.mean([x['hours_within_T'] for x in reps])
        ci_h = fmt_ci([x['hours_within_T'] for x in reps], 0)
        ci_paired = fmt_ci([x['rhbb_paired'] for x in reps], 2)
        ci_canon = fmt_ci([x['rhbb_canon'] for x in reps], 2)
        ci_ct = fmt_ci([x['ct_comp'] for x in reps], 1)
        ci_p95 = fmt_ci([x['p95_ct_comp'] for x in reps], 1)
        ci_sla = fmt_ci([x['sla_24h_viol_pct'] for x in reps], 2)
        print(f"{pol:26s} | Ana E[S]={ea:5.2f} (Sim={fmt_ci([x['E_S'] for x in reps], 2)}) | Ana rho={rhop:5.3f} | U_peak={fmt_ci([x['u_peak'] for x in reps], 1)}% | Wait={fmt_ci([x['wait_comp'] for x in reps], 1)}m | CT={ci_ct}m | p95_CT={ci_p95}m | SLA>8h={ci_sla}% | Hours={ci_h}h | RHBB_Paired={ci_paired}% [Canon={ci_canon}%]")

    import csv
    with open('results_homogeneous_reps.csv', 'w', newline='', encoding='utf-8') as f:
        keys = list(hom['C'][0].keys())
        w = csv.DictWriter(f, fieldnames=['scenario', 'replication'] + keys, restval='')
        w.writeheader()
        for s in ['A', 'B', 'C']:
            for r_idx, rec in enumerate(hom[s], start=1):
                w.writerow({'scenario': s, 'replication': r_idx, **rec})

    with open('results_multiclass_reps.csv', 'w', newline='', encoding='utf-8') as f:
        keys = list(mc['A_Manual'][0].keys())
        w = csv.DictWriter(f, fieldnames=['policy', 'replication'] + keys)
        w.writeheader()
        for pol, reps in mc.items():
            for r_idx, rec in enumerate(reps, start=1):
                w.writerow({'policy': pol, 'replication': r_idx, **rec})
    print("\nExported per-replication results to results_homogeneous_reps.csv and results_multiclass_reps.csv.")