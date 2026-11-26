import sys
import os
import csv
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_multiclass_routing as smr

def ci95_hw(vals):
    arr = np.array(vals, dtype=float)
    se = np.std(arr, ddof=1) / np.sqrt(len(arr))
    return float(smr.T_CRIT_99 * se)

def run_d2_stress_test(t_triage, q3_misroute, w3_share, n_reps=100):
    w2 = 0.35
    w1 = 1.0 - w2 - w3_share
    w_vec = np.array([w1, w2, w3_share])

    mu_ai_b, sig_ai_b = smr.lognorm_params(1.0, 0.20)
    mu_ai_c, sig_ai_c = smr.lognorm_params(1.5, 0.20)
    mu_val_b = [smr.lognorm_params(m, 0.20)[0] for m in smr.T_VAL_B_MEAN]
    sig_val_b = [smr.lognorm_params(m, 0.20)[1] for m in smr.T_VAL_B_MEAN]
    mu_val_c = [smr.lognorm_params(m, 0.20)[0] for m in smr.T_VAL_C_MEAN]
    sig_val_c = [smr.lognorm_params(m, 0.20)[1] for m in smr.T_VAL_C_MEAN]
    mu_rew = [smr.lognorm_params(m, 0.50)[0] for m in smr.T_REW_MEAN]
    sig_rew = [smr.lognorm_params(m, 0.50)[1] for m in smr.T_REW_MEAN]
    mu_man = [smr.lognorm_params(m, 0.50)[0] for m in smr.T_MAN_MEAN]
    sig_man = [smr.lognorm_params(m, 0.50)[1] for m in smr.T_MAN_MEAN]

    u_peaks, waits, p95_cts, slas, e_ss = [], [], [], [], []
    rep_rows = []
    for r in range(n_reps):
        rng = np.random.default_rng(42 + r)
        arrs = []
        for t_start, t_end, base_interval in smr.SUB_INTERVALS:
            t = t_start
            while True:
                t += rng.exponential(base_interval)
                if t >= t_end:
                    break
                arrs.append(t)
        arrs = np.array(arrs)
        n_req = len(arrs)
        tiers = rng.choice([0, 1, 2], size=n_req, p=w_vec)

        ai_lat = np.zeros(n_req)
        s_times = np.zeros(n_req)

        # Tier 0 (Routine -> Vanilla B)
        m0 = (tiers == 0)
        if np.any(m0):
            ai_lat[m0] = rng.lognormal(mu_ai_b, sig_ai_b, np.sum(m0))
            tv = rng.lognormal(mu_val_b[0], sig_val_b[0], np.sum(m0))
            tr = rng.lognormal(mu_rew[0], sig_rew[0], np.sum(m0))
            fail = rng.random(np.sum(m0)) < smr.PF_B_MEAN[0]
            s_times[m0] = tv + fail * tr

        # Tier 1 (Structured -> Compound C)
        m1 = (tiers == 1)
        if np.any(m1):
            ai_lat[m1] = rng.lognormal(mu_ai_c, sig_ai_c, np.sum(m1))
            tv = rng.lognormal(mu_val_c[1], sig_val_c[1], np.sum(m1))
            tr = rng.lognormal(mu_rew[1], sig_rew[1], np.sum(m1))
            fail = rng.random(np.sum(m1)) < smr.PF_C_MEAN[1]
            s_times[m1] = tv + fail * tr

        # Tier 2 (Complex -> Manual unassisted, OR misrouted to Vanilla B with prob q3_misroute)
        m2 = (tiers == 2)
        n2 = np.sum(m2)
        if n2 > 0:
            mis = rng.random(n2) < q3_misroute
            idx2 = np.where(m2)[0]
            idx_mis = idx2[mis]
            idx_ok = idx2[~mis]
            if len(idx_ok) > 0:
                s_times[idx_ok] = rng.lognormal(mu_man[2], sig_man[2], len(idx_ok))
            if len(idx_mis) > 0:
                ai_lat[idx_mis] = rng.lognormal(mu_ai_b, sig_ai_b, len(idx_mis))
                tv = rng.lognormal(mu_val_b[2], sig_val_b[2], len(idx_mis))
                tr = rng.lognormal(mu_rew[2], sig_rew[2], len(idx_mis))
                fail = rng.random(len(idx_mis)) < smr.PF_B_MEAN[2]
                s_times[idx_mis] = tv + fail * tr

        # Add upfront human triage overhead as additive workload bundled into the service encounter
        s_times += t_triage

        res = smr.simulate_fcfs_queue(arrs, ai_lat, s_times, m_staff=2)
        u_peaks.append(res['u_peak'])
        waits.append(res['wait_comp'])
        p95_cts.append(res['p95_ct_comp'])
        slas.append(res['sla_24h_viol_pct'])
        e_ss.append(res['E_S'])
        rep_rows.append({
            'w3_pct': int(w3_share * 100),
            'T_triage_min': t_triage,
            'q3_pct': int(q3_misroute * 100),
            'replication': r + 1,
            'seed': 42 + r,
            **res
        })

    # Analytical rho_peak
    e_s_ana = (w1 * (smr.T_VAL_B_MEAN[0] + smr.PF_B_MEAN[0] * smr.T_REW_MEAN[0]) +
               w2 * (smr.T_VAL_C_MEAN[1] + smr.PF_C_MEAN[1] * smr.T_REW_MEAN[1]) +
               w3_share * ((1 - q3_misroute) * smr.T_MAN_MEAN[2] +
                           q3_misroute * (smr.T_VAL_B_MEAN[2] + smr.PF_B_MEAN[2] * smr.T_REW_MEAN[2])) +
               t_triage)
    rho_peak = (6.25 * e_s_ana) / 120.0
    print(f"w3={int(w3_share*100):2d}% | T_tri={t_triage:3.1f}m | q3={int(q3_misroute*100):2d}% | Ana E[S]={e_s_ana:5.2f}m | rho_p={rho_peak:5.3f} | U_p={smr.fmt_ci(u_peaks,1)}% | W={smr.fmt_ci(waits,1)}m | p95={smr.fmt_ci(p95_cts,1)}m | SLA>8h={smr.fmt_ci(slas,2)}%")
    summary_row = {
        'w3_pct': int(w3_share * 100),
        'T_triage_min': t_triage,
        'q3_pct': int(q3_misroute * 100),
        'Ana_E_S': round(e_s_ana, 2),
        'Ana_rho_peak': round(rho_peak, 3),
        'Sim_E_S_mean': round(float(np.mean(e_ss)), 2),
        'Sim_E_S_ci95': round(ci95_hw(e_ss), 2),
        'U_peak_mean': round(float(np.mean(u_peaks)), 2),
        'U_peak_ci95': round(ci95_hw(u_peaks), 2),
        'Wait_mean': round(float(np.mean(waits)), 2),
        'Wait_ci95': round(ci95_hw(waits), 2),
        'p95_CT_mean': round(float(np.mean(p95_cts)), 2),
        'p95_CT_ci95': round(ci95_hw(p95_cts), 2),
        'SLA_viol_mean': round(float(np.mean(slas)), 2),
        'SLA_viol_ci95': round(ci95_hw(slas), 2),
    }
    return summary_row, rep_rows

if __name__ == '__main__':
    print("=== D2-ABLATION FULL 27-CONFIG FACTORIAL STRESS TEST (100 REPLICATIONS EACH) ===")
    summary_rows = []
    all_rep_rows = []
    for w3 in [0.15, 0.20, 0.25]:
        for t_tri in [0.0, 0.5, 1.0]:
            for q3 in [0.0, 0.10, 0.20]:
                s_row, r_rows = run_d2_stress_test(t_tri, q3, w3, n_reps=100)
                summary_rows.append(s_row)
                all_rep_rows.extend(r_rows)

    out_dir = os.path.dirname(os.path.abspath(__file__))
    sum_path = os.path.join(out_dir, 'results_d2_stress_test.csv')
    reps_path = os.path.join(out_dir, 'results_d2_stress_test_reps.csv')

    with open(sum_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    with open(reps_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(all_rep_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rep_rows)

    print(f"\nExported 27-config summary CIs to {sum_path}")
    print(f"Exported {len(all_rep_rows)} individual replications to {reps_path}")