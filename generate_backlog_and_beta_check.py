import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim_multiclass_routing import (
    T_YEAR_MIN, T_CRIT_99,
    T_MAN_MEAN, T_REW_MEAN, T_VAL_B_MEAN, T_VAL_C_MEAN, PF_B_MEAN, PF_C_MEAN,
    lognorm_params, generate_exact_nhpp_arrivals, simulate_fcfs_queue
)

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Sources')
os.makedirs(OUT_DIR, exist_ok=True)


def run_backlog_timeseries(reps=100, dt_min=60.0):
    grid_t = np.arange(0.0, T_YEAR_MIN + 1e-9, dt_min)  # 2001 points (0..2000 h)
    policies = ['A', 'B', 'D2', 'C']
    qlen_by_pol = {p: np.zeros((reps, len(grid_t))) for p in policies}

    for r in range(1, reps + 1):
        arrs, tiers = generate_exact_nhpp_arrivals(10000 + r, scale_factor=1.0)
        n_req = len(arrs)

        u_ai = np.random.default_rng(20000 + r).random(n_req)
        u_val = np.random.default_rng(30000 + r).random(n_req)
        u_fail = np.random.default_rng(40000 + r).random(n_req)
        u_rew = np.random.default_rng(50000 + r).random(n_req)
        u_man = np.random.default_rng(60000 + r).random(n_req)

        from scipy.stats import norm
        z_ai = norm.ppf(np.clip(u_ai, 1e-12, 1.0 - 1e-12))
        z_val = norm.ppf(np.clip(u_val, 1e-12, 1.0 - 1e-12))
        z_rew = norm.ppf(np.clip(u_rew, 1e-12, 1.0 - 1e-12))
        z_man = norm.ppf(np.clip(u_man, 1e-12, 1.0 - 1e-12))

        def draw_ln(mean_arr, cv, z_vec):
            mu, sig = lognorm_params(mean_arr, cv)
            return np.exp(mu + sig * z_vec)

        t_man = draw_ln(T_MAN_MEAN[tiers], 0.50, z_man)
        t_rew = draw_ln(T_REW_MEAN[tiers], 0.50, z_rew)
        t_ai_b = draw_ln(np.full(n_req, 1.0), 0.20, z_ai)
        t_ai_c = draw_ln(np.full(n_req, 1.5), 0.20, z_ai)
        t_val_b = draw_ln(T_VAL_B_MEAN[tiers], 0.20, z_val)
        t_val_c = draw_ln(T_VAL_C_MEAN[tiers], 0.20, z_val)
        t_ret_d2 = draw_ln(0.85 * T_MAN_MEAN[tiers], 0.45, z_man)

        fail_b = u_fail < PF_B_MEAN[tiers]
        fail_c = u_fail < PF_C_MEAN[tiers]

        # Build (ai_lat, s_times) for each policy
        cfg = {
            'A': (np.zeros(n_req), t_man),
            'B': (t_ai_b, t_val_b + np.where(fail_b, t_rew, 0.0)),
            'C': (t_ai_c, t_val_c + np.where(fail_c, t_rew, 0.0)),
            'D2': (
                np.where(tiers == 0, t_ai_b, np.where(tiers == 1, t_ai_c, 0.0)),
                np.where(
                    tiers == 0, t_val_b + np.where(fail_b, t_rew, 0.0),
                    np.where(tiers == 1, t_val_c + np.where(fail_c, t_rew, 0.0), t_ret_d2)
                )
            )
        }

        for pol, (ai_lat, s_times) in cfg.items():
            arr_q = arrs + ai_lat
            order = np.argsort(arr_q, kind='mergesort')
            server_free = np.zeros(2)
            start_times = np.zeros(n_req)
            for idx in order:
                aq = arr_q[idx]
                srv = np.argmin(server_free)
                st = max(aq, server_free[srv])
                start_times[idx] = st
                server_free[srv] = st + s_times[idx]

            # Queue length L_q(t) = count of requests with arr_q <= t < start_s
            aq_sorted = np.sort(arr_q)
            st_sorted = np.sort(start_times)
            arr_cnt = np.searchsorted(aq_sorted, grid_t, side='right')
            dep_cnt = np.searchsorted(st_sorted, grid_t, side='right')
            qlen_by_pol[pol][r - 1, :] = np.maximum(0, arr_cnt - dep_cnt)

    # Plot Backlog Time Series
    t_hours = grid_t / 60.0
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=300)

    ax.axvspan(0, 160, color='#fde8e8', alpha=0.7, label='Seasonal Peak Windows (320h total)')
    ax.axvspan(1000, 1160, color='#fde8e8', alpha=0.7)

    styles = [
        ('B', '#d7191c', '-', 'Scenario B: Uniform Vanilla AI (pos. covariance)'),
        ('A', '#404040', '--', 'Scenario A: Manual Multi-Class Baseline'),
        ('D2', '#2b83ba', '-', 'Scenario D2: Selective Cascade Triage'),
        ('C', '#1a9641', '-', 'Scenario C: Uniform Compound AI'),
    ]
    for pol, color, ls, lbl in styles:
        mat = qlen_by_pol[pol]
        mean_q = np.mean(mat, axis=0)
        p25 = np.percentile(mat, 25, axis=0)
        p75 = np.percentile(mat, 75, axis=0)
        ax.plot(t_hours, mean_q, color=color, linestyle=ls, linewidth=1.9, label=lbl)
        ax.fill_between(t_hours, p25, p75, color=color, alpha=0.14)

    ax.set_title('Transient Queue Backlog Accumulation and Off-Peak Drainage Across the Academic Year', fontsize=11.5, fontweight='bold', pad=10)
    ax.set_xlabel('Operational Working Hours (t, 0–2,000 h)', fontsize=10)
    ax.set_ylabel('Requests Waiting in Queue, Lq(t)', fontsize=10)
    ax.set_xlim(0, 2000)
    ax.set_ylim(bottom=0)
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.legend(loc='upper right', fontsize=8.8, framealpha=0.95)

    # Summary stats printout
    print('=== BACKLOG TIME-SERIES SUMMARY (100 REPS, MULTICLASS) ===')
    for pol in ['A', 'B', 'D2', 'C']:
        peak_max = np.max(np.mean(qlen_by_pol[pol], axis=0))
        rep_max = np.mean(np.max(qlen_by_pol[pol], axis=1))
        end_mean = np.mean(qlen_by_pol[pol][:, -1])
        print(f'  {pol}: max mean Lq(t) = {peak_max:.1f}, mean per-rep max Lq = {rep_max:.1f}, end-of-year Lq(2000h) = {end_mean:.2f}')

    out_png = os.path.join(OUT_DIR, 'backlog_timeseries.png')
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()
    print(f'Saved {out_png}')


def run_beta_concentration_check(reps=100):
    print('\n=== BETA CONCENTRATION ROBUSTNESS CHECK (100 REPS, HOMOGENEOUS B & C) ===')
    for mult_label, factor in [('1x (Baseline prior)', 1.0), ('0.5x (2x prior variance)', 0.5), ('0.25x (4x prior variance)', 0.25)]:
        for scen, a0, b0, t_val, t_ai_m in [
            ('B', 113.7, 157.1, 5.0, 1.0),
            ('C', 15.3, 367.7, 3.0, 1.5),
        ]:
            a, b = a0 * factor, b0 * factor
            waits, upeaks, slas, hours = [], [], [], []
            breaches = 0
            n_comps = 0
            for r in range(1, reps + 1):
                arrs, _ = generate_exact_nhpp_arrivals(10000 + r, scale_factor=1.0)
                n_req = len(arrs)
                pf = np.random.default_rng(70000 + r).beta(a, b)
                mu_ai, sig_ai = lognorm_params(t_ai_m, 0.20)
                mu_v, sig_v = lognorm_params(t_val, 0.20)
                mu_r, sig_r = lognorm_params(45.0, 0.50)

                ai_lat = np.random.default_rng(20000 + r).lognormal(mu_ai, sig_ai, n_req)
                v_t = np.random.default_rng(30000 + r).lognormal(mu_v, sig_v, n_req)
                fails = np.random.default_rng(40000 + r).random(n_req) < pf
                r_t = np.random.default_rng(50000 + r).lognormal(mu_r, sig_r, n_req)
                s_t = v_t + np.where(fails, r_t, 0.0)

                res = simulate_fcfs_queue(arrs, ai_lat, s_t, m_staff=2)
                waits.append(res['wait_comp'])
                upeaks.append(res['u_peak'])
                slas.append(res['sla_24h_viol_pct'])
                hours.append(res['hours_within_T'])
                n_comps += res['n_comp']
                breaches += int(round(res['sla_24h_viol_pct'] / 100.0 * res['n_comp']))

            def ci(x):
                m = np.mean(x)
                hw = T_CRIT_99 * np.std(x, ddof=1) / np.sqrt(len(x))
                return m, hw

            wm, whw = ci(waits)
            um, uhw = ci(upeaks)
            hm, hhw = ci(hours)
            print(f'  Scen {scen} [{mult_label}, Beta({a:.2f},{b:.2f})]: '
                  f'Upeak={um:.2f}±{uhw:.2f}%, W={wm:.2f}±{whw:.2f}m, '
                  f'Hours={hm:.1f}±{hhw:.1f}h, SLA>8h breaches={breaches}/{n_comps}')


if __name__ == '__main__':
    run_backlog_timeseries()
    run_beta_concentration_check()
