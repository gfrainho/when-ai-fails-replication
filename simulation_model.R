# ==============================================================================
# COPPEAD/UFRJ Administrative Automation Simulation Model (Discrete Event Simulation)
# Master Thesis - Gustavo Finotti Rainho (COPPEAD/UFRJ)
# ==============================================================================
# This script executes the multi-replication Discrete Event Simulation (DES) in R
# using the 'simmer' package across 100 independent academic years (R = 100).
#
# METHODOLOGICAL & AUDIT ALIGNMENTS:
# 1. Time Unit & Horizon: T = 120,000 minutes (250 working days * 8h * 60m).
# 2. Exact Piecewise-Homogeneous Poisson Generator (NHPP):
#    Generates independent homogeneous Poisson arrivals separately within each of
#    the four seasonal regime sub-intervals so rate changes take effect at exact
#    boundary timestamps without cross-boundary interval overshoot:
#      - Sub-interval 1 [0, 9600):      Peak 1 (lambda = 6.25/h, interval = 9.60 min)
#      - Sub-interval 2 [9600, 60000):  Off-Peak 1 (lambda = 3000/1680/h, interval = 33.60 min)
#      - Sub-interval 3 [60000, 69600): Peak 2 (lambda = 6.25/h, interval = 9.60 min)
#      - Sub-interval 4 [69600, 120000):Off-Peak 2 (lambda = 3000/1680/h, interval = 33.60 min)
# 3. Exact Lognormal Moment Parametrization:
#    Computes sigma = sqrt(log(1 + CV^2)) and mu = log(mean) - 0.5 * sigma^2
#    directly from nominal means and coefficients of variation (2-decimal values
#    reported in manuscript tables are rounded displays of these exact formulas).
# 4. Pre-Generated 7-Stream Common Random Numbers (CRN):
#    Pre-generates per-request vectors for all stochastic components across
#    both the homogeneous baseline (Table 6) and the multi-class extension (Table 7).
# 5. End-of-Horizon Completeness & Resource Integration Audit:
#    Tracks both completed arrivals (ongoing = FALSE) and arrivals still in the
#    system at T (ongoing = TRUE), closes the final open resource busy interval
#    up to T = 120,000 min, and prices API inference across all generated requests.
# ==============================================================================

library(simmer)
library(dplyr)
library(ggplot2)
library(tidyr)

# ------------------------------------------------------------------------------
# 1. PARAMETERS DEFINITION (Aligned with Chapter 3, Table 4, Table 5 & Appendix A)
# ------------------------------------------------------------------------------

ACTIVE_STUDENTS <- 500
REQ_PER_STUDENT <- 10.0
ANNUAL_REQUESTS <- ACTIVE_STUDENTS * REQ_PER_STUDENT # E[N(T)] = 5,000.0 requests/year

ACADEMIC_YEAR_DAYS <- 250
SIM_TIME_MINUTES <- ACADEMIC_YEAR_DAYS * 8 * 60      # 120,000 minutes (2,000 hours)
PEAK_WINDOW_MINUTES <- 2 * 9600                      # 19,200 minutes (320 peak hours)

PEAK_ARRIVAL_INTERVAL <- 60.0 / 6.25                 # Exact 9.60 minutes
NON_PEAK_ARRIVAL_INTERVAL <- (1680.0 * 60.0) / 3000.0 # Exact 33.60 minutes (3000/1680 = 1.7857 req/h)

STAFF_COUNT <- 2
HUMAN_WAGE_HOURLY <- 60.00
HUMAN_WAGE_MINUTELY <- HUMAN_WAGE_HOURLY / 60.0
THETA_MID <- 0.75

# Exact lognormal parameter functions from nominal mean (m) and CV = SD / m
lnorm_sig <- function(cv) sqrt(log(1.0 + cv^2))
lnorm_mu  <- function(m, cv) log(m) - 0.5 * log(1.0 + cv^2)

human_meanlog  <- lnorm_mu(30.0, 0.50); human_sdlog  <- lnorm_sig(0.50) # ~3.2958, 0.4724
rework_meanlog <- lnorm_mu(45.0, 0.50); rework_sdlog <- lnorm_sig(0.50) # ~3.7013, 0.4724
ai_b_meanlog   <- lnorm_mu(1.0,  0.20); ai_b_sdlog   <- lnorm_sig(0.20) # ~-0.0196, 0.1980
ai_c_meanlog   <- lnorm_mu(1.5,  0.20); ai_c_sdlog   <- lnorm_sig(0.20) # ~0.3859, 0.1980
val_b_meanlog  <- lnorm_mu(5.0,  0.20); val_b_sdlog  <- lnorm_sig(0.20) # ~1.5898, 0.1980
val_c_meanlog  <- lnorm_mu(3.0,  0.20); val_c_sdlog  <- lnorm_sig(0.20) # ~1.0790, 0.1980

ALPHA_B <- 113.7; BETA_B <- 157.1
ALPHA_C <- 15.3;  BETA_C <- 367.7

L_LIFECYCLE <- 5
C_MAINT_RATE <- 0.15
M_TCO <- 2.5

C_FIXED_B <- 18000.0
TOKEN_COST_B <- 0.06
TOKEN_COST_C <- 0.09

PERT_A <- 180000.0; PERT_B <- 220000.0; PERT_C <- 300000.0
PERT_ALPHA1 <- 1.0 + 4.0 * (PERT_B - PERT_A) / (PERT_C - PERT_A) # 7/3 = 2.3333
PERT_ALPHA2 <- 1.0 + 4.0 * (PERT_C - PERT_B) / (PERT_C - PERT_A) # 11/3 = 3.6667

# Helper: Exact Piecewise-Homogeneous NHPP Generator across the 4 seasonal windows
generate_nhpp_schedule <- function(rep_idx, scale_factor = 1.0) {
  set.seed(10000 + rep_idx) # Stream 1: Arrival Schedule
  bounds_start <- c(0.0, 9600.0, 60000.0, 69600.0)
  bounds_end   <- c(9600.0, 60000.0, 69600.0, 120000.0)
  intervals    <- c(PEAK_ARRIVAL_INTERVAL, NON_PEAK_ARRIVAL_INTERVAL,
                    PEAK_ARRIVAL_INTERVAL, NON_PEAK_ARRIVAL_INTERVAL) / scale_factor
  arr_times <- numeric(0)
  for (w in 1:4) {
    t_curr <- bounds_start[w]
    int_w  <- intervals[w]
    while (TRUE) {
      t_curr <- t_curr + rexp(1, rate = 1.0 / int_w)
      if (t_curr >= bounds_end[w]) break
      arr_times <- c(arr_times, t_curr)
    }
  }
  return(arr_times)
}

# Helper: Integrate resource busy time up to SIM_TIME_MINUTES (closing final interval)
compute_resource_busy <- function(resources_df, sim_horizon = SIM_TIME_MINUTES) {
  if (nrow(resources_df) == 0) return(list(total_min = 0.0, peak_min = 0.0))
  last_row <- resources_df[nrow(resources_df), ]
  if (last_row$time < sim_horizon) {
    tail_row <- last_row
    tail_row$time <- sim_horizon
    resources_df <- bind_rows(resources_df, tail_row)
  }
  resource_intervals <- resources_df %>%
    mutate(
      t_start = lag(time, default = 0.0),
      t_end = pmin(time, sim_horizon),
      duration = pmax(0.0, t_end - t_start),
      prev_server = lag(server, default = 0)
    )
  total_min <- sum(resource_intervals$prev_server * resource_intervals$duration)
  peak1_ov  <- pmax(0.0, pmin(resource_intervals$t_end, 9600.0) - pmax(resource_intervals$t_start, 0.0))
  peak2_ov  <- pmax(0.0, pmin(resource_intervals$t_end, 69600.0) - pmax(resource_intervals$t_start, 60000.0))
  peak_min  <- sum(resource_intervals$prev_server * (peak1_ov + peak2_ov))
  return(list(total_min = total_min, peak_min = peak_min))
}

# ------------------------------------------------------------------------------
# 2. REPLICATION RUNNER FUNCTION (7-STREAM CRN SYNCHRONIZED)
# ------------------------------------------------------------------------------

run_replications <- function(scenario_id, reps = 100, scale_factor = 1.0, staff_pool = STAFF_COUNT) {
  rep_data <- list()
  
  for (i in 1:reps) {
    arr_times <- generate_nhpp_schedule(i, scale_factor = scale_factor)
    n_req <- length(arr_times)
    interarrivals <- c(arr_times[1], diff(arr_times), -1)
    
    # Stream 7: Replication-level Beta p_f and Beta-PERT C_fixed
    set.seed(70000 + i)
    u_pf_b <- rbeta(1, ALPHA_B, BETA_B)
    u_pf_c <- rbeta(1, ALPHA_C, BETA_C)
    u_cfixed_c <- PERT_A + (PERT_C - PERT_A) * rbeta(1, PERT_ALPHA1, PERT_ALPHA2)
    
    if (scenario_id == "A") {
      failure_rate_rep <- 0.0; c_fixed_rep <- 0.0; token_cost_rep <- 0.0
    } else if (scenario_id == "B") {
      failure_rate_rep <- u_pf_b; c_fixed_rep <- C_FIXED_B; token_cost_rep <- TOKEN_COST_B
    } else {
      failure_rate_rep <- u_pf_c; c_fixed_rep <- u_cfixed_c; token_cost_rep <- TOKEN_COST_C
    }
    
    # Streams 2-6: Pre-generated per-request draws
    set.seed(20000 + i); z_ai  <- rnorm(n_req)
    stream_ai_b <- exp(ai_b_meanlog + ai_b_sdlog * z_ai)
    stream_ai_c <- exp(ai_c_meanlog + ai_c_sdlog * z_ai)
    
    set.seed(30000 + i); z_val <- rnorm(n_req)
    stream_val_b <- exp(val_b_meanlog + val_b_sdlog * z_val)
    stream_val_c <- exp(val_c_meanlog + val_c_sdlog * z_val)
    
    set.seed(40000 + i); stream_u_fail <- runif(n_req)
    set.seed(50000 + i); stream_rework <- rlnorm(n_req, meanlog = rework_meanlog, sdlog = rework_sdlog)
    set.seed(60000 + i); stream_manual <- rlnorm(n_req, meanlog = human_meanlog, sdlog = human_sdlog)
    
    if (scenario_id == "A") {
      s_eff_vec <- stream_manual
    } else if (scenario_id == "B") {
      s_eff_vec <- stream_val_b + ifelse(stream_u_fail < failure_rate_rep, stream_rework, 0.0)
    } else {
      s_eff_vec <- stream_val_c + ifelse(stream_u_fail < failure_rate_rep, stream_rework, 0.0)
    }
    
    env <- simmer("Secretariat Sim")
    idx_arr <- 0; idx_entity <- 0
    
    if (scenario_id == "A") {
      traj <- trajectory("manual_verification") %>%
        set_attribute("req_id", function() { idx_entity <<- idx_entity + 1; idx_entity }) %>%
        seize("secretariat_staff", 1) %>%
        timeout(function() s_eff_vec[get_attribute(env, "req_id")]) %>%
        release("secretariat_staff", 1)
    } else if (scenario_id == "B") {
      traj <- trajectory("vanilla_hybrid") %>%
        set_attribute("req_id", function() { idx_entity <<- idx_entity + 1; idx_entity }) %>%
        timeout(function() stream_ai_b[get_attribute(env, "req_id")]) %>%
        seize("secretariat_staff", 1) %>%
        timeout(function() s_eff_vec[get_attribute(env, "req_id")]) %>%
        release("secretariat_staff", 1)
    } else {
      traj <- trajectory("compound_hybrid") %>%
        set_attribute("req_id", function() { idx_entity <<- idx_entity + 1; idx_entity }) %>%
        timeout(function() stream_ai_c[get_attribute(env, "req_id")]) %>%
        seize("secretariat_staff", 1) %>%
        timeout(function() s_eff_vec[get_attribute(env, "req_id")]) %>%
        release("secretariat_staff", 1)
    }
    
    env %>%
      add_resource("secretariat_staff", staff_pool) %>%
      add_generator("request", traj, function() {
        idx_arr <<- idx_arr + 1
        interarrivals[idx_arr]
      }) %>%
      run(until = SIM_TIME_MINUTES)
    
    arrivals_comp <- get_mon_arrivals(env, ongoing = FALSE)
    arrivals_all  <- get_mon_arrivals(env, ongoing = TRUE)
    resources     <- get_mon_resources(env)
    
    n_comp    <- nrow(arrivals_comp)
    n_ongoing <- nrow(arrivals_all) - n_comp
    
    cycle_times_min <- arrivals_comp$end_time - arrivals_comp$start_time
    avg_cycle_time  <- mean(cycle_times_min)
    p95_cycle_time  <- as.numeric(quantile(cycle_times_min, 0.95))
    sla_viol_pct    <- mean(cycle_times_min > 480.0) * 100.0
    
    wait_times_min <- arrivals_comp$end_time - arrivals_comp$start_time - arrivals_comp$activity_time
    avg_wait_time  <- mean(wait_times_min)
    
    busy_stats <- compute_resource_busy(resources, SIM_TIME_MINUTES)
    total_human_minutes <- busy_stats$total_min
    peak_human_minutes  <- busy_stats$peak_min
    
    utilization      <- total_human_minutes / (SIM_TIME_MINUTES * staff_pool)
    peak_utilization <- peak_human_minutes / (PEAK_WINDOW_MINUTES * staff_pool)
    
    total_human_hours <- total_human_minutes / 60.0
    labor_cost        <- total_human_minutes * HUMAN_WAGE_MINUTELY
    rhbb_pct          <- (1.0 - (total_human_hours / (2500.0 * scale_factor))) * 100.0
    eff_rhbb_pct      <- rhbb_pct * THETA_MID
    
    if (scenario_id == "A") {
      fixed_cost_annual <- 0.0; maint_cost <- 0.0; api_cost <- 0.0
    } else {
      fixed_cost_annual <- c_fixed_rep / L_LIFECYCLE
      maint_cost        <- c_fixed_rep * C_MAINT_RATE
      # Charge API inference across all generated requests n_req
      api_cost          <- n_req * token_cost_rep * M_TCO
    }
    
    tco_cash <- fixed_cost_annual + maint_cost + api_cost
    total_tco <- tco_cash + labor_cost
    cpr_cash <- tco_cash / n_comp
    cpr      <- total_tco / n_comp
    
    rep_data[[i]] <- data.frame(
      Scenario = ifelse(scenario_id == "A", "Scenario A (Manual)", 
                 ifelse(scenario_id == "B", "Scenario B (Vanilla AI)", "Scenario C (Compound AI)")),
      Replication = i,
      Stochastic_Error_Rate = failure_rate_rep,
      Stochastic_Fixed_Cost_BRL = c_fixed_rep,
      Generated_Requests = n_req,
      Completed_Requests = n_comp,
      Ongoing_At_Horizon = n_ongoing,
      Ongoing_Pct = (n_ongoing / n_req) * 100.0,
      Effective_ES_Min = mean(s_eff_vec),
      Avg_Cycle_Time_Min = avg_cycle_time,
      P95_Cycle_Time_Min = p95_cycle_time,
      SLA_24h_Viol_Pct = sla_viol_pct,
      Avg_Wait_Time_Min = avg_wait_time,
      Human_Hours_Spent = total_human_hours,
      RHBB_Pct = rhbb_pct,
      Effective_RHBB_Pct = eff_rhbb_pct,
      Staff_Utilization_Pct = utilization * 100.0,
      Peak_Utilization_Pct = peak_utilization * 100.0,
      Amortized_Dev_BRL = fixed_cost_annual,
      Maintenance_BRL = maint_cost,
      API_Cost_BRL = api_cost,
      TCO_Cash_BRL = tco_cash,
      Labor_Cost_BRL = labor_cost,
      Total_TCO_BRL = total_tco,
      CPR_Cash_BRL = cpr_cash,
      CPR_BRL = cpr
    )
  }
  return(bind_rows(rep_data))
}

# ------------------------------------------------------------------------------
# 3. RUN ALL HOMOGENEOUS SCENARIOS (100 REPLICATIONS) & COMPUTE 95% CIs (TABLE 6)
# ------------------------------------------------------------------------------

REPS_COUNT <- 100
T_CRIT <- qt(0.975, df = REPS_COUNT - 1)

results_a <- run_replications("A", reps = REPS_COUNT)
results_b <- run_replications("B", reps = REPS_COUNT)
results_c <- run_replications("C", reps = REPS_COUNT)
all_reps_results <- bind_rows(results_a, results_b, results_c)

summary_stats <- all_reps_results %>%
  group_by(Scenario) %>%
  summarise(
    Mean_Generated = mean(Generated_Requests),
    Mean_Completed = mean(Completed_Requests),
    Mean_Ongoing_Pct = mean(Ongoing_Pct),
    Mean_ES_Min = mean(Effective_ES_Min),
    CI95_ES_Min = T_CRIT * sd(Effective_ES_Min) / sqrt(n()),
    Mean_Wait_Min = mean(Avg_Wait_Time_Min),
    CI95_Wait_Min = T_CRIT * sd(Avg_Wait_Time_Min) / sqrt(n()),
    Mean_Peak_Util_Pct = mean(Peak_Utilization_Pct),
    CI95_Peak_Util_Pct = T_CRIT * sd(Peak_Utilization_Pct) / sqrt(n()),
    Mean_Hours = mean(Human_Hours_Spent),
    CI95_Hours = T_CRIT * sd(Human_Hours_Spent) / sqrt(n()),
    Mean_RHBB_Pct = mean(RHBB_Pct),
    CI95_RHBB_Pct = T_CRIT * sd(RHBB_Pct) / sqrt(n()),
    Mean_SLA_Viol_Pct = mean(SLA_24h_Viol_Pct),
    CI95_SLA_Viol_Pct = T_CRIT * sd(SLA_24h_Viol_Pct) / sqrt(n())
  )

print("=== TABLE 6: HOMOGENEOUS BASELINE SUMMARY WITH 95% CIs (100 REPS) ===")
print(summary_stats)

# Full-Institute Scaling Check (S = 1,000, N = 10,000, M = 5 servers)
res_a5 <- run_replications("A", reps = REPS_COUNT, scale_factor = 2.0, staff_pool = 5)
res_b5 <- run_replications("B", reps = REPS_COUNT, scale_factor = 2.0, staff_pool = 5)
res_c5 <- run_replications("C", reps = REPS_COUNT, scale_factor = 2.0, staff_pool = 5)

# ------------------------------------------------------------------------------
# 4. STOCHASTIC BREAKEVEN ANALYSIS ACROSS THETA IN {1.00, 0.80, 0.70}
# ------------------------------------------------------------------------------
fc_fixed_C <- results_c$Stochastic_Fixed_Cost_BRL * (1/5 + 0.15)
fc_fixed_B <- 18000.0 * (1/5 + 0.15)

breakeven_reps <- data.frame(
  Replication = 1:REPS_COUNT,
  N_star_CA_100 = fc_fixed_C / (1.00 * (results_a$Effective_ES_Min - results_c$Effective_ES_Min) - 0.225),
  N_star_CB_100 = (fc_fixed_C - fc_fixed_B) / (1.00 * (results_b$Effective_ES_Min - results_c$Effective_ES_Min) - 0.075),
  N_star_CA_080 = fc_fixed_C / (0.80 * (results_a$Effective_ES_Min - results_c$Effective_ES_Min) - 0.225),
  N_star_CB_080 = (fc_fixed_C - fc_fixed_B) / (0.80 * (results_b$Effective_ES_Min - results_c$Effective_ES_Min) - 0.075),
  N_star_CA_070 = fc_fixed_C / (0.70 * (results_a$Effective_ES_Min - results_c$Effective_ES_Min) - 0.225),
  N_star_CB_070 = (fc_fixed_C - fc_fixed_B) / (0.70 * (results_b$Effective_ES_Min - results_c$Effective_ES_Min) - 0.075)
)

# ------------------------------------------------------------------------------
# 5. MULTI-CLASS TASK HETEROGENEITY (K = 3 TIERS) & SELECTIVE ROUTING (TABLE 7)
# ------------------------------------------------------------------------------
W_TIERS       <- c(0.50, 0.35, 0.15)
T_MAN_TIERS   <- c(15.0, 35.0, 205.0 / 3.0)
T_REW_TIERS   <- c(20.0, 55.0, 105.0)
T_VAL_B_TIERS <- c(3.0, 5.5, 10.5)
T_VAL_C_TIERS <- c(1.8, 3.3, 6.3)
PF_B_TIERS    <- c(0.10, 0.68, 0.88)
PF_C_TIERS    <- c(0.02, 0.05, 0.25 / 3.0)

run_multiclass_replications <- function(policy_id, reps = 100) {
  mc_rep_data <- list()
  for (i in 1:reps) {
    arr_times <- generate_nhpp_schedule(i, scale_factor = 1.0)
    n_req <- length(arr_times)
    interarrivals <- c(arr_times[1], diff(arr_times), -1)
    
    # Synchronized per-request draws across all 7 multi-class policies
    set.seed(15000 + i); req_tiers <- sample(1:3, size = n_req, replace = TRUE, prob = W_TIERS)
    set.seed(20000 + i); z_ai  <- rnorm(n_req)
    set.seed(30000 + i); z_val <- rnorm(n_req)
    set.seed(40000 + i); u_fail_mc <- runif(n_req)
    set.seed(50000 + i); z_rew <- rnorm(n_req)
    set.seed(60000 + i); z_man <- rnorm(n_req)
    
    ai_b_vec <- exp(ai_b_meanlog + ai_b_sdlog * z_ai)
    ai_c_vec <- exp(ai_c_meanlog + ai_c_sdlog * z_ai)
    
    s_durations  <- numeric(n_req)
    ai_latencies <- numeric(n_req)
    
    for (j in 1:n_req) {
      k <- req_tiers[j]
      t_man_j    <- exp(lnorm_mu(T_MAN_TIERS[k], 0.50) + lnorm_sig(0.50) * z_man[j])
      t_man_d2_j <- exp(lnorm_mu(T_MAN_TIERS[k] * 0.85, 0.45) + lnorm_sig(0.45) * z_man[j])
      t_rew_j    <- exp(lnorm_mu(T_REW_TIERS[k], 0.50) + lnorm_sig(0.50) * z_rew[j])
      t_vb_j     <- exp(lnorm_mu(T_VAL_B_TIERS[k], 0.20) + lnorm_sig(0.20) * z_val[j])
      t_vc_j     <- exp(lnorm_mu(T_VAL_C_TIERS[k], 0.20) + lnorm_sig(0.20) * z_val[j])
      
      if (policy_id == "A_Manual") {
        s_durations[j] <- t_man_j
      } else if (policy_id == "B0_ZeroCov_Counterfactual") {
        ai_latencies[j] <- ai_b_vec[j]
        s_durations[j]  <- t_vb_j + ifelse(u_fail_mc[j] < 0.42, t_rew_j, 0.0)
      } else if (policy_id == "B_PosCov_Vanilla") {
        ai_latencies[j] <- ai_b_vec[j]
        s_durations[j]  <- t_vb_j + ifelse(u_fail_mc[j] < PF_B_TIERS[k], t_rew_j, 0.0)
      } else if (policy_id == "D1_Selective_LowCost") {
        if (k == 1) {
          ai_latencies[j] <- ai_b_vec[j]
          s_durations[j]  <- t_vb_j + ifelse(u_fail_mc[j] < PF_B_TIERS[1], t_rew_j, 0.0)
        } else {
          s_durations[j]  <- t_man_j
        }
      } else if (policy_id == "D2_Smart_Triage_Cascade") {
        if (k == 1) {
          ai_latencies[j] <- ai_b_vec[j]
          s_durations[j]  <- t_vb_j + ifelse(u_fail_mc[j] < PF_B_TIERS[1], t_rew_j, 0.0)
        } else if (k == 2) {
          ai_latencies[j] <- ai_c_vec[j]
          s_durations[j]  <- t_vc_j + ifelse(u_fail_mc[j] < PF_C_TIERS[2], t_rew_j, 0.0)
        } else {
          s_durations[j]  <- t_man_d2_j
        }
      } else if (policy_id == "D2_NoBonus_Ablation") {
        if (k == 1) {
          ai_latencies[j] <- ai_b_vec[j]
          s_durations[j]  <- t_vb_j + ifelse(u_fail_mc[j] < PF_B_TIERS[1], t_rew_j, 0.0)
        } else if (k == 2) {
          ai_latencies[j] <- ai_c_vec[j]
          s_durations[j]  <- t_vc_j + ifelse(u_fail_mc[j] < PF_C_TIERS[2], t_rew_j, 0.0)
        } else {
          s_durations[j]  <- t_man_j
        }
      } else if (policy_id == "C_PosCov_Compound") {
        ai_latencies[j] <- ai_c_vec[j]
        s_durations[j]  <- t_vc_j + ifelse(u_fail_mc[j] < PF_C_TIERS[k], t_rew_j, 0.0)
      }
    }
    
    env <- simmer("MultiClass Secretariat Sim")
    idx_arr <- 0; idx_ent <- 0
    traj_mc <- trajectory("multiclass_flow") %>%
      set_attribute("req_id", function() { idx_ent <<- idx_ent + 1; idx_ent }) %>%
      timeout(function() ai_latencies[get_attribute(env, "req_id")]) %>%
      seize("secretariat_staff", 1) %>%
      timeout(function() s_durations[get_attribute(env, "req_id")]) %>%
      release("secretariat_staff", 1)
    
    env %>%
      add_resource("secretariat_staff", STAFF_COUNT) %>%
      add_generator("request", traj_mc, function() {
        idx_arr <<- idx_arr + 1
        interarrivals[idx_arr]
      }) %>%
      run(until = SIM_TIME_MINUTES)
    
    arrivals_comp <- get_mon_arrivals(env, ongoing = FALSE)
    resources     <- get_mon_resources(env)
    wait_times_min <- arrivals_comp$end_time - arrivals_comp$start_time - arrivals_comp$activity_time
    busy_stats <- compute_resource_busy(resources, SIM_TIME_MINUTES)
    
    mc_rep_data[[i]] <- data.frame(
      Policy = policy_id,
      Replication = i,
      Effective_ES_Min = mean(s_durations),
      Peak_Utilization_Pct = (busy_stats$peak_min / (PEAK_WINDOW_MINUTES * STAFF_COUNT)) * 100.0,
      Avg_Wait_Time_Min = mean(wait_times_min),
      Human_Hours_Spent = busy_stats$total_min / 60.0,
      RHBB_Pct = (1.0 - ((busy_stats$total_min / 60.0) / 2500.0)) * 100.0
    )
  }
  return(bind_rows(mc_rep_data))
}

mc_policies <- c("A_Manual", "B0_ZeroCov_Counterfactual", "B_PosCov_Vanilla",
                 "D1_Selective_LowCost", "D2_Smart_Triage_Cascade",
                 "D2_NoBonus_Ablation", "C_PosCov_Compound")
mc_all_results <- bind_rows(lapply(mc_policies, run_multiclass_replications, reps = REPS_COUNT))
mc_summary <- mc_all_results %>%
  group_by(Policy) %>%
  summarise(
    Mean_Effective_ES_Min = mean(Effective_ES_Min),
    CI95_ES_Min = T_CRIT * sd(Effective_ES_Min) / sqrt(n()),
    Mean_Peak_Util_Pct = mean(Peak_Utilization_Pct),
    CI95_Peak_Util_Pct = T_CRIT * sd(Peak_Utilization_Pct) / sqrt(n()),
    Mean_Wait_Time_Min = mean(Avg_Wait_Time_Min),
    CI95_Wait_Time_Min = T_CRIT * sd(Avg_Wait_Time_Min) / sqrt(n()),
    Mean_Human_Hours = mean(Human_Hours_Spent),
    CI95_Human_Hours = T_CRIT * sd(Human_Hours_Spent) / sqrt(n()),
    Mean_RHBB_Pct = mean(RHBB_Pct)
  )
print("=== TABLE 7: MULTI-CLASS & SELECTIVE ROUTING SUMMARY (100 REPS) ===")
print(mc_summary)