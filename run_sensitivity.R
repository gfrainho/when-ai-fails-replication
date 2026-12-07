# ==============================================================================
# Global Sensitivity Analysis & Queuing Theory Validation Script
# Master Thesis - Gustavo Finotti Rainho (COPPEAD/UFRJ)
# ==============================================================================
# Generates two faceted/comparative panels:
#   Panel 1: T_val = 5.0 min (Vanilla AI parameterization, showing true Point B)
#   Panel 2: T_val = 3.0 min (Compound AI parameterization, showing true Point C)
#
# AUDIT ALIGNMENTS:
# 1. Draws both analytical contours:
#    - Solid Black Line: Peak Queue Overload Frontier (rho_peak = 1.0)
#    - Dashed Black Line: Managerial SLA-Risk Guardrail (rho_peak = 0.85)
# 2. Uses exact moment parameterization:
#    sigma_rew = sqrt(log(1 + 0.5^2)), mu_rew = log(T_rework) - 0.5*sigma^2
#    sigma_val = sqrt(log(1 + 0.2^2)), mu_val = log(T_val) - 0.5*sigma^2
# 3. Explicitly closes final server busy interval up to SIM_TIME_PEAK (9600 min).
# 4. Scenario A validation uses exact manual baseline parameters (T_man = 30 min, CV = 0.50).
# ==============================================================================

library(simmer)
library(dplyr)
library(ggplot2)
library(tidyr)

set.seed(123)

STAFF_COUNT <- 2
PEAK_ARRIVAL_INTERVAL <- 9.6 # minutes (lambda_peak = 6.25/h)
SIM_TIME_PEAK <- 9600        # 20 days peak period in minutes
REPS <- 5

p_f_range <- seq(0.0, 0.8, by = 0.04)      # AI failure rate (0% to 80%)
T_rework_range <- seq(10, 90, by = 4)      # Rework time in minutes (10 to 90 min)

# Grid covering both T_val regimes: 5.0 min (Vanilla) and 3.0 min (Compound)
grid <- expand.grid(p_f = p_f_range, T_rework = T_rework_range, T_val = c(5.0, 3.0))

lnorm_sig <- function(cv) sqrt(log(1.0 + cv^2))
lnorm_mu  <- function(m, cv) log(m) - 0.5 * log(1.0 + cv^2)

run_point <- function(p_f, T_rework, T_val, staff_m = STAFF_COUNT, arr_interval = PEAK_ARRIVAL_INTERVAL, cv_man = 0.50) {
  utilizations <- c()
  sig_v <- lnorm_sig(0.20)
  mu_v  <- lnorm_mu(T_val, 0.20)
  
  sig_r <- lnorm_sig(0.50)
  
  for (r in 1:REPS) {
    env <- simmer("Sensitivity Sim")
    
    traj <- trajectory() %>%
      seize("staff", 1) %>%
      timeout(function() {
        if (T_val == 30.0 && p_f == 0.0) {
          # Scenario A manual baseline check with CV = 0.50
          rlnorm(1, meanlog = lnorm_mu(30.0, cv_man), sdlog = lnorm_sig(cv_man))
        } else {
          rlnorm(1, meanlog = mu_v, sdlog = sig_v)
        }
      }) %>%
      branch(
        function() ifelse(runif(1) < p_f, 1, 2),
        continue = c(TRUE, TRUE),
        trajectory() %>% timeout(function() {
          if (T_rework > 0) rlnorm(1, meanlog = lnorm_mu(T_rework, 0.50), sdlog = sig_r) else 0.0
        }),
        trajectory() %>% timeout(0)
      ) %>%
      release("staff", 1)
    
    env %>%
      add_resource("staff", staff_m) %>%
      add_generator("req", traj, function() rexp(1, rate = 1.0 / arr_interval)) %>%
      run(until = SIM_TIME_PEAK)
    
    resources <- get_mon_resources(env)
    if (nrow(resources) > 0) {
      last_r <- resources[nrow(resources), ]
      if (last_r$time < SIM_TIME_PEAK) {
        tail_r <- last_r
        tail_r$time <- SIM_TIME_PEAK
        resources <- bind_rows(resources, tail_r)
      }
      resource_intervals <- resources %>%
        mutate(
          t_start = lag(time, default = 0.0),
          t_end = pmin(time, SIM_TIME_PEAK),
          duration = pmax(0.0, t_end - t_start),
          prev_server = lag(server, default = 0)
        )
      total_human_minutes <- sum(resource_intervals$prev_server * resource_intervals$duration)
      utilization <- total_human_minutes / (SIM_TIME_PEAK * staff_m)
    } else {
      utilization <- 0.0
    }
    utilizations <- c(utilizations, utilization)
  }
  return(mean(utilizations))
}

panel_levels <- c(
  'bold("Panel B: Vanilla AI Regime (" * italic(T)[val] * " = 5.0 min)")',
  'bold("Panel C: Compound AI Regime (" * italic(T)[val] * " = 3.0 min)")'
)

message("Running 2-panel parameter sweep (T_val = 5.0 min and T_val = 3.0 min)...")
grid_results <- grid %>%
  rowwise() %>%
  mutate(
    Sim_Util = run_point(p_f, T_rework, T_val),
    E_S = T_val + p_f * T_rework,
    Theory_Rho = (E_S / 60.0) * 6.25 / STAFF_COUNT,
    RHBB = (1.0 - (5000.0 * E_S / 60.0) / 2500.0) * 100.0,
    Panel = factor(
      ifelse(T_val == 5.0, panel_levels[1], panel_levels[2]),
      levels = panel_levels
    )
  )

output_dir <- "Sources/"
dir.create(output_dir, showWarnings = FALSE)
write.csv(grid_results, paste0(output_dir, "sensitivity_grid_results.csv"), row.names = FALSE)

# ------------------------------------------------------------------------------
# Export Heatmap 1: Peak Staff Utilization (Faceted by T_val regime)
# ------------------------------------------------------------------------------
points_util <- data.frame(
  p_f = c(0.42, 0.04),
  T_rework = c(45, 45),
  T_val = c(5.0, 3.0),
  Label = c(
    'atop(bold("Scenario B Baseline"), bold("(" * italic(T)[val] * "=5m, " * italic(p)[f] * "=42%, " * rho * "=1.245)"))',
    'atop(bold("Scenario C Baseline"), bold("(" * italic(T)[val] * "=3m, " * italic(p)[f] * "=4%, " * rho * "=0.250)"))'
  ),
  Hjust = c(0.5, 0.0),
  Color = c("#D7191C", "#1A9641"),
  Panel = factor(panel_levels, levels = panel_levels)
)

util_plot <- ggplot(grid_results, aes(x = p_f * 100, y = T_rework)) +
  geom_tile(aes(fill = Sim_Util * 100)) +
  scale_fill_gradient2(
    low = "#2B83BA", mid = "#FFFFBF", high = "#D7191C",
    midpoint = 85, name = "Simulated Peak\nUtilization (%)",
    limits = c(0, 100), oob = scales::squish
  ) +
  # Solid line = rho_peak = 1.0 (Peak Queue Overload Frontier)
  geom_contour(
    aes(z = Theory_Rho * 100),
    breaks = c(100),
    color = "black", linewidth = 1.1, linetype = "solid"
  ) +
  # Dashed line = rho_peak = 0.85 (Managerial SLA-Risk Guardrail)
  geom_contour(
    aes(z = Theory_Rho * 100),
    breaks = c(85),
    color = "black", linewidth = 1.1, linetype = "dashed"
  ) +
  geom_point(data = points_util, aes(x = p_f * 100, y = T_rework), color = "black", fill = points_util$Color, shape = 21, size = 4.5, stroke = 1.3) +
  geom_label(data = points_util, aes(x = p_f * 100, y = T_rework + 4.5, label = Label, hjust = Hjust), vjust = 0, size = 2.8, fill = "white", alpha = 0.92, parse = TRUE) +
  facet_wrap(~Panel, labeller = label_parsed) +
  theme_minimal() +
  labs(
    title = "Peak Queue Overload & SLA-Risk Frontiers across Validation Regimes",
    subtitle = expression("Fill: Simulated Peak Utilization (%); Solid contour: Analytical " * rho[peak] * " = 1.0 (Overload); Dashed: Analytical " * rho[peak] * " = 0.85 (Guardrail)"),
    x = expression("AI Failure Rate (" * italic(p)[f] * ", %)"),
    y = expression("Human Rework Time (" * italic(T)[rework] * ", Minutes)")
  ) +
  theme(
    plot.title = element_text(face = "bold", size = 11),
    plot.subtitle = element_text(size = 8.8, color = "#404040"),
    strip.text = element_text(face = "bold", size = 10)
  )

ggsave(paste0(output_dir, "sensitivity_utilization_heatmap.png"), plot = util_plot, width = 10.5, height = 5.5, dpi = 300, bg = "white")
message("Saved 2-panel utilization heatmap.")

# ------------------------------------------------------------------------------
# Export Heatmap 2: Workload Reduction (RHBB)
# ------------------------------------------------------------------------------
points_rhbb <- data.frame(
  p_f = c(0.42, 0.04),
  T_rework = c(45, 45),
  T_val = c(5.0, 3.0),
  Label = c("Scenario B Baseline\n(RHBB = +20.3%)", "Scenario C Baseline\n(RHBB = +84.0%)"),
  Hjust = c(0.5, 0.0),
  Color = c("#F46D43", "#1A9641"),
  Panel = factor(panel_levels, levels = panel_levels)
)

rhbb_plot <- ggplot(grid_results, aes(x = p_f * 100, y = T_rework)) +
  geom_tile(aes(fill = RHBB)) +
  scale_fill_gradient2(
    low = "#D7191C", mid = "#FFFFBF", high = "#1A9641",
    midpoint = 0, name = "Analytical\nRHBB (%)",
    limits = c(-50, 100),
    breaks = c(-50, 0, 50, 100),
    labels = c("\u2264 \u221250", "0", "50", "100"),
    oob = scales::squish
  ) +
  geom_contour(
    aes(z = RHBB),
    breaks = c(0),
    color = "black", linewidth = 1.2, linetype = "dashed"
  ) +
  geom_point(data = points_rhbb, aes(x = p_f * 100, y = T_rework), color = "black", fill = points_rhbb$Color, shape = 21, size = 4.5, stroke = 1.3) +
  geom_label(data = points_rhbb, aes(x = p_f * 100, y = T_rework + 4.5, label = Label, hjust = Hjust), vjust = 0, fontface = "bold", size = 2.8, fill = "white", alpha = 0.92) +
  facet_wrap(~Panel, labeller = label_parsed) +
  theme_minimal() +
  labs(
    title = "Annual Workload Reduction (Analytical RHBB %) across Validation Regimes",
    subtitle = "Dashed contour: RHBB = 0%; color scale squished below \u221250% (grid minima: \u2212156.7% in Panel B, \u2212150.0% in Panel C)",
    x = expression("AI Failure Rate (" * italic(p)[f] * ", %)"),
    y = expression("Human Rework Time (" * italic(T)[rework] * ", Minutes)")
  ) +
  theme(
    plot.title = element_text(face = "bold", size = 11),
    plot.subtitle = element_text(size = 8.8, color = "#404040"),
    strip.text = element_text(face = "bold", size = 10)
  )

ggsave(paste0(output_dir, "sensitivity_rhbb_heatmap.png"), plot = rhbb_plot, width = 10.5, height = 5.5, dpi = 300, bg = "white")
message("Saved 2-panel RHBB heatmap.")

# ------------------------------------------------------------------------------
# Analytical Queuing Theory Validation Check (Scenarios A, B, and C + Full-Institute Scaling)
# ------------------------------------------------------------------------------
cat("\n=== ANALYTICAL QUEUING THEORY VALIDATION CHECK ===\n")

sim_a_val <- run_point(0.0, 0.0, 30.0, staff_m = 2, arr_interval = 9.6, cv_man = 0.50)
theory_a_val <- (30.0 / 60) * 6.25 / 2

sim_b_val <- run_point(0.42, 45.0, 5.0, staff_m = 2, arr_interval = 9.6)
theory_b_val <- ((5.0 + 0.42 * 45.0) / 60) * 6.25 / 2

sim_c_val <- run_point(0.04, 45.0, 3.0, staff_m = 2, arr_interval = 9.6)
theory_c_val <- ((3.0 + 0.04 * 45.0) / 60) * 6.25 / 2

sim_a_1000 <- run_point(0.0, 0.0, 30.0, staff_m = 5, arr_interval = 4.8, cv_man = 0.50)
theory_a_1000 <- (30.0 / 60) * 12.50 / 5

sim_b_1000 <- run_point(0.42, 45.0, 5.0, staff_m = 5, arr_interval = 4.8)
theory_b_1000 <- ((5.0 + 0.42 * 45.0) / 60) * 12.50 / 5

sim_c_1000 <- run_point(0.04, 45.0, 3.0, staff_m = 5, arr_interval = 4.8)
theory_c_1000 <- ((3.0 + 0.04 * 45.0) / 60) * 12.50 / 5

validation_df <- data.frame(
  Scenario = c(
    "Scenario A (Manual Baseline, M=2, N=5k)",
    "Scenario B (Vanilla AI, M=2, N=5k)",
    "Scenario C (Compound AI, M=2, N=5k)",
    "Scenario A (Full-Institute Pooled, M=5, N=10k)",
    "Scenario B (Full-Institute Pooled, M=5, N=10k)",
    "Scenario C (Full-Institute Pooled, M=5, N=10k)"
  ),
  Failure_Rate = c(0.00, 0.42, 0.04, 0.00, 0.42, 0.04),
  Rework_Time = c(0, 45, 45, 0, 45, 45),
  Theory_Rho = c(theory_a_val, theory_b_val, theory_c_val, theory_a_1000, theory_b_1000, theory_c_1000) * 100,
  Sim_Utilization = c(sim_a_val, sim_b_val, sim_c_val, sim_a_1000, sim_b_1000, sim_c_1000) * 100
)

print(validation_df)
write.csv(validation_df, paste0(output_dir, "queuing_validation_results.csv"), row.names = FALSE)
cat("Sensitivity run and validation complete!\n")
