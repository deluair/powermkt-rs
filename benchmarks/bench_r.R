#!/usr/bin/env Rscript
# Independent R 4.6.2 reference oracle and benchmark for powermkt-rs.
#
# Uses ONLY base, stats, utils, and data.table (no jsonlite, no install.packages()).
# Implements:
#   1. Borenstein, Bushnell & Wolak (2002, AER) competitive merit-order benchmark
#      (full capacity and EFOR-derated), three-way expenditure decomposition,
#      constant-elasticity Harberger DWL, and analytic / Newey-West HAC / CR1 SEs.
#   2. Pivotal Supplier Index (PSI), Residual Supply Index (RSI), k-pivotal (k=3),
#      HHI, contract-adjusted screens, Sheffrin (2002) OLS (HC1, HAC, CR1), and
#      Welch two-sample t-test.
#   3. Cournot-Nash oligopoly equilibrium:
#      - Single-node multi-unit Cournot via damped water-filling best-response
#      - Canonical 3-bus DC-OPF PTDF + Lemke LCP for POOLCO, competitive DC-OPF,
#        and bilateral no-arbitrage (Hobbs 2001 / Metzler, Hobbs & Pang 2003).
#   4. Klemperer-Meyer (1989) / Green-Newbery (1992) asymmetric SFE:
#      - Exact closed-form linear SFE via safeguarded Newton-Raphson
#      - Coupled Sherman-Morrison ODE via Dormand-Prince RK45(4) (rtol=atol=1e-12)
#      - Shock market clearing at theta = 400.
#
# Writes benchmarks/r_results.json with parity_metrics matching the exact keys of
# benchmarks/python_results.json["parity_dataset"]["parity"].

options(scipen = 0L, digits = 15L)

# ---------------------------------------------------------------------------
# Path resolution (works from repo root or any working directory)
# ---------------------------------------------------------------------------
resolve_repo_root <- function() {
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_flag <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_flag) > 0L) {
    script_path <- sub("^--file=", "", file_flag[1L])
    script_dir <- dirname(normalizePath(script_path, mustWork = FALSE))
    cand <- normalizePath(file.path(script_dir, ".."), mustWork = FALSE)
    if (file.exists(file.path(cand, "benchmarks", "data", "parity.csv"))) {
      return(cand)
    }
  }
  wd <- getwd()
  if (file.exists(file.path(wd, "benchmarks", "data", "parity.csv"))) {
    return(wd)
  }
  parent <- normalizePath(file.path(wd, ".."), mustWork = FALSE)
  if (file.exists(file.path(parent, "benchmarks", "data", "parity.csv"))) {
    return(parent)
  }
  wd
}

# ---------------------------------------------------------------------------
# Minimal RFC 8259 JSON serializer (base R only, IEEE-754 %.17g precision)
# ---------------------------------------------------------------------------
as_json_array <- function(x) {
  structure(x, class = c("json_array", class(x)))
}

json_escape_string <- function(s) {
  s <- gsub("\\", "\\\\", s, fixed = TRUE)
  s <- gsub("\"", "\\\"", s, fixed = TRUE)
  s <- gsub("\b", "\\b", s, fixed = TRUE)
  s <- gsub("\f", "\\f", s, fixed = TRUE)
  s <- gsub("\n", "\\n", s, fixed = TRUE)
  s <- gsub("\r", "\\r", s, fixed = TRUE)
  s <- gsub("\t", "\\t", s, fixed = TRUE)
  paste0("\"", s, "\"")
}

json_format_scalar <- function(x) {
  if (is.null(x)) return("null")
  if (is.logical(x)) {
    if (is.na(x)) return("null")
    return(if (x) "true" else "false")
  }
  if (is.integer(x)) {
    if (is.na(x)) return("null")
    return(sprintf("%d", x))
  }
  if (is.numeric(x)) {
    if (!is.finite(x)) return("null")
    if (x == 0.0) x <- 0.0
    return(sprintf("%.17g", x))
  }
  if (is.character(x)) {
    if (is.na(x)) return("null")
    return(json_escape_string(x))
  }
  stop("Unsupported JSON scalar type: ", paste(class(x), collapse = ","))
}

to_json <- function(x, indent = 0L) {
  if (is.null(x)) return("null")
  is_arr <- inherits(x, "json_array")
  if (is_arr) {
    vals <- unclass(x)
    n <- length(vals)
    if (n == 0L) return("[]")
    items <- if (is.list(vals)) {
      vapply(vals, function(el) to_json(el, indent + 2L), character(1L))
    } else {
      vapply(seq_len(n), function(i) json_format_scalar(vals[i]), character(1L))
    }
    return(paste0("[", paste(items, collapse = ", "), "]"))
  }
  if (is.list(x)) {
    nms <- names(x)
    if (!is.null(nms)) {
      n <- length(x)
      if (n == 0L) return("{}")
      pad_in <- strrep(" ", indent + 2L)
      pad_out <- strrep(" ", indent)
      entries <- vapply(seq_len(n), function(i) {
        paste0(pad_in, json_escape_string(nms[i]), ": ", to_json(x[[i]], indent + 2L))
      }, character(1L))
      return(paste0("{\n", paste(entries, collapse = ",\n"), "\n", pad_out, "}"))
    }
    n <- length(x)
    if (n == 0L) return("[]")
    items <- vapply(x, function(el) to_json(el, indent + 2L), character(1L))
    return(paste0("[", paste(items, collapse = ", "), "]"))
  }
  if (is.atomic(x) && length(x) == 1L) {
    return(json_format_scalar(x))
  }
  if (is.atomic(x)) {
    n <- length(x)
    if (n == 0L) return("[]")
    items <- vapply(seq_len(n), function(i) json_format_scalar(x[i]), character(1L))
    return(paste0("[", paste(items, collapse = ", "), "]"))
  }
  stop("Unsupported JSON object type: ", paste(class(x), collapse = ","))
}

# ---------------------------------------------------------------------------
# Unified CSV loader using data.table::fread()
# ---------------------------------------------------------------------------
parse_bool_vec <- function(raw, default = FALSE) {
  s <- tolower(trimws(raw))
  out <- rep(default, length(s))
  out[s %in% c("true", "1", "yes", "y")] <- TRUE
  out[s %in% c("false", "0", "no", "n")] <- FALSE
  out
}

parse_num_vec <- function(raw, default = 0.0) {
  s <- gsub(",", "", trimws(raw), fixed = TRUE)
  out <- rep(default, length(s))
  nz <- nzchar(s) & !is.na(s)
  if (any(nz)) {
    out[nz] <- as.numeric(s[nz])
  }
  out
}

load_unified_csv <- function(path) {
  if (requireNamespace("data.table", quietly = TRUE)) {
    df <- data.table::fread(
      path,
      colClasses = "character",
      na.strings = character(),
      data.table = FALSE,
      showProgress = FALSE
    )
  } else {
    df <- utils::read.csv(
      path,
      colClasses = "character",
      stringsAsFactors = FALSE,
      check.names = FALSE,
      na.strings = character()
    )
  }
  if (ncol(df) == 0L) stop("Empty CSV: ", path)

  nms <- names(df)
  nms <- sub("^\ufeff", "", nms)
  names(df) <- nms
  hdr_lower <- tolower(trimws(nms))

  find_col <- function(aliases) {
    for (a in aliases) {
      idx <- match(tolower(a), hdr_lower)
      if (!is.na(idx)) return(idx)
    }
    NA_integer_
  }
  get_col <- function(aliases, n_rows, default = "") {
    idx <- find_col(aliases)
    if (is.na(idx)) return(rep(default, n_rows))
    df[[idx]]
  }

  c_type <- find_col(c("record_type", "row_type"))
  if (is.na(c_type)) stop("Unified CSV missing record_type column: ", path)

  kind <- tolower(trimws(df[[c_type]]))
  u_rows <- which(kind %in% c("unit", "generator"))
  h_rows <- which(kind %in% c("hour", "market_hour"))

  n_u <- length(u_rows)
  n_h <- length(h_rows)

  u_ids <- trimws(get_col(c("id", "unit_id", "generator_id"), nrow(df))[u_rows])
  u_fkeys <- trimws(get_col(c("firm_id", "utility_id"), nrow(df), "0")[u_rows])
  u_fnames_raw <- trimws(get_col(c("firm_name", "utility_name"), nrow(df), "")[u_rows])
  u_strat_raw <- parse_bool_vec(get_col(c("is_strategic"), nrow(df), "true")[u_rows], TRUE)
  u_fc_raw <- parse_num_vec(get_col(c("forward_contract_mw", "contract_mw"), nrow(df), "0")[u_rows], 0.0)

  u_fkeys_uniq <- unique(u_fkeys)
  first_pos <- match(u_fkeys_uniq, u_fkeys)
  all_digits <- length(u_fkeys_uniq) > 0L && all(grepl("^[0-9]+$", u_fkeys_uniq))
  ord_fk <- if (all_digits) order(as.numeric(u_fkeys_uniq)) else order(u_fkeys_uniq)
  fkeys <- u_fkeys_uniq[ord_fk]
  f_first <- first_pos[ord_fk]

  firm_names <- ifelse(nzchar(u_fnames_raw[f_first]), u_fnames_raw[f_first], paste("Firm", fkeys))
  firm_is_strategic <- u_strat_raw[f_first]
  firm_forward_mw <- u_fc_raw[f_first]
  firm_ids <- as.integer(match(u_fkeys, fkeys))

  node_raw <- trimws(get_col(c("node_id", "bus_id"), nrow(df), "0")[u_rows])
  node_ids <- ifelse(nzchar(node_raw), as.integer(node_raw), 0L)
  cap_mw <- parse_num_vec(get_col(c("capacity_mw", "capacity"), nrow(df), "0")[u_rows], 0.0)
  min_load_mw <- pmin(parse_num_vec(get_col(c("min_load_mw"), nrow(df), "0")[u_rows], 0.0), cap_mw)
  heat_rate <- parse_num_vec(get_col(c("heat_rate_mmbtu_per_mwh", "heat_rate"), nrow(df), "1")[u_rows], 1.0)
  fuel_price <- parse_num_vec(get_col(c("fuel_price_per_mmbtu", "fuel_price"), nrow(df), "0")[u_rows], 0.0)
  variable_om <- parse_num_vec(get_col(c("variable_om_per_mwh", "variable_om", "vom"), nrow(df), "0")[u_rows], 0.0)
  emission_rate <- parse_num_vec(get_col(c("emission_rate_ton_per_mwh", "emission_rate"), nrow(df), "0")[u_rows], 0.0)
  emission_price <- parse_num_vec(get_col(c("emission_price_per_ton", "emission_price"), nrow(df), "0")[u_rows], 0.0)
  c2 <- parse_num_vec(get_col(c("marginal_cost_slope", "cost_slope", "c2"), nrow(df), "0")[u_rows], 0.0)
  efor <- parse_num_vec(get_col(c("efor"), nrow(df), "0")[u_rows], 0.0)
  is_must_take <- parse_bool_vec(get_col(c("is_must_take", "must_take"), nrow(df), "false")[u_rows], FALSE)

  hr_col_raw <- trimws(get_col(c("hour", "t"), nrow(df), "")[h_rows])
  hours <- if (n_h > 0L) {
    ifelse(nzchar(hr_col_raw), as.integer(hr_col_raw), seq_len(n_h) - 1L)
  } else {
    integer(0L)
  }
  gross_demand_mw <- parse_num_vec(get_col(c("gross_demand_mw", "demand_mw", "load_mw"), nrow(df), "0")[h_rows], 0.0)
  must_take_mw <- parse_num_vec(get_col(c("must_take_mw"), nrow(df), "0")[h_rows], 0.0)
  net_imports_mw <- parse_num_vec(get_col(c("net_imports_mw", "imports_mw"), nrow(df), "0")[h_rows], 0.0)
  observed_price <- parse_num_vec(get_col(c("observed_price", "price", "lmp"), nrow(df), "0")[h_rows], 0.0)

  pcap_raw <- trimws(get_col(c("price_cap"), nrow(df), "")[h_rows])
  has_price_cap <- nzchar(pcap_raw)
  price_cap <- parse_num_vec(pcap_raw, 0.0)

  eps_raw <- trimws(get_col(c("demand_elasticity", "elasticity"), nrow(df), "")[h_rows])
  has_elasticity <- nzchar(eps_raw)
  demand_elasticity <- parse_num_vec(eps_raw, 0.0)

  fmult_raw <- trimws(get_col(c("fuel_price_multiplier"), nrow(df), "1")[h_rows])
  fuel_price_multiplier <- parse_num_vec(fmult_raw, 1.0)

  list(
    unit_ids = u_ids,
    firm_ids = firm_ids,
    firm_names = firm_names,
    firm_is_strategic = firm_is_strategic,
    firm_forward_mw = firm_forward_mw,
    node_ids = node_ids,
    capacity_mw = cap_mw,
    min_load_mw = min_load_mw,
    heat_rate = heat_rate,
    fuel_price = fuel_price,
    variable_om = variable_om,
    emission_rate = emission_rate,
    emission_price = emission_price,
    c2 = c2,
    efor = efor,
    is_must_take = is_must_take,
    base_c1 = heat_rate * fuel_price + variable_om + emission_rate * emission_price,
    hours = hours,
    gross_demand_mw = gross_demand_mw,
    must_take_mw = must_take_mw,
    net_imports_mw = net_imports_mw,
    residual_demand_mw = gross_demand_mw - must_take_mw - net_imports_mw,
    observed_price = observed_price,
    price_cap = price_cap,
    has_price_cap = has_price_cap,
    demand_elasticity = demand_elasticity,
    has_elasticity = has_elasticity,
    fuel_price_multiplier = fuel_price_multiplier,
    num_units = n_u,
    num_firms = length(fkeys),
    num_hours = n_h,
    dispatchable_capacity_mw = sum(cap_mw[!is_must_take])
  )
}

# ---------------------------------------------------------------------------
# Demand calibration
# ---------------------------------------------------------------------------
calibrate_cournot_demand <- function(data) {
  disp_cap <- max(data$dispatchable_capacity_mw, 1.0)
  q <- pmax(data$residual_demand_mw, 0.0)
  mask <- (q > 0.0) & is.finite(data$observed_price)
  sum_q <- sum(q[mask])
  if (sum_q > 0.0) {
    avg_p <- min(max(sum(data$observed_price[mask] * q[mask]) / sum_q, 30.0), 250.0)
  } else {
    avg_p <- 80.0
  }
  a <- max(2.5 * avg_p, 150.0)
  b <- max(a - 0.5 * avg_p, 20.0) / disp_cap
  list(a = a, b = b)
}

# ---------------------------------------------------------------------------
# 1. BBW (2002, AER) deterministic benchmark, DWL, and inference
# ---------------------------------------------------------------------------
const_elasticity_utility_integral <- function(p_obs, q_res, eps, q0, q1) {
  if (q1 <= q0 || q0 <= 0.0) return(0.0)
  exponent <- 1.0 + 1.0 / eps
  if (abs(exponent) < 1e-10) {
    return(p_obs * q_res * log(q1 / q0))
  }
  p_obs * q_res * ((q1 / q_res)^exponent - (q0 / q_res)^exponent) / exponent
}

const_elasticity_utility_integral_vec <- function(p_obs, q_res, eps, q0, q1) {
  out <- numeric(length(q0))
  active <- (q1 > q0) & (q0 > 0.0)
  if (!any(active)) return(out)
  exponent <- 1.0 + 1.0 / eps
  if (abs(exponent) < 1e-10) {
    out[active] <- p_obs[active] * q_res[active] * log(q1[active] / q0[active])
  } else {
    out[active] <- p_obs[active] * q_res[active] *
      ((q1[active] / q_res[active])^exponent - (q0[active] / q_res[active])^exponent) / exponent
  }
  out
}

clear_step_single <- function(c_sorted, k_sorted, cum_cap, cum_cost, q_res, p_obs, price_cap, elasticity) {
  m <- length(cum_cap)
  k_avail <- if (m > 0L) cum_cap[m] else 0.0
  total_cost <- if (m > 0L) cum_cost[m] else 0.0
  c_min <- if (m > 0L) c_sorted[1L] else 0.0
  c_max <- if (m > 0L) c_sorted[m] else 0.0

  if (q_res <= 0.0) {
    comp_price <- if (m > 0L) c_min else 0.0
    prod_cost <- 0.0
  } else if (m == 0L || q_res > k_avail + 1e-12 * max(k_avail, 1.0)) {
    comp_price <- if (m > 0L) max(price_cap, c_max) else price_cap
    prod_cost <- total_cost
  } else {
    tol <- 1e-12 * max(q_res, 1.0)
    idx <- min(findInterval(q_res - tol, cum_cap, left.open = TRUE) + 1L, m)
    prev_cap <- if (idx > 1L) cum_cap[idx - 1L] else 0.0
    prev_cost <- if (idx > 1L) cum_cost[idx - 1L] else 0.0
    dispatch <- min(max(q_res - prev_cap, 0.0), k_sorted[idx])
    comp_price <- c_sorted[idx]
    prod_cost <- prev_cost + comp_price * dispatch
  }

  ir <- min(comp_price, c_max) * q_res - prod_cost
  sr <- max(comp_price - c_max, 0.0) * q_res

  dwl <- NULL
  if (!is.null(elasticity)) {
    if (elasticity == 0.0 || q_res <= 0.0 || p_obs <= 0.0 || k_avail <= 0.0 || m == 0L) {
      dwl <- 0.0
    } else {
      q_dem_c <- q_res * (c_sorted / p_obs)^elasticity
      hits <- which(q_dem_c <= cum_cap)
      if (length(hits) > 0L) {
        lo <- hits[1L]
        q_lo <- if (lo > 1L) cum_cap[lo - 1L] else 0.0
        d_at_c <- q_dem_c[lo]
        if (d_at_c < q_lo) {
          q_star <- q_lo
          p_star <- p_obs * (q_lo / q_res)^(1.0 / elasticity)
        } else {
          p_star <- c_sorted[lo]
          q_star <- d_at_c
        }
      } else {
        p_cap_eff <- max(price_cap, c_max)
        d_at_cap <- q_res * (p_cap_eff / p_obs)^elasticity
        if (d_at_cap <= k_avail) {
          p_inv_k <- p_obs * (k_avail / q_res)^(1.0 / elasticity)
          p_star <- min(p_inv_k, p_cap_eff)
          q_star <- k_avail
        } else {
          p_star <- p_cap_eff
          q_star <- k_avail
        }
      }

      if (p_obs > p_star && q_star > q_res) {
        cost_at_q <- function(tq) {
          if (tq <= 0.0) return(0.0)
          if (tq >= k_avail) return(total_cost)
          j <- min(findInterval(tq, cum_cap, left.open = TRUE) + 1L, m)
          pc <- if (j > 1L) cum_cap[j - 1L] else 0.0
          pco <- if (j > 1L) cum_cost[j - 1L] else 0.0
          d <- min(max(tq - pc, 0.0), k_sorted[j])
          pco + c_sorted[j] * d
        }
        c_qstar <- cost_at_q(q_star)
        c_q0 <- if (q_res <= k_avail) prod_cost else cost_at_q(min(q_res, k_avail))
        gross_u <- const_elasticity_utility_integral(p_obs, q_res, elasticity, q_res, q_star)
        dwl <- max(gross_u - (c_qstar - c_q0), 0.0)
      } else {
        dwl <- 0.0
      }
    }
  }

  list(comp_price = comp_price, prod_cost = prod_cost, ir = ir, sr = sr, dwl = dwl)
}

bbw_inference <- function(dr, exp_vec, total_e, total_dr, weighted_lerner, block_hours = 24L) {
  t_len <- length(dr)
  mean_dr <- total_dr / t_len
  if (t_len <= 1L) {
    return(list(
      mean_hourly_oligopoly_rent = mean_dr,
      analytic_se_total_rent = 0.0,
      hac_bandwidth = 0L,
      hac_se_total_rent = 0.0,
      num_clusters = 1L,
      cluster_df = 0L,
      cluster_se_total_rent = 0.0,
      lerner_analytic_se = 0.0,
      lerner_hac_se = 0.0,
      lerner_cluster_se = 0.0,
      hac_z_stat = 0.0,
      hac_p_value = 1.0,
      cluster_t_stat = 0.0,
      cluster_p_value = 1.0
    ))
  }

  yc <- dr - mean_dr
  ut <- dr - weighted_lerner * exp_vec
  sum_y2 <- sum(yc * yc)
  sum_u2 <- sum(ut * ut)
  dof_scale <- t_len / (t_len - 1.0)
  analytic_se <- sqrt(max(dof_scale * sum_y2, 0.0))
  inv_abs_e <- if (abs(total_e) > 0.0) 1.0 / abs(total_e) else 0.0
  lerner_analytic_se <- sqrt(max(dof_scale * sum_u2, 0.0)) * inv_abs_e

  hac_bw <- min(as.integer(floor(4.0 * ((t_len / 100.0)^(2.0 / 9.0)))), t_len - 1L)
  cov_y_hac <- sum_y2
  cov_u_hac <- sum_u2
  if (hac_bw >= 1L) {
    for (lag in seq_len(hac_bw)) {
      w <- 1.0 - lag / (hac_bw + 1.0)
      i1 <- (lag + 1L):t_len
      i2 <- seq_len(t_len - lag)
      cov_y_hac <- cov_y_hac + 2.0 * w * sum(yc[i1] * yc[i2])
      cov_u_hac <- cov_u_hac + 2.0 * w * sum(ut[i1] * ut[i2])
    }
  }
  hac_se <- sqrt(max(dof_scale * cov_y_hac, 0.0))
  lerner_hac_se <- sqrt(max(dof_scale * cov_u_hac, 0.0)) * inv_abs_e

  raw_block <- max(as.integer(block_hours), 1L)
  cl_size <- if (t_len >= 2L * raw_block) raw_block else 1L
  m_clusters <- as.integer(ceiling(t_len / cl_size))
  cl_df <- m_clusters - 1L
  cl_scale <- m_clusters / cl_df
  cl_id <- (seq_len(t_len) - 1L) %/% cl_size
  cl_sums <- rowsum(cbind(yc, ut), cl_id, reorder = FALSE)
  cl_y_sq <- sum(cl_sums[, 1L]^2)
  cl_u_sq <- sum(cl_sums[, 2L]^2)
  cluster_se <- sqrt(max(cl_scale * cl_y_sq, 0.0))
  lerner_cluster_se <- sqrt(max(cl_scale * cl_u_sq, 0.0)) * inv_abs_e

  hac_z <- if (hac_se > 0.0) total_dr / hac_se else 0.0
  hac_p <- if (hac_se > 0.0) {
    2.0 * stats::pnorm(abs(hac_z), lower.tail = FALSE)
  } else if (total_dr == 0.0) {
    1.0
  } else {
    0.0
  }
  cl_t <- if (cluster_se > 0.0) total_dr / cluster_se else 0.0
  cl_p <- if (cluster_se > 0.0) {
    2.0 * stats::pt(abs(cl_t), df = cl_df, lower.tail = FALSE)
  } else if (total_dr == 0.0) {
    1.0
  } else {
    0.0
  }

  list(
    mean_hourly_oligopoly_rent = mean_dr,
    analytic_se_total_rent = analytic_se,
    hac_bandwidth = hac_bw,
    hac_se_total_rent = hac_se,
    num_clusters = m_clusters,
    cluster_df = cl_df,
    cluster_se_total_rent = cluster_se,
    lerner_analytic_se = lerner_analytic_se,
    lerner_hac_se = lerner_hac_se,
    lerner_cluster_se = lerner_cluster_se,
    hac_z_stat = hac_z,
    hac_p_value = hac_p,
    cluster_t_stat = cl_t,
    cluster_p_value = cl_p
  )
}

solve_bbw_deterministic <- function(data, derated, default_price_cap = 1000.0, default_elasticity = -0.2) {
  disp_mask <- (!data$is_must_take) & (data$capacity_mw > 0.0)
  hr_d <- data$heat_rate[disp_mask]
  fp_d <- data$fuel_price[disp_mask]
  vom_d <- data$variable_om[disp_mask]
  er_d <- data$emission_rate[disp_mask]
  ep_d <- data$emission_price[disp_mask]
  caps_d <- if (derated) {
    (1.0 - data$efor[disp_mask]) * data$capacity_mw[disp_mask]
  } else {
    data$capacity_mw[disp_mask]
  }
  base_c1 <- hr_d * fp_d + vom_d + er_d * ep_d
  base_order <- order(base_c1, seq_along(base_c1))
  pos_base <- base_order[caps_d[base_order] > 0.0]
  c_base <- base_c1[pos_base]
  k_base <- caps_d[pos_base]
  cum_cap_base <- cumsum(k_base)
  cum_cost_base <- cumsum(c_base * k_base)

  q_res_all <- data$residual_demand_mw
  p_obs_all <- data$observed_price
  t_len <- data$num_hours

  eps_vec <- ifelse(data$has_elasticity, data$demand_elasticity,
                    if (is.null(default_elasticity)) 0.0 else default_elasticity)
  pcap_vec <- ifelse(data$has_price_cap, data$price_cap, default_price_cap)
  all_static <- all(abs(data$fuel_price_multiplier - 1.0) <= 1e-15) &&
    all(eps_vec == (if (is.null(default_elasticity)) 0.0 else default_elasticity)) &&
    all(pcap_vec == default_price_cap)

  if (all_static && length(cum_cap_base) > 0L) {
    m <- length(cum_cap_base)
    k_avail <- cum_cap_base[m]
    c_max <- c_base[m]
    tot_cost <- cum_cost_base[m]

    tol <- 1e-12 * pmax(q_res_all, 1.0)
    idx <- pmin(findInterval(q_res_all - tol, cum_cap_base, left.open = TRUE) + 1L, m)
    prev_cap <- ifelse(idx > 1L, cum_cap_base[pmax(idx - 1L, 1L)], 0.0)
    prev_cost <- ifelse(idx > 1L, cum_cost_base[pmax(idx - 1L, 1L)], 0.0)
    disp <- pmin(pmax(q_res_all - prev_cap, 0.0), k_base[idx])
    comp_prices <- c_base[idx]
    prod_costs <- prev_cost + comp_prices * disp

    neg_mask <- q_res_all <= 0.0
    comp_prices[neg_mask] <- c_base[1L]
    prod_costs[neg_mask] <- 0.0

    short_mask <- q_res_all > k_avail + 1e-12 * max(k_avail, 1.0)
    comp_prices[short_mask] <- max(default_price_cap, c_max)
    prod_costs[short_mask] <- tot_cost

    infra_rents <- pmin(comp_prices, c_max) * q_res_all - prod_costs
    scarc_rents <- pmax(comp_prices - c_max, 0.0) * q_res_all

    any_dwl <- !is.null(default_elasticity)
    dwls <- numeric(t_len)
    if (any_dwl && default_elasticity != 0.0) {
      eps <- default_elasticity
      valid_d <- (q_res_all > 0.0) & (p_obs_all > 0.0) & (k_avail > 0.0)
      if (any(valid_d) && eps < 0.0 && all(c_base > 0.0)) {
        # Exact vectorized binary search over monotone (cum_cap_base - q_dem_c).
        vi <- which(valid_d)
        nv <- length(vi)
        qv <- q_res_all[vi]
        pv <- p_obs_all[vi]
        ratio_v <- qv * (pv^(-eps))
        c_pow <- c_base^eps

        lo <- rep(1L, nv)
        hi <- rep(m + 1L, nv)
        active <- lo < hi
        while (any(active)) {
          ai <- which(active)
          mid <- (lo[ai] + hi[ai]) %/% 2L
          ok <- (ratio_v[ai] * c_pow[mid]) <= cum_cap_base[mid]
          hi[ai[ok]] <- mid[ok]
          lo[ai[!ok]] <- mid[!ok] + 1L
          active <- lo < hi
        }

        p_star <- numeric(nv)
        q_star <- numeric(nv)
        hit_mask <- lo <= m
        if (any(hit_mask)) {
          hm <- which(hit_mask)
          l_idx <- lo[hm]
          q_lo <- ifelse(l_idx > 1L, cum_cap_base[pmax(l_idx - 1L, 1L)], 0.0)
          d_at_c <- ratio_v[hm] * c_pow[l_idx]
          below <- d_at_c < q_lo
          q_star[hm] <- ifelse(below, q_lo, d_at_c)
          p_star[hm] <- ifelse(
            below,
            pv[hm] * (q_lo / qv[hm])^(1.0 / eps),
            c_base[l_idx]
          )
        }
        if (any(!hit_mask)) {
          nm <- which(!hit_mask)
          p_cap_eff <- max(default_price_cap, c_max)
          d_at_cap <- qv[nm] * (p_cap_eff / pv[nm])^eps
          cap_ok <- d_at_cap <= k_avail
          p_inv_k <- pv[nm] * (k_avail / qv[nm])^(1.0 / eps)
          p_star[nm] <- ifelse(cap_ok, pmin(p_inv_k, p_cap_eff), p_cap_eff)
          q_star[nm] <- k_avail
        }

        pos_dwl <- (pv > p_star) & (q_star > qv)
        if (any(pos_dwl)) {
          pd <- which(pos_dwl)
          tq_s <- q_star[pd]
          j_s <- pmin(findInterval(tq_s, cum_cap_base, left.open = TRUE) + 1L, m)
          pc_s <- ifelse(j_s > 1L, cum_cap_base[pmax(j_s - 1L, 1L)], 0.0)
          pco_s <- ifelse(j_s > 1L, cum_cost_base[pmax(j_s - 1L, 1L)], 0.0)
          d_s <- pmin(pmax(tq_s - pc_s, 0.0), k_base[j_s])
          c_qstar <- ifelse(tq_s <= 0.0, 0.0, ifelse(tq_s >= k_avail, tot_cost, pco_s + c_base[j_s] * d_s))

          tq_0 <- pmin(qv[pd], k_avail)
          j_0 <- pmin(findInterval(tq_0, cum_cap_base, left.open = TRUE) + 1L, m)
          pc_0 <- ifelse(j_0 > 1L, cum_cap_base[pmax(j_0 - 1L, 1L)], 0.0)
          pco_0 <- ifelse(j_0 > 1L, cum_cost_base[pmax(j_0 - 1L, 1L)], 0.0)
          d_0 <- pmin(pmax(tq_0 - pc_0, 0.0), k_base[j_0])
          c_q0_fallback <- ifelse(tq_0 <= 0.0, 0.0, ifelse(tq_0 >= k_avail, tot_cost, pco_0 + c_base[j_0] * d_0))
          c_q0 <- ifelse(qv[pd] <= k_avail, prod_costs[vi[pd]], c_q0_fallback)

          gross_u <- const_elasticity_utility_integral_vec(pv[pd], qv[pd], eps, qv[pd], tq_s)
          dwls[vi[pd]] <- pmax(gross_u - (c_qstar - c_q0), 0.0)
        }
      } else if (any(valid_d)) {
        for (t in which(valid_d)) {
          res_t <- clear_step_single(
            c_base, k_base, cum_cap_base, cum_cost_base,
            q_res_all[t], p_obs_all[t], default_price_cap, eps
          )
          dwls[t] <- res_t$dwl
        }
      }
    }
  } else {
    comp_prices <- numeric(t_len)
    prod_costs <- numeric(t_len)
    infra_rents <- numeric(t_len)
    scarc_rents <- numeric(t_len)
    dwls <- numeric(t_len)
    any_dwl <- FALSE

    for (t in seq_len(t_len)) {
      fm <- data$fuel_price_multiplier[t]
      pcap <- if (data$has_price_cap[t]) data$price_cap[t] else default_price_cap
      eps <- if (data$has_elasticity[t]) data$demand_elasticity[t] else default_elasticity
      if (abs(fm - 1.0) <= 1e-15) {
        cs <- c_base; ks <- k_base; cc <- cum_cap_base; cco <- cum_cost_base
      } else {
        mc_t <- hr_d * (fp_d * fm) + vom_d + er_d * ep_d
        ord_t <- order(mc_t, seq_along(mc_t))
        pos_t <- ord_t[caps_d[ord_t] > 0.0]
        cs <- mc_t[pos_t]
        ks <- caps_d[pos_t]
        cc <- cumsum(ks)
        cco <- cumsum(cs * ks)
      }
      res_t <- clear_step_single(cs, ks, cc, cco, q_res_all[t], p_obs_all[t], pcap, eps)
      comp_prices[t] <- res_t$comp_price
      prod_costs[t] <- res_t$prod_cost
      infra_rents[t] <- res_t$ir
      scarc_rents[t] <- res_t$sr
      if (!is.null(res_t$dwl)) {
        any_dwl <- TRUE
        dwls[t] <- res_t$dwl
      }
    }
  }

  exp_all <- p_obs_all * q_res_all
  dr_all <- (p_obs_all - comp_prices) * q_res_all

  total_q <- sum(q_res_all)
  total_e <- sum(exp_all)
  total_pc <- sum(prod_costs)
  total_ir <- sum(infra_rents)
  total_sr <- sum(scarc_rents)
  total_dr <- sum(dr_all)
  w_obs_p <- if (abs(total_q) > 0.0) total_e / total_q else 0.0
  w_comp_p <- if (abs(total_q) > 0.0) sum(comp_prices * q_res_all) / total_q else 0.0
  w_lerner <- if (abs(total_e) > 0.0) total_dr / total_e else 0.0
  resid <- abs(total_e - (total_pc + total_ir + total_sr + total_dr))

  summary <- list(
    num_hours = as.integer(t_len),
    total_residual_energy_mwh = total_q,
    total_observed_expenditure = total_e,
    total_production_cost = total_pc,
    total_inframarginal_rent = total_ir,
    total_scarcity_rent = total_sr,
    total_oligopoly_rent = total_dr,
    weighted_observed_price = w_obs_p,
    weighted_competitive_price = w_comp_p,
    weighted_lerner_index = w_lerner,
    oligopoly_rent_mc_se = 0.0,
    decomposition_residual = resid,
    total_deadweight_loss = if (any_dwl) sum(dwls) else NULL,
    inference = bbw_inference(dr_all, exp_all, total_e, total_dr, w_lerner, 24L)
  )
  list(summary = summary, comp_prices = comp_prices)
}

# ---------------------------------------------------------------------------
# 2. Pivotal Supplier Index (PSI), RSI, HHI, Sheffrin OLS & Welch t-test
# ---------------------------------------------------------------------------
ols_with_robust_se <- function(x_vec, y_vec, clusters) {
  n <- length(y_vec)
  X <- cbind(1.0, x_vec)
  k <- 2L
  df_resid <- n - k
  XtX_inv <- solve(crossprod(X))
  beta <- as.vector(XtX_inv %*% crossprod(X, y_vec))
  resid <- y_vec - as.vector(X %*% beta)
  tss <- sum((y_vec - mean(y_vec))^2)
  rss <- sum(resid * resid)
  r2 <- if (tss > 0.0) 1.0 - rss / tss else 0.0

  ux <- X * resid
  gamma0 <- crossprod(ux)
  hc1_scale <- n / df_resid
  cov_hc1 <- XtX_inv %*% (hc1_scale * gamma0) %*% XtX_inv
  se_hc1 <- sqrt(max(cov_hc1[2L, 2L], 0.0))

  bw <- min(as.integer(floor(4.0 * ((n / 100.0)^(2.0 / 9.0)))), n - 1L)
  meat_hac <- gamma0
  if (bw >= 1L) {
    for (lag in seq_len(bw)) {
      w <- 1.0 - lag / (bw + 1.0)
      g_l <- crossprod(ux[(lag + 1L):n, , drop = FALSE], ux[seq_len(n - lag), , drop = FALSE])
      meat_hac <- meat_hac + w * (g_l + t(g_l))
    }
  }
  cov_hac <- XtX_inv %*% (hc1_scale * meat_hac) %*% XtX_inv
  se_hac <- sqrt(max(cov_hac[2L, 2L], 0.0))
  t_hac <- if (se_hac > 0.0) beta[2L] / se_hac else 0.0
  p_hac <- if (se_hac > 0.0) {
    2.0 * stats::pt(abs(t_hac), df = df_resid, lower.tail = FALSE)
  } else if (beta[2L] == 0.0) {
    1.0
  } else {
    0.0
  }

  scores <- rowsum(ux, clusters, reorder = FALSE)
  g_cl <- nrow(scores)
  if (g_cl >= 2L) {
    cr1_scale <- (g_cl / (g_cl - 1.0)) * ((n - 1.0) / df_resid)
    meat_cl <- cr1_scale * crossprod(scores)
    cov_cl <- XtX_inv %*% meat_cl %*% XtX_inv
    se_cl <- sqrt(max(cov_cl[2L, 2L], 0.0))
  } else {
    se_cl <- NULL
  }

  list(
    slope = beta[2L],
    se_hc1 = se_hc1,
    se_hac = se_hac,
    se_cl = se_cl,
    p_hac = p_hac,
    r2 = r2
  )
}

solve_pivotal <- function(data, derated, rsi_warning = 1.10, joint_k = 3L, run_permutation = FALSE) {
  n_firms <- data$num_firms
  disp_mask <- !data$is_must_take
  unit_caps <- if (derated) (1.0 - data$efor) * data$capacity_mw else data$capacity_mw

  firm_caps <- numeric(n_firms)
  if (any(disp_mask)) {
    tmp <- rowsum(unit_caps[disp_mask], data$firm_ids[disp_mask], reorder = FALSE)
    firm_caps[as.integer(rownames(tmp))] <- tmp[, 1L]
  }
  tot_cap <- sum(firm_caps)
  shares <- if (tot_cap > 0.0) firm_caps / tot_cap else numeric(n_firms)
  cap_hhi <- 10000.0 * sum(shares * shares)

  net_caps <- pmax(firm_caps - data$firm_forward_mw, 0.0)
  net_tot <- sum(net_caps)
  net_shares <- if (net_tot > 0.0) net_caps / net_tot else numeric(n_firms)
  net_hhi <- 10000.0 * sum(net_shares * net_shares)

  strat_mask <- if (any(data$firm_is_strategic)) data$firm_is_strategic else rep(TRUE, n_firms)
  max_strat_cap <- max(firm_caps[strat_mask])
  max_strat_net_cap <- max(net_caps[strat_mask])
  strat_sorted <- sort(firm_caps[strat_mask], decreasing = TRUE)
  top_k_sum <- sum(strat_sorted[seq_len(min(as.integer(joint_k), length(strat_sorted)))])

  q_res <- data$residual_demand_mw
  pos <- q_res > 0.0
  n_pos <- as.integer(sum(pos))
  n_nonpos <- as.integer(data$num_hours - n_pos)

  full_rsi <- rep(NA_real_, data$num_hours)

  if (n_pos > 0L) {
    q_pos <- q_res[pos]
    market_rsi_pos <- (tot_cap - max_strat_cap) / q_pos
    market_rsi_net_pos <- (tot_cap - max_strat_net_cap) / q_pos
    joint_k_rsi_pos <- (tot_cap - top_k_sum) / q_pos
    full_rsi[pos] <- market_rsi_pos

    mean_rsi <- mean(market_rsi_pos)
    std_rsi <- if (n_pos > 1L) stats::sd(market_rsi_pos) else 0.0
    lw_rsi <- sum(market_rsi_pos * q_pos) / sum(q_pos)
    min_rsi <- min(market_rsi_pos)
    qv <- stats::quantile(
      market_rsi_pos,
      probs = c(0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99),
      type = 7,
      names = FALSE
    )
    quantiles <- list(
      p01 = qv[1L], p05 = qv[2L], p10 = qv[3L], p25 = qv[4L], p50 = qv[5L],
      p75 = qv[6L], p90 = qv[7L], p95 = qv[8L], p99 = qv[9L]
    )
    sh_lt_1 <- mean(market_rsi_pos < 1.0)
    sh_lt_warn <- mean(market_rsi_pos < rsi_warning)
    sh_net_lt_1 <- mean(market_rsi_net_pos < 1.0)
    sh_joint_k <- mean(joint_k_rsi_pos < 1.0)

    # Exact per-firm pivotal hours: count(q_pos > tot_cap - firm_caps[f]).
    q_sorted <- sort(q_pos)
    firm_piv_hours <- as.integer(n_pos - findInterval(tot_cap - firm_caps, q_sorted, left.open = FALSE))

    p_pos <- data$observed_price[pos]
    cl_pos <- data$hours[pos] %/% 24L
    if (n_pos >= 3L && stats::var(market_rsi_pos) > 1e-20) {
      ols <- ols_with_robust_se(market_rsi_pos, p_pos, cl_pos)
    } else {
      ols <- list(slope = NULL, se_hc1 = NULL, se_hac = NULL, se_cl = NULL, p_hac = NULL, r2 = NULL)
    }

    tight <- market_rsi_pos < rsi_warning
    p_t <- p_pos[tight]
    p_u <- p_pos[!tight]
    mt <- if (length(p_t) > 0L) mean(p_t) else NULL
    mu <- if (length(p_u) > 0L) mean(p_u) else NULL
    prem <- if (!is.null(mt) && !is.null(mu)) mt - mu else NULL
    if (length(p_t) >= 2L && length(p_u) >= 2L) {
      v1 <- stats::var(p_t) / length(p_t)
      v2 <- stats::var(p_u) / length(p_u)
      denom <- v1 + v2
      if (denom > 0.0) {
        t_val <- prem / sqrt(denom)
        df_ws <- max(1.0, (denom * denom) / ((v1 * v1) / (length(p_t) - 1.0) + (v2 * v2) / (length(p_u) - 1.0)))
        p_val <- 2.0 * stats::pt(abs(t_val), df = df_ws, lower.tail = FALSE)
      } else {
        t_val <- 0.0
        p_val <- if (prem == 0.0) 1.0 else 0.0
      }
    } else {
      t_val <- NULL
      p_val <- NULL
    }

    perm_p <- NULL
    if (isTRUE(run_permutation) && length(p_t) >= 1L && length(p_t) < n_pos) {
      obs_d <- abs(if (is.null(prem)) 0.0 else prem)
      tot_sum <- sum(p_pos)
      k_s <- length(p_t)
      u_s <- n_pos - k_s
      exceed <- 0L
      tol_p <- 1e-12 * (1.0 + obs_d)
      for (r in seq_len(1000L)) {
        idx_s <- sample.int(n_pos, size = k_s, replace = FALSE)
        st <- sum(p_pos[idx_s])
        if (abs(st / k_s - (tot_sum - st) / u_s) + tol_p >= obs_d) {
          exceed <- exceed + 1L
        }
      }
      perm_p <- (exceed + 1.0) / 1001.0
    }

    diag <- list(
      sheffrin_rsi_slope = ols$slope,
      sheffrin_rsi_hc1_se = ols$se_hc1,
      sheffrin_rsi_hac_se = ols$se_hac,
      sheffrin_rsi_cluster_se = ols$se_cl,
      sheffrin_rsi_hac_p_value = ols$p_hac,
      sheffrin_r_squared = ols$r2,
      mean_price_tight_hours = mt,
      mean_price_unconstrained_hours = mu,
      tight_price_premium = prem,
      welch_t_stat = t_val,
      welch_p_value = p_val,
      permutation_p_value = perm_p
    )
  } else {
    mean_rsi <- NULL; std_rsi <- NULL; lw_rsi <- NULL; min_rsi <- NULL; quantiles <- NULL
    sh_lt_1 <- 0.0; sh_lt_warn <- 0.0; sh_net_lt_1 <- 0.0; sh_joint_k <- 0.0
    firm_piv_hours <- integer(n_firms)
    diag <- stats::setNames(list(), character(0L))
  }

  summary <- list(
    total_hours = as.integer(data$num_hours),
    positive_demand_hours = n_pos,
    non_positive_demand_hours = n_nonpos,
    mean_market_rsi = mean_rsi,
    std_market_rsi = std_rsi,
    load_weighted_market_rsi = lw_rsi,
    min_market_rsi = min_rsi,
    market_rsi_quantiles = quantiles,
    share_hours_rsi_below_1 = sh_lt_1,
    share_hours_rsi_below_warning = sh_lt_warn,
    share_hours_net_rsi_below_1 = sh_net_lt_1,
    share_hours_joint_k_pivotal = sh_joint_k,
    capacity_hhi = cap_hhi,
    mean_net_capacity_hhi = net_hhi,
    diagnostics = diag
  )
  list(summary = summary, full_rsi = full_rsi, firm_piv_hours = firm_piv_hours)
}

# ---------------------------------------------------------------------------
# 3a. Single-node multi-unit Cournot-Nash via damped water-filling
# ---------------------------------------------------------------------------
build_supply_segs <- function(c1, c2, cap) {
  pos <- cap > 0.0
  c1 <- c1[pos]; c2 <- c2[pos]; cap <- cap[pos]
  n <- length(c1)
  if (n == 0L) {
    return(list(ps = numeric(0L), qls = numeric(0L), qrs = numeric(0L), sls = numeric(0L), k_tot = 0.0, n = 0L))
  }
  k_tot <- sum(cap)
  if (all(c2 == 0.0)) {
    ord <- order(c1, seq_len(n))
    c_s <- c1[ord]
    k_s <- cap[ord]
    ps <- numeric(n); qls <- numeric(n); qrs <- numeric(n)
    g <- 0L
    cur_q <- 0.0
    i <- 1L
    while (i <= n) {
      p <- c_s[i]
      ql <- cur_q
      jmp <- k_s[i]
      i <- i + 1L
      while (i <= n && abs(c_s[i] - p) <= 1e-13 * (1.0 + abs(p))) {
        jmp <- jmp + k_s[i]
        i <- i + 1L
      }
      g <- g + 1L
      cur_q <- ql + jmp
      ps[g] <- p; qls[g] <- ql; qrs[g] <- cur_q
    }
    return(list(
      ps = ps[seq_len(g)], qls = qls[seq_len(g)], qrs = qrs[seq_len(g)],
      sls = numeric(g), k_tot = k_tot, n = g
    ))
  }

  # General piecewise-linear supply curve (c2 >= 0)
  n_ev <- sum(c2 == 0.0) + 2L * sum(c2 > 0.0)
  ev_p <- numeric(n_ev); ev_jmp <- numeric(n_ev); ev_ds <- numeric(n_ev)
  ptr <- 0L
  for (i in seq_len(n)) {
    if (c2[i] == 0.0) {
      ptr <- ptr + 1L
      ev_p[ptr] <- c1[i]; ev_jmp[ptr] <- cap[i]; ev_ds[ptr] <- 0.0
    } else {
      inv <- 1.0 / c2[i]
      ptr <- ptr + 1L
      ev_p[ptr] <- c1[i]; ev_jmp[ptr] <- 0.0; ev_ds[ptr] <- inv
      ptr <- ptr + 1L
      ev_p[ptr] <- c1[i] + c2[i] * cap[i]; ev_jmp[ptr] <- 0.0; ev_ds[ptr] <- -inv
    }
  }
  ord <- order(ev_p)
  ev_p <- ev_p[ord]; ev_jmp <- ev_jmp[ord]; ev_ds <- ev_ds[ord]

  ps <- numeric(n_ev); qls <- numeric(n_ev); qrs <- numeric(n_ev); sls <- numeric(n_ev)
  g <- 0L; cur_q <- 0.0; cur_sl <- 0.0; prev_p <- NULL
  i <- 1L
  while (i <= n_ev) {
    p <- ev_p[i]
    if (!is.null(prev_p)) cur_q <- cur_q + cur_sl * (p - prev_p)
    ql <- cur_q
    jmp <- 0.0; ds <- 0.0
    while (i <= n_ev && abs(ev_p[i] - p) <= 1e-13 * (1.0 + abs(p))) {
      jmp <- jmp + ev_jmp[i]
      ds <- ds + ev_ds[i]
      i <- i + 1L
    }
    cur_q <- ql + jmp
    cur_sl <- max(cur_sl + ds, 0.0)
    g <- g + 1L
    ps[g] <- p; qls[g] <- ql; qrs[g] <- cur_q; sls[g] <- cur_sl
    prev_p <- p
  }
  list(
    ps = ps[seq_len(g)], qls = qls[seq_len(g)], qrs = qrs[seq_len(g)],
    sls = sls[seq_len(g)], k_tot = k_tot, n = g
  )
}

waterfill_qty <- function(ps, qls, qrs, sls, k_tot, n_seg, a_eff, inv_slope, slope_mr) {
  if (n_seg == 0L || a_eff <= 0.0) return(0.0)
  if (n_seg == 1L && sls[1L] == 0.0) {
    qd <- (a_eff - ps[1L]) * inv_slope
    if (qd <= 0.0) return(0.0)
    if (qd <= k_tot) return(qd)
    return(k_tot)
  }
  for (s in seq_len(n_seg)) {
    pk <- ps[s]
    qd <- (a_eff - pk) * inv_slope
    if (qd <= qls[s]) return(qls[s])
    if (qd <= qrs[s]) return(if (qd > 0.0) qd else 0.0)
    if (s < n_seg) {
      qd_next <- (a_eff - ps[s + 1L]) * inv_slope
      if (qd_next < qls[s + 1L]) {
        sl_a <- sls[s]
        mu <- (a_eff * inv_slope + sl_a * pk - qrs[s]) / (sl_a + inv_slope)
        return(qrs[s] + sl_a * (mu - pk))
      }
    }
  }
  k_tot
}

waterfill_full <- function(seg, a_eff, slope_mr) {
  n_seg <- seg$n
  if (n_seg == 0L || a_eff <= 0.0) return(c(0.0, 0.0))
  ps <- seg$ps; qls <- seg$qls; qrs <- seg$qrs; sls <- seg$sls
  inv <- 1.0 / slope_mr
  for (s in seq_len(n_seg)) {
    pk <- ps[s]; ql <- qls[s]; qr <- qrs[s]
    qd <- (a_eff - pk) * inv
    if (qd <= ql) return(c(a_eff - slope_mr * ql, ql))
    if (qd <= qr) return(c(pk, if (qd > 0.0) qd else 0.0))
    if (s < n_seg && (a_eff - ps[s + 1L]) * inv < qls[s + 1L]) {
      sl_a <- sls[s]
      mu <- (a_eff * inv + sl_a * pk - qr) / (sl_a + inv)
      return(c(mu, qr + sl_a * (mu - pk)))
    }
  }
  c(a_eff - slope_mr * seg$k_tot, seg$k_tot)
}

solve_cournot_single_node <- function(data, a, b, tol = 1e-11, max_iter = 10000L, damping = 0.35) {
  g <- data$num_units
  n_firms <- data$num_firms
  c1_all <- data$base_c1
  c2_all <- data$c2
  cap_all <- data$capacity_mw
  fids <- data$firm_ids
  fw_mw <- data$firm_forward_mw
  is_strat_u <- (!data$is_must_take) & data$firm_is_strategic[fids]

  firm_uidx <- vector("list", n_firms)
  firm_segs <- vector("list", n_firms)
  active_firms <- integer(0L)
  for (f in seq_len(n_firms)) {
    idx <- which(is_strat_u & (fids == f))
    firm_uidx[[f]] <- idx
    if (length(idx) > 0L) {
      firm_segs[[f]] <- build_supply_segs(c1_all[idx], c2_all[idx], cap_all[idx])
      active_firms <- c(active_firms, f)
    }
  }
  fringe_idx <- which(!is_strat_u)
  has_fringe <- length(fringe_idx) > 0L
  fringe_segs <- if (has_fringe) {
    build_supply_segs(c1_all[fringe_idx], c2_all[fringe_idx], cap_all[fringe_idx])
  } else {
    NULL
  }

  # Flatten firm segment lists for minimal overhead in inner Gauss-Seidel loop.
  n_act <- length(active_firms)
  act_ps <- vector("list", n_act); act_qls <- vector("list", n_act)
  act_qrs <- vector("list", n_act); act_sls <- vector("list", n_act)
  act_kt <- numeric(n_act); act_ns <- integer(n_act); act_fw <- numeric(n_act)
  for (k in seq_len(n_act)) {
    f <- active_firms[k]
    sg <- firm_segs[[f]]
    act_ps[[k]] <- sg$ps; act_qls[[k]] <- sg$qls; act_qrs[[k]] <- sg$qrs
    act_sls[[k]] <- sg$sls; act_kt[k] <- sg$k_tot; act_ns[k] <- sg$n
    act_fw[k] <- fw_mw[f]
  }

  firm_q_act <- numeric(n_act)
  fringe_q <- 0.0
  total_q <- 0.0
  slope_mr <- 2.0 * b
  inv_mr <- 1.0 / slope_mr
  inv_b <- 1.0 / b
  alpha <- min(damping, 1.0)
  oma <- 1.0 - alpha
  stop_tol <- tol * 0.1 * alpha / (1.0 + b * max(n_firms, 1L))

  iters <- 0L
  while (iters < max_iter) {
    max_chg <- 0.0
    for (k in seq_len(n_act)) {
      old_qf <- firm_q_act[k]
      a_eff <- a - b * (total_q - old_qf - act_fw[k])
      q_br <- waterfill_qty(
        act_ps[[k]], act_qls[[k]], act_qrs[[k]], act_sls[[k]],
        act_kt[k], act_ns[k], a_eff, inv_mr, slope_mr
      )
      new_qf <- oma * old_qf + alpha * q_br
      d <- abs(new_qf - old_qf)
      if (d > max_chg) max_chg <- d
      total_q <- total_q + (new_qf - old_qf)
      firm_q_act[k] <- new_qf
    }
    if (has_fringe) {
      a_eff <- a - b * (total_q - fringe_q)
      q_br <- waterfill_qty(
        fringe_segs$ps, fringe_segs$qls, fringe_segs$qrs, fringe_segs$sls,
        fringe_segs$k_tot, fringe_segs$n, a_eff, inv_b, b
      )
      new_fr <- oma * fringe_q + alpha * q_br
      d <- abs(new_fr - fringe_q)
      if (d > max_chg) max_chg <- d
      total_q <- total_q + (new_fr - fringe_q)
      fringe_q <- new_fr
    }
    iters <- iters + 1L
    if (max_chg <= stop_tol) break
  }

  firm_q <- numeric(n_firms)
  if (n_act > 0L) firm_q[active_firms] <- firm_q_act

  # Allocate exact unit quantities consistent with equilibrium marginal revenue mu_f.
  q_u <- numeric(g)
  allocate_group <- function(idx, mu_val, q_star) {
    t_mu <- 1e-12 * (1.0 + abs(mu_val))
    alloc <- 0.0
    ties <- integer(0L)
    for (i in idx) {
      if (c2_all[i] > 0.0) {
        qi <- if (mu_val > c1_all[i]) min((mu_val - c1_all[i]) / c2_all[i], cap_all[i]) else 0.0
        q_u[i] <<- qi
        alloc <- alloc + qi
      } else if (mu_val > c1_all[i] + t_mu) {
        q_u[i] <<- cap_all[i]
        alloc <- alloc + cap_all[i]
      } else if (abs(mu_val - c1_all[i]) <= t_mu) {
        ties <- c(ties, i)
      }
    }
    rem <- max(q_star - alloc, 0.0)
    for (i in ties) {
      d <- min(rem, cap_all[i])
      q_u[i] <<- d
      rem <- rem - d
    }
  }

  for (f in active_firms) {
    a_eff <- a - b * (total_q - firm_q[f] - fw_mw[f])
    res <- waterfill_full(firm_segs[[f]], a_eff, slope_mr)
    allocate_group(firm_uidx[[f]], res[1L], res[2L])
  }
  if (has_fringe) {
    a_eff <- a - b * (total_q - fringe_q)
    res <- waterfill_full(fringe_segs, a_eff, b)
    allocate_group(fringe_idx, res[1L], res[2L])
  }

  q_tot <- sum(q_u)
  p_clear <- a - b * q_tot

  scatter_sum <- function(vals, grp) {
    out <- numeric(n_firms)
    if (length(vals) > 0L) {
      tmp <- rowsum(vals, grp, reorder = FALSE)
      out[as.integer(rownames(tmp))] <- tmp[, 1L]
    }
    out
  }

  fq_exact <- scatter_sum(q_u, fids)
  fq_strat <- scatter_sum(q_u[is_strat_u], fids[is_strat_u])

  mr_u <- ifelse(is_strat_u, p_clear - b * (fq_strat[fids] - fw_mw[fids]), p_clear)
  mc_u <- c1_all + c2_all * q_u
  lam_u <- pmax(mr_u - mc_u, 0.0)
  kkt <- max(
    max(abs(pmin(q_u, mc_u + lam_u - mr_u))),
    max(abs(pmin(lam_u, cap_all - q_u)))
  )

  f_cost <- scatter_sum(c1_all * q_u + 0.5 * c2_all * q_u * q_u, fids)
  f_mcq <- scatter_sum(mc_u * q_u, fids)
  f_rev <- p_clear * fq_exact
  f_prof <- f_rev - f_cost
  f_share <- if (q_tot > 0.0) fq_exact / q_tot else numeric(n_firms)
  w_lerner <- 0.0
  if (p_clear > 0.0) {
    act_l <- fq_exact > 1e-12
    if (any(act_l)) {
      wmc <- f_mcq[act_l] / fq_exact[act_l]
      w_lerner <- sum(f_share[act_l] * ((p_clear - wmc) / p_clear))
    }
  }

  cs <- 0.5 * b * q_tot * q_tot
  ps <- sum(f_prof)

  list(
    summary = list(
      hub_price = p_clear,
      load_weighted_price = p_clear,
      total_quantity_mw = q_tot,
      total_production_cost = sum(f_cost),
      total_consumer_surplus = cs,
      total_producer_surplus = ps,
      total_congestion_rent = 0.0,
      total_welfare = cs + ps,
      output_hhi = 10000.0 * sum(f_share * f_share),
      weighted_lerner_index = w_lerner,
      kkt_residual = kkt,
      iterations = as.integer(iters),
      converged = kkt <= tol
    ),
    firm_quantities_mw = fq_exact,
    firm_profits = f_prof
  )
}

# ---------------------------------------------------------------------------
# 3b. Canonical 3-bus transmission-constrained Cournot (Lemke LCP)
# ---------------------------------------------------------------------------
solve_lcp_lemke <- function(M, q, max_pivots = 5000L, piv_tol = 1e-13) {
  n <- length(q)
  if (all(q >= -1e-14)) {
    z <- numeric(n)
    res <- max(abs(pmin(z, q)))
    return(list(z = z, kkt = res, iterations = 0L))
  }

  # 1-based tableau: w = 1..n, z = (n+1)..(2n), z0 = 2n+1, rhs = 2n+2
  col_z0 <- 2L * n + 1L
  col_rhs <- 2L * n + 2L
  tab <- matrix(0.0, nrow = n, ncol = col_rhs)
  tab[, seq_len(n)] <- diag(n)
  tab[, (n + 1L):(2L * n)] <- -M
  tab[, col_z0] <- -1.0
  tab[, col_rhs] <- q
  basis <- seq_len(n)

  pivot <- function(row, col) {
    tab[row, ] <<- tab[row, ] / tab[row, col]
    factors <- tab[, col]
    factors[row] <- 0.0
    tab <<- tab - outer(factors, tab[row, ])
    basis[row] <<- col
  }
  next_comp <- function(var) {
    if (var <= n) var + n else var - n
  }

  leave <- which.min(tab[, col_rhs])
  enter <- col_z0
  dropped <- basis[leave]
  pivot(leave, enter)
  pivots <- 1L

  while (pivots < max_pivots) {
    if (dropped == col_z0) break
    enter <- next_comp(dropped)
    col_v <- tab[, enter]
    cands <- which(col_v > piv_tol)
    if (length(cands) == 0L) stop("Lemke ray termination encountered")
    ratios <- tab[cands, col_rhs] / col_v[cands]
    min_r <- min(ratios)
    tied <- cands[ratios <= min_r + 1e-12 * (1.0 + abs(min_r))]
    if (length(tied) > 1L) {
      for (c_idx in seq_len(n)) {
        vals <- tab[tied, c_idx] / col_v[tied]
        mv <- min(vals)
        tied <- tied[vals <= mv + 1e-12 * (1.0 + abs(mv))]
        if (length(tied) == 1L) break
      }
    }
    leave <- tied[1L]
    dropped <- basis[leave]
    pivot(leave, enter)
    pivots <- pivots + 1L
  }

  z <- numeric(n)
  for (r_idx in seq_len(n)) {
    var <- basis[r_idx]
    if (var > n && var <= 2L * n) {
      z[var - n] <- max(0.0, tab[r_idx, col_rhs])
    }
  }
  w <- as.vector(M %*% z) + q
  res <- max(abs(pmin(z, w)))
  list(z = z, kkt = res, iterations = pivots)
}

solve_canonical_3bus_parity <- function() {
  a_n <- c(100.0, 140.0, 120.0)
  b_n <- c(0.5, 0.5, 0.5)
  # (from_bus, to_bus, reactance, flow_limit), 1-based bus IDs
  from_b <- c(1L, 2L, 1L)
  to_b <- c(2L, 3L, 3L)
  x_l <- c(0.1, 0.1, 0.1)
  f_lims <- c(15.0, 50.0, 50.0)
  n_bus <- 3L; l_cnt <- 3L; slack <- 1L

  B_red <- matrix(0.0, nrow = 2L, ncol = 2L)
  for (li in seq_len(l_cnt)) {
    fo <- from_b[li]; to <- to_b[li]; bl <- 1.0 / x_l[li]
    if (fo != slack) B_red[fo - 1L, fo - 1L] <- B_red[fo - 1L, fo - 1L] + bl
    if (to != slack) B_red[to - 1L, to - 1L] <- B_red[to - 1L, to - 1L] + bl
    if (fo != slack && to != slack) {
      B_red[fo - 1L, to - 1L] <- B_red[fo - 1L, to - 1L] - bl
      B_red[to - 1L, fo - 1L] <- B_red[to - 1L, fo - 1L] - bl
    }
  }
  H <- matrix(0.0, nrow = l_cnt, ncol = n_bus)
  for (rn in 1:2) {
    bus <- rn + 1L
    e <- numeric(2L); e[rn] <- 1.0
    delta <- solve(B_red, e)
    for (li in seq_len(l_cnt)) {
      do <- if (from_b[li] != slack) delta[from_b[li] - 1L] else 0.0
      dd <- if (to_b[li] != slack) delta[to_b[li] - 1L] else 0.0
      H[li, bus] <- (do - dd) / x_l[li]
    }
  }

  u_firm <- c(1L, 2L, 2L)
  u_node <- c(1L, 2L, 3L)
  u_cap <- c(200.0, 200.0, 150.0)
  u_c1 <- c(15.0, 35.0, 30.0)
  u_c2 <- c(0.05, 0.05, 0.05)
  g <- 3L; n_firms <- 2L

  solve_poolco_or_dcopf <- function(strategic) {
    b_agg <- 1.0 / sum(1.0 / b_n)
    a_bar <- b_agg * sum(a_n / b_n)
    h_bar <- b_agg * as.vector(H %*% (1.0 / b_n))
    Ht <- H - outer(h_bar, rep(1.0, n_bus))
    d0 <- as.vector(Ht %*% (a_n / b_n))
    Sigma <- Ht %*% diag(1.0 / b_n) %*% t(Ht)
    W <- Ht[, u_node, drop = FALSE]

    dim_m <- 2L * g + 2L * l_cnt
    M <- matrix(0.0, nrow = dim_m, ncol = dim_m)
    r <- numeric(dim_m)
    M_qq <- matrix(b_agg, nrow = g, ncol = g)
    if (strategic) {
      for (i in seq_len(g)) {
        for (j in seq_len(g)) {
          if (u_firm[i] == u_firm[j]) M_qq[i, j] <- M_qq[i, j] + b_agg
        }
      }
    }
    diag(M_qq) <- diag(M_qq) + u_c2
    ig <- seq_len(g)
    ilam <- (g + 1L):(2L * g)
    imup <- (2L * g + 1L):(2L * g + l_cnt)
    imum <- (2L * g + l_cnt + 1L):dim_m

    M[ig, ig] <- M_qq
    M[cbind(ig, ilam)] <- 1.0
    M[cbind(ilam, ig)] <- -1.0
    M[ig, imup] <- t(W)
    M[ig, imum] <- -t(W)
    M[imup, ig] <- -W
    M[imum, ig] <- W
    M[imup, imup] <- Sigma
    M[imup, imum] <- -Sigma
    M[imum, imup] <- -Sigma
    M[imum, imum] <- Sigma

    r[ig] <- u_c1 - a_bar
    r[ilam] <- u_cap
    r[imup] <- f_lims + d0
    r[imum] <- f_lims - d0

    sol <- solve_lcp_lemke(M, r)
    z <- sol$z
    q_v <- z[ig]
    mu_p <- z[imup]
    mu_m <- z[imum]
    omega <- as.vector(t(H) %*% (mu_p - mu_m))
    p_hub <- b_agg * (sum((a_n + omega) / b_n) - sum(q_v))
    p_n <- p_hub - omega
    d_n <- (a_n - p_n) / b_n
    cs <- 0.5 * sum(b_n * d_n * d_n)
    cong <- sum((mu_p + mu_m) * f_lims)

    f_q <- numeric(n_firms); f_rev <- numeric(n_firms)
    f_cost <- numeric(n_firms); f_mcq <- numeric(n_firms)
    for (i in seq_len(g)) {
      f <- u_firm[i]
      f_q[f] <- f_q[f] + q_v[i]
      f_rev[f] <- f_rev[f] + p_n[u_node[i]] * q_v[i]
      f_cost[f] <- f_cost[f] + u_c1[i] * q_v[i] + 0.5 * u_c2[i] * q_v[i]^2
      f_mcq[f] <- f_mcq[f] + (u_c1[i] + u_c2[i] * q_v[i]) * q_v[i]
    }
    ps <- sum(f_rev - f_cost)
    q_tot <- sum(q_v)
    sh <- f_q / q_tot
    pos_f <- f_q > 1e-12
    wl <- if (any(pos_f)) sum(sh[pos_f] * ((f_rev[pos_f] - f_mcq[pos_f]) / f_rev[pos_f])) else 0.0

    list(
      hub_price = p_hub,
      load_weighted_price = sum(p_n * d_n) / sum(d_n),
      total_quantity_mw = q_tot,
      total_production_cost = sum(f_cost),
      total_consumer_surplus = cs,
      total_producer_surplus = ps,
      total_congestion_rent = cong,
      total_welfare = cs + ps + cong,
      output_hhi = 10000.0 * sum(sh * sh),
      weighted_lerner_index = wl,
      kkt_residual = sol$kkt,
      iterations = sol$iterations
    )
  }

  solve_bilateral <- function() {
    off_s <- 0L
    off_q <- n_firms * n_bus
    off_lam <- off_q + g
    off_thp <- off_lam + g
    off_thm <- off_thp + n_firms
    off_mup <- off_thm + n_firms
    off_mum <- off_mup + l_cnt
    dim_m <- off_mum + l_cnt
    M <- matrix(0.0, nrow = dim_m, ncol = dim_m)
    r <- numeric(dim_m)

    for (f in seq_len(n_firms)) {
      for (n in seq_len(n_bus)) {
        row <- off_s + (f - 1L) * n_bus + n
        for (gf in seq_len(n_firms)) {
          M[row, off_s + (gf - 1L) * n_bus + n] <- if (gf == f) 2.0 * b_n[n] else b_n[n]
        }
        M[row, off_thp + f] <- 1.0
        M[row, off_thm + f] <- -1.0
        for (li in seq_len(l_cnt)) {
          M[row, off_mup + li] <- -H[li, n]
          M[row, off_mum + li] <- H[li, n]
        }
        r[row] <- -a_n[n]
      }
    }
    for (i in seq_len(g)) {
      rq <- off_q + i
      rl <- off_lam + i
      f <- u_firm[i]
      ni <- u_node[i]
      M[rq, rq] <- u_c2[i]
      M[rq, rl] <- 1.0
      M[rq, off_thp + f] <- -1.0
      M[rq, off_thm + f] <- 1.0
      for (li in seq_len(l_cnt)) {
        M[rq, off_mup + li] <- H[li, ni]
        M[rq, off_mum + li] <- -H[li, ni]
      }
      r[rq] <- u_c1[i]
      M[rl, rq] <- -1.0
      r[rl] <- u_cap[i]
    }
    for (f in seq_len(n_firms)) {
      rp <- off_thp + f
      rm <- off_thm + f
      for (i in seq_len(g)) {
        if (u_firm[i] == f) {
          M[rp, off_q + i] <- 1.0
          M[rm, off_q + i] <- -1.0
        }
      }
      for (n in seq_len(n_bus)) {
        M[rp, off_s + (f - 1L) * n_bus + n] <- -1.0
        M[rm, off_s + (f - 1L) * n_bus + n] <- 1.0
      }
    }
    for (li in seq_len(l_cnt)) {
      rp <- off_mup + li
      rm <- off_mum + li
      for (i in seq_len(g)) {
        M[rp, off_q + i] <- M[rp, off_q + i] - H[li, u_node[i]]
        M[rm, off_q + i] <- M[rm, off_q + i] + H[li, u_node[i]]
      }
      for (f in seq_len(n_firms)) {
        for (n in seq_len(n_bus)) {
          col_sn <- off_s + (f - 1L) * n_bus + n
          M[rp, col_sn] <- M[rp, col_sn] + H[li, n]
          M[rm, col_sn] <- M[rm, col_sn] - H[li, n]
        }
      }
      r[rp] <- f_lims[li]
      r[rm] <- f_lims[li]
    }

    sol <- solve_lcp_lemke(M, r)
    z <- sol$z
    s_mat <- matrix(z[(off_s + 1L):off_q], nrow = n_firms, ncol = n_bus, byrow = TRUE)
    q_v <- z[(off_q + 1L):off_lam]
    mu_p <- z[(off_mup + 1L):off_mum]
    mu_m <- z[(off_mum + 1L):dim_m]
    omega <- as.vector(t(H) %*% (mu_p - mu_m))
    d_n <- colSums(s_mat)
    p_n <- a_n - b_n * d_n
    cs <- 0.5 * sum(b_n * d_n * d_n)
    cong <- sum((mu_p + mu_m) * f_lims)

    f_q <- numeric(n_firms); f_cost <- numeric(n_firms)
    f_mcq <- numeric(n_firms); f_wgen <- numeric(n_firms)
    for (i in seq_len(g)) {
      f <- u_firm[i]
      f_q[f] <- f_q[f] + q_v[i]
      f_cost[f] <- f_cost[f] + u_c1[i] * q_v[i] + 0.5 * u_c2[i] * q_v[i]^2
      f_mcq[f] <- f_mcq[f] + (u_c1[i] + u_c2[i] * q_v[i]) * q_v[i]
      f_wgen[f] <- f_wgen[f] + omega[u_node[i]] * q_v[i]
    }
    net_rev <- vapply(seq_len(n_firms), function(f) {
      sum((p_n + omega) * s_mat[f, ]) - f_wgen[f]
    }, numeric(1L))
    ps <- sum(net_rev - f_cost)
    q_tot <- sum(d_n)
    sh <- f_q / q_tot
    pos_f <- f_q > 1e-12
    wl <- if (any(pos_f)) sum(sh[pos_f] * ((net_rev[pos_f] - f_mcq[pos_f]) / net_rev[pos_f])) else 0.0

    list(
      hub_price = p_n[slack],
      load_weighted_price = sum(p_n * d_n) / q_tot,
      total_quantity_mw = q_tot,
      total_production_cost = sum(f_cost),
      total_consumer_surplus = cs,
      total_producer_surplus = ps,
      total_congestion_rent = cong,
      total_welfare = cs + ps + cong,
      output_hhi = 10000.0 * sum(sh * sh),
      weighted_lerner_index = wl,
      kkt_residual = sol$kkt,
      iterations = sol$iterations
    )
  }

  list(
    ptdf_line0_bus1 = H[1L, 2L],
    poolco = solve_poolco_or_dcopf(TRUE),
    competitive_dcopf = solve_poolco_or_dcopf(FALSE),
    bilateral = solve_bilateral()
  )
}

# ---------------------------------------------------------------------------
# 4. Klemperer-Meyer (1989) / Green-Newbery (1992) asymmetric SFE (RK45)
# ---------------------------------------------------------------------------
rk45_dormand_prince <- function(rhs, p_start, p_end, s0, rtol = 1e-12, atol = 1e-12, max_steps = 100000L) {
  dir <- if (p_end >= p_start) 1.0 else -1.0
  p <- p_start
  s <- s0
  n <- length(s0)
  h <- dir * min(0.5, abs(p_end - p_start) / 10.0)
  k1 <- rhs(p, s)

  steps <- 0L
  while (dir * (p_end - p) > 1e-15 * (1.0 + abs(p_end))) {
    if (steps >= max_steps) stop("RK45 exceeded max_steps")
    if (dir * (p + h - p_end) > 0.0) h <- p_end - p

    k2 <- rhs(p + (1.0 / 5.0) * h, s + h * (1.0 / 5.0) * k1)
    k3 <- rhs(p + (3.0 / 10.0) * h, s + h * ((3.0 / 40.0) * k1 + (9.0 / 40.0) * k2))
    k4 <- rhs(p + (4.0 / 5.0) * h, s + h * ((44.0 / 45.0) * k1 + (-56.0 / 15.0) * k2 + (32.0 / 9.0) * k3))
    k5 <- rhs(p + (8.0 / 9.0) * h, s + h * (
      (19372.0 / 6561.0) * k1 + (-25360.0 / 2187.0) * k2 +
        (64448.0 / 6561.0) * k3 + (-212.0 / 729.0) * k4
    ))
    k6 <- rhs(p + h, s + h * (
      (9017.0 / 3168.0) * k1 + (-355.0 / 33.0) * k2 +
        (46732.0 / 5247.0) * k3 + (49.0 / 176.0) * k4 + (-5103.0 / 18656.0) * k5
    ))

    s_new <- s + h * (
      (35.0 / 384.0) * k1 + (500.0 / 1113.0) * k3 +
        (125.0 / 192.0) * k4 + (-2187.0 / 6784.0) * k5 + (11.0 / 84.0) * k6
    )
    k7 <- rhs(p + h, s_new)

    err_vec <- h * (
      (71.0 / 57600.0) * k1 + (-71.0 / 16695.0) * k3 + (71.0 / 1920.0) * k4 +
        (-17253.0 / 339200.0) * k5 + (22.0 / 525.0) * k6 + (-1.0 / 40.0) * k7
    )
    scale_vec <- atol + rtol * pmax(abs(s), abs(s_new))
    err <- sqrt(sum((err_vec / scale_vec)^2) / n)

    if (is.finite(err) && err <= 1.0) {
      p <- p + h
      s <- s_new
      k1 <- k7
      steps <- steps + 1L
      factor <- if (err == 0.0) 5.0 else min(5.0, max(0.2, 0.9 * err^(-0.2)))
      h <- h * factor
    } else {
      factor <- if (!is.finite(err)) 0.2 else max(0.2, min(0.9, 0.9 * err^(-0.2)))
      h <- h * factor
    }
  }
  list(p = p, s = s, slope = k1, steps = steps)
}

solve_sfe_parity <- function() {
  c0 <- 20.0
  c2 <- c(0.02, 0.05, 0.10)
  gamma <- 8.0
  demand_intercept <- 2000.0

  betas_of_z <- function(z) {
    (2.0 * z) / (2.0 + c2 * z + sqrt(4.0 + (c2 * z)^2))
  }
  g_fn <- function(z) z - gamma - sum(betas_of_z(z))
  gp_fn <- function(z) {
    u <- c2 * z
    sq <- sqrt(4.0 + u * u)
    1.0 - sum(2.0 / (sq * (sq + u)))
  }

  # Safeguarded Newton-Raphson on strictly convex g(z) = 0.
  lo <- gamma
  hi <- gamma + sum(1.0 / c2)
  z <- 0.5 * (lo + hi)
  for (iter in seq_len(100L)) {
    gv <- g_fn(z)
    if (gv < 0.0) lo <- z else hi <- z
    if (abs(gv) <= 1e-15 * (1.0 + abs(z)) || (hi - lo) <= 1e-15 * (1.0 + abs(z))) break
    gpv <- gp_fn(z)
    z_cand <- z - gv / gpv
    if (z_cand <= lo || z_cand >= hi || !is.finite(z_cand)) {
      z <- 0.5 * (lo + hi)
    } else {
      z <- z_cand
    }
  }
  betas <- betas_of_z(z)

  rhs <- function(p, s) {
    m <- length(s)
    R <- s / (p - c0 - c2 * s)
    (sum(R) / (m - 1.0)) - R - gamma / (m - 1.0)
  }

  p_start <- 30.0
  p_end <- 80.0
  s0 <- betas * (p_start - c0)
  rk <- rk45_dormand_prince(rhs, p_start, p_end, s0, rtol = 1e-12, atol = 1e-12)
  s_end <- rk$s
  slopes_end <- rhs(p_end, s_end)

  theta <- 400.0
  b_sum <- sum(betas)
  p_clear <- (demand_intercept + theta + b_sum * c0) / (gamma + b_sum)
  q_i <- betas * (p_clear - c0)
  q_tot <- sum(q_i)
  mc_i <- c0 + c2 * q_i
  w_lerner <- sum((q_i / q_tot) * ((p_clear - mc_i) / p_clear))

  exact_end <- betas * (p_end - c0)
  max_ode_err <- max(max(abs(s_end - exact_end)), max(abs(slopes_end - betas)))

  list(
    linear_slopes = as_json_array(betas),
    ode_terminal_quantities = as_json_array(s_end),
    ode_terminal_slopes = as_json_array(slopes_end),
    max_ode_linear_error = max_ode_err,
    shock_400_clearing_price = p_clear,
    shock_400_total_quantity_mw = q_tot,
    shock_400_weighted_lerner = w_lerner
  )
}

# ---------------------------------------------------------------------------
# Full oracle pipeline (matching benchmarks/bench_python.py run_parity_oracle)
# ---------------------------------------------------------------------------
run_parity_oracle <- function(data) {
  t0 <- proc.time()[["elapsed"]]
  cal <- calibrate_cournot_demand(data)
  bbw_full <- solve_bbw_deterministic(data, derated = FALSE)
  bbw_der <- solve_bbw_deterministic(data, derated = TRUE)
  piv_full <- solve_pivotal(data, derated = FALSE)
  piv_der <- solve_pivotal(data, derated = TRUE)
  crn <- solve_cournot_single_node(data, cal$a, cal$b, tol = 1e-11)
  net3 <- solve_canonical_3bus_parity()
  sfe <- solve_sfe_parity()
  elapsed_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0

  n_keep <- min(data$num_hours, 250L)
  keep_idx <- seq_len(n_keep)

  list(
    engine = "R",
    num_units = as.integer(data$num_units),
    num_firms = as.integer(data$num_firms),
    num_hours = as.integer(data$num_hours),
    elapsed_ms = elapsed_ms,
    demand_calibration = list(
      cournot_intercept = cal$a,
      cournot_slope = cal$b,
      elasticity = -0.2,
      price_cap = 1000.0
    ),
    bbw_full_capacity = bbw_full$summary,
    bbw_efor_derated = bbw_der$summary,
    hourly_competitive_prices_full = as_json_array(bbw_full$comp_prices[keep_idx]),
    pivotal_full_capacity = piv_full$summary,
    pivotal_efor_derated = piv_der$summary,
    hourly_market_rsi_full = as_json_array(piv_full$full_rsi[keep_idx]),
    firm_pivotal_hours_full = as_json_array(piv_full$firm_piv_hours),
    cournot_single_node = crn$summary,
    cournot_firm_quantities_mw = as_json_array(crn$firm_quantities_mw),
    cournot_firm_profits = as_json_array(crn$firm_profits),
    network_3bus_parity = net3,
    sfe_parity = sfe
  )
}

# ---------------------------------------------------------------------------
# 1b. Vectorized BBW Monte Carlo + HAC/CR1 + Rademacher Perm + Block Bootstrap
#     (Exact workload match to Rust `powermkt bench`, Python, and StataNow)
# ---------------------------------------------------------------------------
solve_bbw_mc_and_bootstrap <- function(
  data,
  num_draws = 30L,
  bootstrap_reps = 200L,
  block_hours = 24L,
  default_price_cap = 1000.0
) {
  disp_mask <- (!data$is_must_take) & (data$capacity_mw > 0.0)
  base_c1 <- data$base_c1[disp_mask]
  caps_d <- data$capacity_mw[disp_mask]
  efor_d <- data$efor[disp_mask]
  ord <- order(base_c1, seq_along(base_c1))
  c_sorted <- base_c1[ord]
  k_sorted <- caps_d[ord]
  avail_p <- 1.0 - efor_d[ord]
  g_d <- length(c_sorted)
  t_len <- data$num_hours
  q_res <- data$residual_demand_mw
  p_obs <- data$observed_price
  pcaps <- ifelse(data$has_price_cap, data$price_cap, default_price_cap)

  comp_prices_h <- numeric(t_len)
  comp_price_se_h <- numeric(t_len)
  pc_h <- numeric(t_len)
  ir_h <- numeric(t_len)
  sr_h <- numeric(t_len)

  static_fm <- all(abs(data$fuel_price_multiplier - 1.0) <= 1e-15)
  if (static_fm && g_d > 0L) {
    batch_h <- max(1L, min(t_len, as.integer(floor(250000.0 / max(num_draws * g_d, 1L)))))
    h0 <- 1L
    while (h0 <= t_len) {
      h1 <- min(t_len, h0 + batch_h - 1L)
      nh <- h1 - h0 + 1L
      n_tot <- nh * num_draws
      avail <- matrix(stats::runif(g_d * n_tot), nrow = g_d, ncol = n_tot) < avail_p
      k_mat <- avail * k_sorted
      cum_k <- apply(k_mat, 2L, cumsum)
      if (!is.matrix(cum_k)) cum_k <- matrix(cum_k, nrow = g_d, ncol = n_tot)
      ck_cum <- apply(k_mat * c_sorted, 2L, cumsum)
      if (!is.matrix(ck_cum)) ck_cum <- matrix(ck_cum, nrow = g_d, ncol = n_tot)

      q_rep <- rep(q_res[h0:h1], each = num_draws)
      pcap_rep <- rep(pcaps[h0:h1], each = num_draws)
      tol <- 1e-12 * pmax(q_rep, 1.0)
      k_tot <- cum_k[g_d, ]
      any_av <- k_tot > 0.0
      short <- (!any_av) | (q_rep > k_tot + 1e-12 * pmax(k_tot, 1.0))

      # Exact draw-specific c_min_d (needed only when q_rep <= 0) and c_max_d (needed only on shortages;
      # on non-shortage draws p_draw <= c_max_d <= c_sorted[g_d], so pmin(p_draw, c_max_d) == p_draw).
      c_min_d <- numeric(n_tot)
      neg_cols <- which((q_rep <= 0.0) & any_av)
      if (length(neg_cols) > 0L) {
        for (col_i in neg_cols) {
          c_min_d[col_i] <- c_sorted[which(avail[, col_i])[1L]]
        }
      }
      c_max_d <- ifelse(any_av, c_sorted[g_d], 0.0)
      short_av <- which(short & any_av)
      if (length(short_av) > 0L) {
        for (col_i in short_av) {
          av_rows <- which(avail[, col_i])
          c_max_d[col_i] <- c_sorted[av_rows[length(av_rows)]]
        }
      }

      thresh <- q_rep - tol
      idx <- colSums(cum_k < rep(thresh, each = g_d)) + 1L
      idx <- pmin(idx, g_d)
      lin_idx <- idx + (seq_len(n_tot) - 1L) * g_d
      prev_lin <- pmax(idx - 1L, 1L) + (seq_len(n_tot) - 1L) * g_d

      p_draw <- c_sorted[idx]
      p_draw[short] <- ifelse(any_av[short], pmax(pcap_rep[short], c_max_d[short]), pcap_rep[short])
      p_draw[q_rep <= 0.0] <- c_min_d[q_rep <= 0.0]

      prev_k <- ifelse(idx > 1L, cum_k[prev_lin], 0.0)
      prev_c <- ifelse(idx > 1L, ck_cum[prev_lin], 0.0)
      partial <- pmin(pmax(q_rep - prev_k, 0.0), k_mat[lin_idx])
      cost_draw <- prev_c + c_sorted[idx] * partial
      cost_draw[short] <- ck_cum[g_d, short]
      cost_draw[q_rep <= 0.0] <- 0.0

      ir_draw <- pmin(p_draw, c_max_d) * q_rep - cost_draw
      sr_draw <- pmax(p_draw - c_max_d, 0.0) * q_rep

      p_mat <- matrix(p_draw, nrow = num_draws, ncol = nh)
      comp_prices_h[h0:h1] <- colMeans(p_mat)
      if (num_draws >= 2L) {
        comp_price_se_h[h0:h1] <- apply(p_mat, 2L, stats::sd) / sqrt(num_draws)
      }
      pc_h[h0:h1] <- colMeans(matrix(cost_draw, nrow = num_draws, ncol = nh))
      ir_h[h0:h1] <- colMeans(matrix(ir_draw, nrow = num_draws, ncol = nh))
      sr_h[h0:h1] <- colMeans(matrix(sr_draw, nrow = num_draws, ncol = nh))
      h0 <- h1 + 1L
    }
  } else if (g_d > 0L) {
    hr_d <- data$heat_rate[disp_mask]
    fp_d <- data$fuel_price[disp_mask]
    vom_d <- data$variable_om[disp_mask]
    er_d <- data$emission_rate[disp_mask]
    ep_d <- data$emission_price[disp_mask]
    for (h in seq_len(t_len)) {
      fm <- data$fuel_price_multiplier[h]
      pcap <- pcaps[h]
      mc_t <- hr_d * (fp_d * fm) + vom_d + er_d * ep_d
      ord_t <- order(mc_t, seq_along(mc_t))
      cs <- mc_t[ord_t]; ks <- caps_d[ord_t]; ap <- 1.0 - efor_d[ord_t]
      avail <- matrix(stats::runif(g_d * num_draws), nrow = g_d, ncol = num_draws) < ap
      k_mat <- avail * ks
      cum_k <- apply(k_mat, 2L, cumsum)
      if (!is.matrix(cum_k)) cum_k <- matrix(cum_k, nrow = g_d, ncol = num_draws)
      ck_cum <- apply(k_mat * cs, 2L, cumsum)
      if (!is.matrix(ck_cum)) ck_cum <- matrix(ck_cum, nrow = g_d, ncol = num_draws)
      qr <- q_res[h]
      tol <- 1e-12 * max(qr, 1.0)
      k_tot <- cum_k[g_d, ]
      any_av <- k_tot > 0.0
      short <- (!any_av) | (qr > k_tot + 1e-12 * pmax(k_tot, 1.0))
      c_min_d <- numeric(num_draws)
      if (qr <= 0.0) {
        for (col_i in which(any_av)) {
          c_min_d[col_i] <- cs[which(avail[, col_i])[1L]]
        }
      }
      c_max_d <- ifelse(any_av, cs[g_d], 0.0)
      for (col_i in which(short & any_av)) {
        av_rows <- which(avail[, col_i])
        c_max_d[col_i] <- cs[av_rows[length(av_rows)]]
      }
      idx <- pmin(colSums(cum_k < (qr - tol)) + 1L, g_d)
      lin_idx <- idx + (seq_len(num_draws) - 1L) * g_d
      prev_lin <- pmax(idx - 1L, 1L) + (seq_len(num_draws) - 1L) * g_d
      p_draw <- cs[idx]
      p_draw[short] <- ifelse(any_av[short], pmax(pcap, c_max_d[short]), pcap)
      if (qr <= 0.0) p_draw <- c_min_d
      prev_k <- ifelse(idx > 1L, cum_k[prev_lin], 0.0)
      prev_c <- ifelse(idx > 1L, ck_cum[prev_lin], 0.0)
      cost_draw <- prev_c + cs[idx] * pmin(pmax(qr - prev_k, 0.0), k_mat[lin_idx])
      cost_draw[short] <- ck_cum[g_d, short]
      if (qr <= 0.0) cost_draw <- numeric(num_draws)
      comp_prices_h[h] <- mean(p_draw)
      if (num_draws >= 2L) comp_price_se_h[h] <- stats::sd(p_draw) / sqrt(num_draws)
      pc_h[h] <- mean(cost_draw)
      ir_h[h] <- mean(pmin(p_draw, c_max_d) * qr - cost_draw)
      sr_h[h] <- mean(pmax(p_draw - c_max_d, 0.0) * qr)
    }
  }

  exp_all <- p_obs * q_res
  dr_all <- (p_obs - comp_prices_h) * q_res
  pcq_all <- comp_prices_h * q_res
  total_q <- sum(q_res)
  total_e <- sum(exp_all)
  total_dr <- sum(dr_all)
  w_lerner <- if (abs(total_e) > 0.0) total_dr / total_e else 0.0

  inf <- bbw_inference(dr_all, exp_all, total_e, total_dr, w_lerner, block_hours)
  raw_block <- max(as.integer(block_hours), 1L)
  cl_size <- if (t_len >= 2L * raw_block) raw_block else 1L
  cl_id <- (seq_len(t_len) - 1L) %/% cl_size
  raw_blocks <- as.vector(rowsum(dr_all, cl_id, reorder = FALSE)[, 1L])
  m_cl <- length(raw_blocks)
  signs <- matrix(sample(c(-1.0, 1.0), size = 1000L * m_cl, replace = TRUE), nrow = 1000L, ncol = m_cl)
  perm_sums <- abs(as.vector(signs %*% raw_blocks))
  obs_abs <- abs(total_dr)
  perm_p <- (sum(perm_sums + 1e-12 * (1.0 + obs_abs) >= obs_abs) + 1.0) / 1001.0

  bs_se <- 0.0
  if (bootstrap_reps > 0L) {
    bl <- max(1L, min(as.integer(block_hours), t_len))
    full_b <- t_len %/% bl
    tail_l <- t_len %% bl
    circ_sums <- function(arr) {
      ext <- if (bl > 1L) c(arr, arr[seq_len(bl - 1L)]) else arr
      cs <- c(0.0, cumsum(ext))
      cs[(bl + 1L):(bl + t_len)] - cs[seq_len(t_len)]
    }
    be <- circ_sums(exp_all); bdr <- circ_sums(dr_all)
    bq <- circ_sums(q_res); bpcq <- circ_sums(pcq_all)
    starts <- matrix(sample.int(t_len, size = bootstrap_reps * full_b, replace = TRUE), nrow = bootstrap_reps, ncol = full_b)
    se <- rowSums(matrix(be[starts], nrow = bootstrap_reps, ncol = full_b))
    sdr <- rowSums(matrix(bdr[starts], nrow = bootstrap_reps, ncol = full_b))
    sq <- rowSums(matrix(bq[starts], nrow = bootstrap_reps, ncol = full_b))
    spcq <- rowSums(matrix(bpcq[starts], nrow = bootstrap_reps, ncol = full_b))
    if (tail_l > 0L) {
      t_starts <- sample.int(t_len, size = bootstrap_reps, replace = TRUE)
      for (r in seq_len(bootstrap_reps)) {
        offs <- ((t_starts[r] - 1L + seq_len(tail_l) - 1L) %% t_len) + 1L
        se[r] <- se[r] + sum(exp_all[offs])
        sdr[r] <- sdr[r] + sum(dr_all[offs])
        sq[r] <- sq[r] + sum(q_res[offs])
        spcq[r] <- spcq[r] + sum(pcq_all[offs])
      }
    }
    b_lerner <- ifelse(abs(se) > 0.0, sdr / se, 0.0)
    b_comp_p <- ifelse(abs(sq) > 0.0, spcq / sq, 0.0)
    bs_se <- if (bootstrap_reps > 1L) stats::sd(sdr) else 0.0
    invisible(stats::quantile(sdr, probs = c(0.025, 0.975), type = 7, names = FALSE))
    invisible(stats::quantile(b_lerner, probs = c(0.025, 0.975), type = 7, names = FALSE))
    invisible(if (bootstrap_reps > 1L) stats::sd(b_comp_p) else 0.0)
  }

  list(
    weighted_observed_price = if (abs(total_q) > 0.0) total_e / total_q else 0.0,
    weighted_competitive_price = if (abs(total_q) > 0.0) sum(comp_prices_h * q_res) / total_q else 0.0,
    total_oligopoly_rent = total_dr,
    bbw_weighted_lerner_index = w_lerner,
    oligopoly_rent_mc_se = sqrt(sum((q_res * comp_price_se_h)^2)),
    hac_p_value = inf$hac_p_value,
    sign_permutation_p_value = perm_p,
    bootstrap_rent_se = bs_se
  )
}

run_bench_pipeline <- function(data, draws = 30L, bootstrap_reps = 200L, runs = 3L, max_total_s = 55.0) {
  cal <- calibrate_cournot_demand(data)
  run_ms <- numeric(0L)
  c_bbw <- numeric(0L); c_piv <- numeric(0L); c_crn <- numeric(0L); c_sfe <- numeric(0L)
  last_est <- NULL
  cum_s <- 0.0

  for (r in seq_len(runs)) {
    if (r > 1L && (run_ms[1L] > 15000.0 || cum_s + (run_ms[1L] / 1000.0) > max_total_s)) break
    t0 <- proc.time()[["elapsed"]]
    t_b <- proc.time()[["elapsed"]]
    bbw_res <- solve_bbw_mc_and_bootstrap(data, num_draws = draws, bootstrap_reps = bootstrap_reps, block_hours = 24L)
    bbw_ms <- (proc.time()[["elapsed"]] - t_b) * 1000.0

    t_p <- proc.time()[["elapsed"]]
    piv_res <- solve_pivotal(data, derated = TRUE, run_permutation = TRUE)
    piv_ms <- (proc.time()[["elapsed"]] - t_p) * 1000.0

    t_c <- proc.time()[["elapsed"]]
    crn_res <- solve_cournot_single_node(data, cal$a, cal$b, tol = 1e-9, max_iter = 4000L, damping = 0.35)
    crn_ms <- (proc.time()[["elapsed"]] - t_c) * 1000.0

    t_s <- proc.time()[["elapsed"]]
    invisible(solve_sfe_parity())
    sfe_ms <- (proc.time()[["elapsed"]] - t_s) * 1000.0

    tot_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0
    run_ms <- c(run_ms, tot_ms)
    c_bbw <- c(c_bbw, bbw_ms); c_piv <- c(c_piv, piv_ms)
    c_crn <- c(c_crn, crn_ms); c_sfe <- c(c_sfe, sfe_ms)
    cum_s <- cum_s + (tot_ms / 1000.0)
    last_est <- list(
      weighted_observed_price = bbw_res$weighted_observed_price,
      weighted_competitive_price = bbw_res$weighted_competitive_price,
      total_oligopoly_rent = bbw_res$total_oligopoly_rent,
      bbw_weighted_lerner_index = bbw_res$bbw_weighted_lerner_index,
      mean_market_rsi = piv_res$summary$mean_market_rsi,
      share_hours_rsi_below_1 = piv_res$summary$share_hours_rsi_below_1,
      capacity_hhi = piv_res$summary$capacity_hhi,
      cournot_hub_price = crn_res$summary$hub_price,
      cournot_weighted_lerner_index = crn_res$summary$weighted_lerner_index,
      cournot_kkt_residual = crn_res$summary$kkt_residual
    )
  }

  list(
    runs = as.integer(length(run_ms)),
    draws = as.integer(draws),
    bootstrap_replications = as.integer(bootstrap_reps),
    num_units = as.integer(data$num_units),
    num_firms = as.integer(data$num_firms),
    num_hours = as.integer(data$num_hours),
    median_ms = stats::median(run_ms),
    mean_ms = mean(run_ms),
    min_ms = min(run_ms),
    max_ms = max(run_ms),
    runs_ms = as_json_array(run_ms),
    median_component_ms = list(
      bbw = stats::median(c_bbw),
      pivotal = stats::median(c_piv),
      cournot = stats::median(c_crn),
      sfe = stats::median(c_sfe)
    ),
    key_estimates = last_est
  )
}

# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
main <- function() {
  set.seed(42L)
  repo_root <- resolve_repo_root()
  parity_csv <- file.path(repo_root, "benchmarks", "data", "parity.csv")
  scale_csv <- file.path(repo_root, "benchmarks", "data", "scale.csv")
  out_json <- file.path(repo_root, "benchmarks", "r_results.json")

  if (!file.exists(parity_csv) || !file.exists(scale_csv)) {
    stop("Missing benchmarks/data/parity.csv or scale.csv (repo_root=", repo_root, ")")
  }

  # Load and run deterministic parity oracle + fair timed MC/bootstrap bench on parity.csv
  t_pio <- proc.time()[["elapsed"]]
  parity_data <- load_unified_csv(parity_csv)
  p_io_ms <- (proc.time()[["elapsed"]] - t_pio) * 1000.0
  parity_metrics <- run_parity_oracle(parity_data)
  parity_ms <- parity_metrics$elapsed_ms
  parity_bench <- run_bench_pipeline(parity_data, draws = 30L, bootstrap_reps = 200L, runs = 3L)

  # Load scale.csv, verify deterministic parity, and run fair timed MC/bootstrap bench (<= 60s cap)
  t_sio <- proc.time()[["elapsed"]]
  scale_data <- load_unified_csv(scale_csv)
  s_io_ms <- (proc.time()[["elapsed"]] - t_sio) * 1000.0
  scale_parity <- run_parity_oracle(scale_data)
  scale_bench <- run_bench_pipeline(scale_data, draws = 30L, bootstrap_reps = 200L, runs = 3L, max_total_s = 50.0)

  payload <- list(
    engine = "R",
    r_version = R.version.string,
    parity_metrics = parity_metrics,
    parity_ms = parity_ms,
    scale_ms_median = scale_bench$median_ms,
    scale_runs_ms = scale_bench$runs_ms,
    scale_n = as.integer(scale_data$num_hours),
    parity_dataset = list(
      path = "benchmarks/data/parity.csv",
      io_ms = p_io_ms,
      parity = parity_metrics,
      bench = parity_bench
    ),
    scale_dataset = list(
      path = "benchmarks/data/scale.csv",
      io_ms = s_io_ms,
      parity = scale_parity,
      bench = scale_bench
    )
  )

  dir.create(dirname(out_json), recursive = TRUE, showWarnings = FALSE)
  writeLines(paste0(to_json(payload), "\n"), out_json, sep = "", useBytes = TRUE)

  cat(sprintf(
    "Wrote %s | R=%s | parity_ms=%.2f | scale_n=%d | scale_runs=%d | scale_ms_median=%.2f\n",
    out_json, R.version.string, parity_ms, scale_data$num_hours, scale_bench$runs, scale_bench$median_ms
  ))
}

main()
