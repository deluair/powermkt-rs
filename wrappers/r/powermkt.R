# Zero-extra-crate R wrapper for the `powermkt-rs` pure-Rust market-power engine.
#
# Calls the compiled `powermkt` (`powermkt-cli`) binary via temporary CSV files
# written with `data.table::fwrite` and returns tidy R lists and data.frames.
# Uses `jsonlite::fromJSON` when available, with a built-in base-R RFC-8259
# JSON parser fallback so zero non-standard packages beyond `data.table` are required.
#
# Quickstart:
#   source("wrappers/r/powermkt.R")
#   res <- powermkt_estimate("benchmarks/data/parity.csv", draws = 30L, bootstrap = 200L)
#   print(res)
#   res$bbw_decomposition
#   res$rsi_quantiles

.powermkt_int_columns <- c("node_id", "bus_id", "hour", "t", "firm_id", "utility_id")
.powermkt_rsi_qkeys <- c("p01", "p05", "p10", "p25", "p50", "p75", "p90", "p95", "p99")

.powermkt_num_or_na <- function(x) {
  if (is.null(x) || length(x) == 0L) NA_real_ else as.numeric(x[[1L]])
}

.powermkt_int_or_na <- function(x) {
  if (is.null(x) || length(x) == 0L) NA_integer_ else as.integer(x[[1L]])
}

.powermkt_lgl_or_na <- function(x) {
  if (is.null(x) || length(x) == 0L) NA else as.logical(x[[1L]])
}

.powermkt_is_executable <- function(path) {
  if (!is.character(path) || length(path) != 1L || !nzchar(path)) {
    return(FALSE)
  }
  if (!file.exists(path) || dir.exists(path)) {
    return(FALSE)
  }
  if (.Platform$OS.type == "windows") {
    return(TRUE)
  }
  isTRUE(unname(file.access(path, mode = 1L)) == 0L)
}

.powermkt_binary_names <- function() {
  if (.Platform$OS.type == "windows") {
    c("powermkt.exe", "powermkt-cli.exe", "powermkt", "powermkt-cli")
  } else {
    c("powermkt", "powermkt-cli")
  }
}

.powermkt_guess_repo_roots <- function() {
  roots <- character(0L)
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_flag <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_flag) > 0L) {
    script_dir <- dirname(normalizePath(sub("^--file=", "", file_flag[1L]), mustWork = FALSE))
    roots <- c(roots, normalizePath(file.path(script_dir, "..", ".."), mustWork = FALSE))
  }
  wd <- getwd()
  roots <- c(
    roots,
    wd,
    normalizePath(file.path(wd, ".."), mustWork = FALSE),
    normalizePath(file.path(wd, "..", ".."), mustWork = FALSE)
  )
  unique(roots[nzchar(roots)])
}

#' Locate the compiled `powermkt` (`powermkt-cli`) executable.
#'
#' Search order:
#' 1. Explicit `binary` argument.
#' 2. `POWERMKT_BIN` environment variable.
#' 3. `CARGO_TARGET_DIR/{release,debug}/{powermkt,powermkt-cli}`.
#' 4. Repository- and CWD-relative `target/{release,debug}/`.
#' 5. System `PATH` via `Sys.which()`.
#'
#' @param binary Optional path to the compiled `powermkt` executable.
#' @return Normalized path to the executable.
powermkt_find_binary <- function(binary = NULL) {
  if (!is.null(binary)) {
    cand <- normalizePath(path.expand(as.character(binary)[1L]), mustWork = FALSE)
    if (.powermkt_is_executable(cand)) {
      return(cand)
    }
    stop("Specified powermkt binary is not executable: ", cand, call. = FALSE)
  }

  checked <- character(0L)
  env_bin <- trimws(Sys.getenv("POWERMKT_BIN", unset = ""))
  if (nzchar(env_bin)) {
    cand <- normalizePath(path.expand(env_bin), mustWork = FALSE)
    checked <- c(checked, cand)
    if (.powermkt_is_executable(cand)) {
      return(cand)
    }
  }

  target_dirs <- character(0L)
  cargo_target <- trimws(Sys.getenv("CARGO_TARGET_DIR", unset = ""))
  if (nzchar(cargo_target)) {
    target_dirs <- c(target_dirs, normalizePath(path.expand(cargo_target), mustWork = FALSE))
  }
  for (root in .powermkt_guess_repo_roots()) {
    target_dirs <- c(target_dirs, file.path(root, "target"))
  }
  target_dirs <- unique(target_dirs)

  names_to_try <- .powermkt_binary_names()
  for (tdir in target_dirs) {
    for (prof in c("release", "debug")) {
      for (nm in names_to_try) {
        cand <- file.path(tdir, prof, nm)
        checked <- c(checked, cand)
        if (.powermkt_is_executable(cand)) {
          return(normalizePath(cand, mustWork = TRUE))
        }
      }
    }
  }

  for (nm in names_to_try) {
    found <- unname(Sys.which(nm))
    if (nzchar(found) && .powermkt_is_executable(found)) {
      return(normalizePath(found, mustWork = TRUE))
    }
  }

  stop(
    "Compiled powermkt binary not found. Build with `cargo build --release` or set POWERMKT_BIN. ",
    "Checked: ", paste(utils::head(checked, 8L), collapse = ", "),
    call. = FALSE
  )
}

# ---------------------------------------------------------------------------
# Zero-dependency RFC-8259 JSON parser (used when jsonlite is not installed)
# ---------------------------------------------------------------------------
.powermkt_parse_json_base <- function(text) {
  chars <- strsplit(text, "", fixed = TRUE)[[1L]]
  n <- length(chars)
  env <- new.env(parent = emptyenv())
  env$i <- 1L

  skip_ws <- function() {
    while (env$i <= n && chars[env$i] %in% c(" ", "\t", "\n", "\r")) {
      env$i <- env$i + 1L
    }
  }

  parse_string <- function() {
    if (env$i > n || chars[env$i] != "\"") {
      stop("JSON parse error: expected '\"' at position ", env$i, call. = FALSE)
    }
    env$i <- env$i + 1L
    out <- character(0L)
    while (env$i <= n) {
      ch <- chars[env$i]
      env$i <- env$i + 1L
      if (ch == "\"") {
        return(paste0(out, collapse = ""))
      }
      if (ch == "\\") {
        if (env$i > n) stop("JSON parse error: unterminated escape", call. = FALSE)
        esc <- chars[env$i]
        env$i <- env$i + 1L
        if (esc == "\"" || esc == "\\" || esc == "/") {
          out <- c(out, esc)
        } else if (esc == "b") {
          out <- c(out, "\b")
        } else if (esc == "f") {
          out <- c(out, "\f")
        } else if (esc == "n") {
          out <- c(out, "\n")
        } else if (esc == "r") {
          out <- c(out, "\r")
        } else if (esc == "t") {
          out <- c(out, "\t")
        } else if (esc == "u") {
          if (env$i + 3L > n) stop("JSON parse error: incomplete \\u escape", call. = FALSE)
          hex <- paste0(chars[env$i:(env$i + 3L)], collapse = "")
          env$i <- env$i + 4L
          out <- c(out, intToUtf8(strtoi(hex, base = 16L)))
        } else {
          stop("JSON parse error: invalid escape \\", esc, call. = FALSE)
        }
      } else {
        out <- c(out, ch)
      }
    }
    stop("JSON parse error: unterminated string", call. = FALSE)
  }

  parse_number <- function() {
    start <- env$i
    num_chars <- c("-", "+", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ".", "e", "E")
    while (env$i <= n && chars[env$i] %in% num_chars) {
      env$i <- env$i + 1L
    }
    tok <- paste0(chars[start:(env$i - 1L)], collapse = "")
    val <- suppressWarnings(as.numeric(tok))
    if (is.na(val)) {
      stop("JSON parse error: invalid number '", tok, "'", call. = FALSE)
    }
    val
  }

  parse_array <- function() {
    env$i <- env$i + 1L
    skip_ws()
    if (env$i <= n && chars[env$i] == "]") {
      env$i <- env$i + 1L
      return(list())
    }
    items <- list()
    repeat {
      skip_ws()
      val <- parse_value()
      items[length(items) + 1L] <- list(val)
      skip_ws()
      if (env$i > n) stop("JSON parse error: unterminated array", call. = FALSE)
      ch <- chars[env$i]
      if (ch == "]") {
        env$i <- env$i + 1L
        break
      }
      if (ch != ",") {
        stop("JSON parse error: expected ',' or ']' at position ", env$i, call. = FALSE)
      }
      env$i <- env$i + 1L
    }

    is_num_scalar <- vapply(
      items,
      function(x) is.numeric(x) && !is.logical(x) && length(x) == 1L,
      logical(1L)
    )
    is_null_el <- vapply(items, is.null, logical(1L))
    if (any(is_num_scalar) && all(is_num_scalar | is_null_el)) {
      return(vapply(items, function(x) if (is.null(x)) NA_real_ else as.numeric(x), numeric(1L)))
    }
    if (all(vapply(items, function(x) is.logical(x) && length(x) == 1L, logical(1L)))) {
      return(vapply(items, identity, logical(1L)))
    }
    if (all(vapply(items, function(x) is.character(x) && length(x) == 1L, logical(1L)))) {
      return(vapply(items, identity, character(1L)))
    }
    items
  }

  parse_object <- function() {
    env$i <- env$i + 1L
    skip_ws()
    if (env$i <= n && chars[env$i] == "}") {
      env$i <- env$i + 1L
      return(stats::setNames(list(), character(0L)))
    }
    out <- list()
    repeat {
      skip_ws()
      key <- parse_string()
      skip_ws()
      if (env$i > n || chars[env$i] != ":") {
        stop("JSON parse error: expected ':' at position ", env$i, call. = FALSE)
      }
      env$i <- env$i + 1L
      skip_ws()
      val <- parse_value()
      out[key] <- list(val)
      skip_ws()
      if (env$i > n) stop("JSON parse error: unterminated object", call. = FALSE)
      ch <- chars[env$i]
      if (ch == "}") {
        env$i <- env$i + 1L
        break
      }
      if (ch != ",") {
        stop("JSON parse error: expected ',' or '}' at position ", env$i, call. = FALSE)
      }
      env$i <- env$i + 1L
    }
    out
  }

  parse_value <- function() {
    skip_ws()
    if (env$i > n) stop("JSON parse error: unexpected end of input", call. = FALSE)
    ch <- chars[env$i]
    if (ch == "{") return(parse_object())
    if (ch == "[") return(parse_array())
    if (ch == "\"") return(parse_string())
    if (ch == "t" && env$i + 3L <= n && paste0(chars[env$i:(env$i + 3L)], collapse = "") == "true") {
      env$i <- env$i + 4L
      return(TRUE)
    }
    if (ch == "f" && env$i + 4L <= n && paste0(chars[env$i:(env$i + 4L)], collapse = "") == "false") {
      env$i <- env$i + 5L
      return(FALSE)
    }
    if (ch == "n" && env$i + 3L <= n && paste0(chars[env$i:(env$i + 3L)], collapse = "") == "null") {
      env$i <- env$i + 4L
      return(NULL)
    }
    if (ch == "-" || (ch >= "0" && ch <= "9")) {
      return(parse_number())
    }
    stop("JSON parse error: unexpected token '", ch, "' at position ", env$i, call. = FALSE)
  }

  parse_value()
}

.powermkt_read_json_file <- function(path) {
  text <- paste(readLines(path, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
  if (requireNamespace("jsonlite", quietly = TRUE)) {
    return(jsonlite::fromJSON(
      text,
      simplifyVector = TRUE,
      simplifyDataFrame = FALSE,
      simplifyMatrix = FALSE
    ))
  }
  .powermkt_parse_json_base(text)
}

# ---------------------------------------------------------------------------
# CSV marshaling via data.table::fwrite
# ---------------------------------------------------------------------------
.powermkt_normalize_df_for_csv <- function(df) {
  clean <- as.data.frame(df, stringsAsFactors = FALSE)
  nms <- names(clean)
  for (j in seq_along(nms)) {
    if (tolower(trimws(nms[j])) %in% .powermkt_int_columns) {
      col <- clean[[j]]
      if (is.numeric(col) && !is.integer(col)) {
        fin <- col[is.finite(col)]
        if (length(fin) == 0L || (all(fin == floor(fin)) && max(abs(fin)) <= .Machine$integer.max)) {
          clean[[j]] <- as.integer(col)
        }
      }
    }
  }
  clean
}

.powermkt_write_csv <- function(x, dest) {
  if (is.character(x) && length(x) == 1L) {
    if (!file.exists(x)) {
      stop("Input CSV file does not exist: ", x, call. = FALSE)
    }
    return(normalizePath(x, mustWork = TRUE))
  }
  if (!is.data.frame(x)) {
    stop("Expected a CSV file path or a data.frame/data.table.", call. = FALSE)
  }
  if (!requireNamespace("data.table", quietly = TRUE)) {
    stop(
      "Package 'data.table' is required for `data.table::fwrite` CSV marshaling. ",
      "Install it via install.packages('data.table').",
      call. = FALSE
    )
  }
  clean <- .powermkt_normalize_df_for_csv(x)
  data.table::fwrite(clean, file = dest, na = "", logical01 = FALSE)
  dest
}

.powermkt_split_unified <- function(x, tmp_dir) {
  if (!requireNamespace("data.table", quietly = TRUE)) {
    stop(
      "Package 'data.table' is required to split unified CSV tables.",
      call. = FALSE
    )
  }
  df <- if (is.character(x) && length(x) == 1L) {
    data.table::fread(x, data.table = FALSE)
  } else if (is.data.frame(x)) {
    as.data.frame(x, stringsAsFactors = FALSE)
  } else {
    stop("Expected a unified CSV path or data.frame/data.table.", call. = FALSE)
  }

  col_idx <- which(tolower(trimws(names(df))) %in% c("record_type", "row_type"))
  if (length(col_idx) == 0L) {
    stop("Input lacks a `record_type` column; supply both `fleet` and `hours`.", call. = FALSE)
  }
  kind <- tolower(trimws(as.character(df[[col_idx[1L]]])))
  units_df <- df[kind %in% c("unit", "generator"), , drop = FALSE]
  hours_df <- df[kind %in% c("hour", "market_hour"), , drop = FALSE]
  if (nrow(units_df) == 0L) stop("Unified input contains no `unit` rows.", call. = FALSE)
  if (nrow(hours_df) == 0L) stop("Unified input contains no `hour` rows.", call. = FALSE)

  fleet_path <- file.path(tmp_dir, "fleet_split.csv")
  hours_path <- file.path(tmp_dir, "hours_split.csv")
  .powermkt_write_csv(units_df, fleet_path)
  .powermkt_write_csv(hours_df, hours_path)
  list(fleet = fleet_path, hours = hours_path)
}

.powermkt_run_cli <- function(subcommand, args = character(0L), binary = NULL, use_output = TRUE) {
  bin <- powermkt_find_binary(binary)
  tmp_dir <- tempfile(pattern = "powermkt_r_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE, force = TRUE), add = TRUE)

  err_path <- file.path(tmp_dir, "stderr.log")
  out_path <- file.path(tmp_dir, "result.json")

  if (use_output) {
    full_args <- c(subcommand, args, "--output", shQuote(out_path))
    status <- suppressWarnings(
      system2(bin, args = full_args, stdout = FALSE, stderr = err_path)
    )
    if (!identical(as.integer(status), 0L)) {
      err_txt <- if (file.exists(err_path)) paste(readLines(err_path, warn = FALSE), collapse = "\n") else ""
      stop(sprintf("powermkt CLI failed (exit %s):\n%s", as.character(status), err_txt), call. = FALSE)
    }
    return(.powermkt_read_json_file(out_path))
  }

  full_args <- c(subcommand, args)
  status <- suppressWarnings(
    system2(bin, args = full_args, stdout = out_path, stderr = err_path)
  )
  if (!identical(as.integer(status), 0L)) {
    err_txt <- if (file.exists(err_path)) paste(readLines(err_path, warn = FALSE), collapse = "\n") else ""
    stop(sprintf("powermkt CLI failed (exit %s):\n%s", as.character(status), err_txt), call. = FALSE)
  }
  .powermkt_read_json_file(out_path)
}

.powermkt_opt <- function(args, flag, value, quote_val = FALSE) {
  if (is.null(value)) return(args)
  sval <- if (is.numeric(value) && !is.integer(value)) {
    sprintf("%.17g", as.numeric(value)[1L])
  } else {
    as.character(value)[1L]
  }
  if (quote_val) sval <- shQuote(sval)
  c(args, flag, sval)
}

# ---------------------------------------------------------------------------
# Tidy data.frame builders
# ---------------------------------------------------------------------------
.powermkt_bbw_decomp_df <- function(bbw_obj) {
  obs_exp <- .powermkt_num_or_na(bbw_obj$total_observed_expenditure)
  amounts <- c(
    .powermkt_num_or_na(bbw_obj$total_production_cost),
    .powermkt_num_or_na(bbw_obj$total_inframarginal_rent),
    .powermkt_num_or_na(bbw_obj$total_scarcity_rent),
    .powermkt_num_or_na(bbw_obj$total_oligopoly_rent)
  )
  shares <- if (is.finite(obs_exp) && obs_exp != 0.0) amounts / obs_exp else rep(NA_real_, 4L)
  data.frame(
    component = c("production_cost", "inframarginal_rent", "scarcity_rent", "oligopoly_rent"),
    amount_usd = amounts,
    share_of_expenditure = shares,
    stringsAsFactors = FALSE
  )
}

.powermkt_rsi_quantiles_df <- function(piv_obj) {
  q <- piv_obj$market_rsi_quantiles
  vals <- vapply(
    .powermkt_rsi_qkeys,
    function(k) if (is.list(q)) .powermkt_num_or_na(q[[k]]) else NA_real_,
    numeric(1L)
  )
  data.frame(
    quantile = .powermkt_rsi_qkeys,
    rsi = unname(vals),
    stringsAsFactors = FALSE
  )
}

.powermkt_bbw_summary_df <- function(bbw_obj) {
  inf <- bbw_obj$inference
  data.frame(
    num_hours = .powermkt_int_or_na(bbw_obj$num_hours),
    total_residual_energy_mwh = .powermkt_num_or_na(bbw_obj$total_residual_energy_mwh),
    total_observed_expenditure = .powermkt_num_or_na(bbw_obj$total_observed_expenditure),
    total_production_cost = .powermkt_num_or_na(bbw_obj$total_production_cost),
    total_inframarginal_rent = .powermkt_num_or_na(bbw_obj$total_inframarginal_rent),
    total_scarcity_rent = .powermkt_num_or_na(bbw_obj$total_scarcity_rent),
    total_oligopoly_rent = .powermkt_num_or_na(bbw_obj$total_oligopoly_rent),
    weighted_observed_price = .powermkt_num_or_na(bbw_obj$weighted_observed_price),
    weighted_competitive_price = .powermkt_num_or_na(bbw_obj$weighted_competitive_price),
    weighted_lerner_index = .powermkt_num_or_na(bbw_obj$weighted_lerner_index),
    oligopoly_rent_mc_se = .powermkt_num_or_na(bbw_obj$oligopoly_rent_mc_se),
    oligopoly_rent_hac_se = if (is.list(inf)) .powermkt_num_or_na(inf$hac_se_total_rent) else NA_real_,
    oligopoly_rent_hac_p = if (is.list(inf)) .powermkt_num_or_na(inf$hac_p_value) else NA_real_,
    oligopoly_rent_cluster_se = if (is.list(inf)) .powermkt_num_or_na(inf$cluster_se_total_rent) else NA_real_,
    oligopoly_rent_cluster_p = if (is.list(inf)) .powermkt_num_or_na(inf$cluster_p_value) else NA_real_,
    lerner_hac_se = if (is.list(inf)) .powermkt_num_or_na(inf$lerner_hac_se) else NA_real_,
    decomposition_residual = .powermkt_num_or_na(bbw_obj$decomposition_residual),
    total_deadweight_loss = .powermkt_num_or_na(bbw_obj$total_deadweight_loss),
    stringsAsFactors = FALSE
  )
}

.powermkt_pivotal_summary_df <- function(piv_obj) {
  diag <- piv_obj$diagnostics
  data.frame(
    total_hours = .powermkt_int_or_na(piv_obj$total_hours),
    positive_demand_hours = .powermkt_int_or_na(piv_obj$positive_demand_hours),
    mean_market_rsi = .powermkt_num_or_na(piv_obj$mean_market_rsi),
    std_market_rsi = .powermkt_num_or_na(piv_obj$std_market_rsi),
    load_weighted_market_rsi = .powermkt_num_or_na(piv_obj$load_weighted_market_rsi),
    min_market_rsi = .powermkt_num_or_na(piv_obj$min_market_rsi),
    share_hours_rsi_below_1 = .powermkt_num_or_na(piv_obj$share_hours_rsi_below_1),
    share_hours_rsi_below_warning = .powermkt_num_or_na(piv_obj$share_hours_rsi_below_warning),
    share_hours_net_rsi_below_1 = .powermkt_num_or_na(piv_obj$share_hours_net_rsi_below_1),
    share_hours_joint_k_pivotal = .powermkt_num_or_na(piv_obj$share_hours_joint_k_pivotal),
    capacity_hhi = .powermkt_num_or_na(piv_obj$capacity_hhi),
    mean_net_capacity_hhi = .powermkt_num_or_na(piv_obj$mean_net_capacity_hhi),
    sheffrin_rsi_slope = if (is.list(diag)) .powermkt_num_or_na(diag$sheffrin_rsi_slope) else NA_real_,
    sheffrin_rsi_hac_se = if (is.list(diag)) .powermkt_num_or_na(diag$sheffrin_rsi_hac_se) else NA_real_,
    sheffrin_rsi_hac_p = if (is.list(diag)) .powermkt_num_or_na(diag$sheffrin_rsi_hac_p_value) else NA_real_,
    sheffrin_r_squared = if (is.list(diag)) .powermkt_num_or_na(diag$sheffrin_r_squared) else NA_real_,
    tight_price_premium = if (is.list(diag)) .powermkt_num_or_na(diag$tight_price_premium) else NA_real_,
    welch_p_value = if (is.list(diag)) .powermkt_num_or_na(diag$welch_p_value) else NA_real_,
    stringsAsFactors = FALSE
  )
}

.powermkt_cournot_df <- function(crn_obj) {
  data.frame(
    hub_price = .powermkt_num_or_na(crn_obj$hub_price),
    load_weighted_price = .powermkt_num_or_na(crn_obj$load_weighted_price),
    total_quantity_mw = .powermkt_num_or_na(crn_obj$total_quantity_mw),
    total_production_cost = .powermkt_num_or_na(crn_obj$total_production_cost),
    total_consumer_surplus = .powermkt_num_or_na(crn_obj$total_consumer_surplus),
    total_producer_surplus = .powermkt_num_or_na(crn_obj$total_producer_surplus),
    total_congestion_rent = .powermkt_num_or_na(crn_obj$total_congestion_rent),
    total_welfare = .powermkt_num_or_na(crn_obj$total_welfare),
    output_hhi = .powermkt_num_or_na(crn_obj$output_hhi),
    weighted_lerner_index = .powermkt_num_or_na(crn_obj$weighted_lerner_index),
    kkt_residual = .powermkt_num_or_na(crn_obj$kkt_residual),
    iterations = .powermkt_int_or_na(crn_obj$iterations),
    converged = .powermkt_lgl_or_na(crn_obj$converged),
    stringsAsFactors = FALSE
  )
}

# ---------------------------------------------------------------------------
# Public R Wrapper Functions
# ---------------------------------------------------------------------------

#' Query default solver configuration and metadata from `powermkt info`.
#' @param binary Optional path to the compiled `powermkt` binary.
#' @return Named list of version, parallelism, and default tolerances.
powermkt_info <- function(binary = NULL) {
  .powermkt_run_cli("info", binary = binary, use_output = FALSE)
}

#' Run the full BBW, Pivotal/RSI, Cournot-Nash, and SFE estimation suite.
#'
#' @param data Unified CSV path or data.frame/data.table (`record_type` rows).
#' @param fleet Optional canonical fleet CSV path or data.frame/data.table.
#' @param hours Optional hourly market CSV path or data.frame/data.table.
#' @param draws Integer BBW Monte Carlo outage draws (0 = deterministic derated).
#' @param seed Deterministic PRNG seed.
#' @param bootstrap Circular block bootstrap replications.
#' @param block_hours Block length in hours (default 24).
#' @param price_cap Administrative price cap / VOLL ($/MWh).
#' @param elasticity Optional negative constant demand elasticity (e.g. -0.2).
#' @param demand_intercept Optional linear inverse demand intercept for Cournot.
#' @param demand_slope Optional linear inverse demand slope for Cournot.
#' @param threads Worker threads (0 = auto-detect all cores).
#' @param binary Optional path to the compiled `powermkt` binary.
#' @return Tidy S3 `powermkt_estimate` list containing `summary`,
#'   `bbw_decomposition`, `rsi_quantiles`, `sfe_slopes`, `timings`, and full
#'   component lists (`bbw`, `pivotal`, `cournot`, `sfe`, `raw`).
powermkt_estimate <- function(
  data = NULL,
  fleet = NULL,
  hours = NULL,
  draws = 100L,
  seed = 20021201,
  bootstrap = 200L,
  block_hours = 24L,
  price_cap = 1000.0,
  elasticity = NULL,
  demand_intercept = NULL,
  demand_slope = NULL,
  threads = 0L,
  binary = NULL
) {
  tmp_dir <- tempfile(pattern = "powermkt_in_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE, force = TRUE), add = TRUE)

  args <- character(0L)
  if (!is.null(data)) {
    in_path <- .powermkt_write_csv(data, file.path(tmp_dir, "input.csv"))
    args <- c(args, "--input", shQuote(in_path))
    if (!is.null(hours)) {
      h_path <- .powermkt_write_csv(hours, file.path(tmp_dir, "hours.csv"))
      args <- c(args, "--hours", shQuote(h_path))
    }
  } else if (!is.null(fleet)) {
    f_path <- .powermkt_write_csv(fleet, file.path(tmp_dir, "fleet.csv"))
    args <- c(args, "--fleet", shQuote(f_path))
    if (!is.null(hours)) {
      h_path <- .powermkt_write_csv(hours, file.path(tmp_dir, "hours.csv"))
      args <- c(args, "--hours", shQuote(h_path))
    }
  } else {
    stop("Provide either `data` or `fleet` (with optional `hours`).", call. = FALSE)
  }

  args <- .powermkt_opt(args, "--draws", as.integer(draws))
  args <- .powermkt_opt(args, "--seed", sprintf("%.0f", as.numeric(seed)))
  args <- .powermkt_opt(args, "--bootstrap", as.integer(bootstrap))
  args <- .powermkt_opt(args, "--block-hours", as.integer(block_hours))
  args <- .powermkt_opt(args, "--price-cap", price_cap)
  args <- .powermkt_opt(args, "--elasticity", elasticity)
  args <- .powermkt_opt(args, "--demand-intercept", demand_intercept)
  args <- .powermkt_opt(args, "--demand-slope", demand_slope)
  args <- .powermkt_opt(args, "--threads", as.integer(threads))

  raw <- .powermkt_run_cli("estimate", args = args, binary = binary)

  bbw_df <- .powermkt_bbw_summary_df(raw$bbw)
  piv_df <- .powermkt_pivotal_summary_df(raw$pivotal)
  crn_df <- .powermkt_cournot_df(raw$cournot)
  slopes_vec <- as.numeric(unlist(raw$sfe$linear_slopes))
  sfe_slopes_df <- data.frame(
    firm = seq_along(slopes_vec),
    slope_mw_per_usd_mwh = slopes_vec,
    stringsAsFactors = FALSE
  )

  summary_df <- data.frame(
    num_units = .powermkt_int_or_na(raw$num_units),
    num_firms = .powermkt_int_or_na(raw$num_firms),
    num_hours = .powermkt_int_or_na(raw$num_hours),
    weighted_observed_price = bbw_df$weighted_observed_price,
    weighted_competitive_price = bbw_df$weighted_competitive_price,
    bbw_weighted_lerner_index = bbw_df$weighted_lerner_index,
    bbw_oligopoly_rent = bbw_df$total_oligopoly_rent,
    bbw_oligopoly_hac_se = bbw_df$oligopoly_rent_hac_se,
    bbw_oligopoly_hac_p = bbw_df$oligopoly_rent_hac_p,
    mean_market_rsi = piv_df$mean_market_rsi,
    share_hours_rsi_below_1 = piv_df$share_hours_rsi_below_1,
    capacity_hhi = piv_df$capacity_hhi,
    cournot_hub_price = crn_df$hub_price,
    cournot_weighted_lerner_index = crn_df$weighted_lerner_index,
    cournot_kkt_residual = crn_df$kkt_residual,
    elapsed_ms = .powermkt_num_or_na(raw$elapsed_ms),
    stringsAsFactors = FALSE
  )

  timings_df <- data.frame(
    elapsed_ms = .powermkt_num_or_na(raw$elapsed_ms),
    io_ms = .powermkt_num_or_na(raw$io_ms),
    compute_ms = .powermkt_num_or_na(raw$compute_ms),
    bbw_ms = .powermkt_num_or_na(raw$component_ms$bbw),
    pivotal_ms = .powermkt_num_or_na(raw$component_ms$pivotal),
    cournot_ms = .powermkt_num_or_na(raw$component_ms$cournot),
    sfe_ms = .powermkt_num_or_na(raw$component_ms$sfe),
    stringsAsFactors = FALSE
  )

  res <- list(
    summary = summary_df,
    bbw_decomposition = .powermkt_bbw_decomp_df(raw$bbw),
    rsi_quantiles = .powermkt_rsi_quantiles_df(raw$pivotal),
    sfe_slopes = sfe_slopes_df,
    timings = timings_df,
    bbw = bbw_df,
    pivotal = piv_df,
    cournot = crn_df,
    sfe = raw$sfe,
    raw = raw
  )
  class(res) <- c("powermkt_estimate", "list")
  res
}

#' Print method for `powermkt_estimate` objects.
print.powermkt_estimate <- function(x, ...) {
  s <- x$summary
  cat(sprintf(
    "powermkt_estimate (%d units, %d firms, %d hours | %.2f ms)\n",
    s$num_units, s$num_firms, s$num_hours, s$elapsed_ms
  ))
  cat(sprintf(
    "  BBW     : P_obs = $%.2f/MWh, P_comp = $%.2f/MWh, Lerner = %.4f, Oligopoly Rent = $%.2f (HAC p = %.3g)\n",
    s$weighted_observed_price, s$weighted_competitive_price,
    s$bbw_weighted_lerner_index, s$bbw_oligopoly_rent, s$bbw_oligopoly_hac_p
  ))
  cat(sprintf(
    "  Pivotal : Mean RSI = %.4f, Share RSI < 1 = %.2f%%, Capacity HHI = %.1f\n",
    s$mean_market_rsi, 100.0 * s$share_hours_rsi_below_1, s$capacity_hhi
  ))
  cat(sprintf(
    "  Cournot : P* = $%.2f/MWh, Lerner = %.4f, KKT = %.2e\n",
    s$cournot_hub_price, s$cournot_weighted_lerner_index, s$cournot_kkt_residual
  ))
  invisible(x)
}

#' Run Borenstein, Bushnell & Wolak (2002, AER) competitive benchmark & markup decomposition.
#'
#' Pass separate `fleet` and `hours` data.frames/CSV paths, or pass a unified
#' `record_type` table/CSV as `fleet` with `hours = NULL`.
powermkt_bbw <- function(
  fleet,
  hours = NULL,
  draws = 100L,
  seed = 20021201,
  bootstrap = 200L,
  block_hours = 24L,
  price_cap = 1000.0,
  elasticity = NULL,
  threads = 0L,
  binary = NULL
) {
  tmp_dir <- tempfile(pattern = "powermkt_bbw_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE, force = TRUE), add = TRUE)

  if (is.null(hours)) {
    sp <- .powermkt_split_unified(fleet, tmp_dir)
    f_path <- sp$fleet
    h_path <- sp$hours
  } else {
    f_path <- .powermkt_write_csv(fleet, file.path(tmp_dir, "fleet.csv"))
    h_path <- .powermkt_write_csv(hours, file.path(tmp_dir, "hours.csv"))
  }

  args <- c("--fleet", shQuote(f_path), "--hours", shQuote(h_path))
  args <- .powermkt_opt(args, "--draws", as.integer(draws))
  args <- .powermkt_opt(args, "--seed", sprintf("%.0f", as.numeric(seed)))
  args <- .powermkt_opt(args, "--bootstrap", as.integer(bootstrap))
  args <- .powermkt_opt(args, "--block-hours", as.integer(block_hours))
  args <- .powermkt_opt(args, "--price-cap", price_cap)
  args <- .powermkt_opt(args, "--elasticity", elasticity)
  args <- .powermkt_opt(args, "--threads", as.integer(threads))

  raw <- .powermkt_run_cli("bbw", args = args, binary = binary)
  bs_df <- if (is.list(raw$summary$bootstrap)) {
    as.data.frame(lapply(raw$summary$bootstrap, .powermkt_num_or_na), stringsAsFactors = FALSE)
  } else {
    NULL
  }
  inf_df <- as.data.frame(lapply(raw$summary$inference, .powermkt_num_or_na), stringsAsFactors = FALSE)

  list(
    summary = .powermkt_bbw_summary_df(raw$summary),
    decomposition = .powermkt_bbw_decomp_df(raw$summary),
    inference = inf_df,
    bootstrap = bs_df,
    elapsed_ms = .powermkt_num_or_na(raw$elapsed_ms),
    raw = raw
  )
}

#' Run PSI, RSI, TPS, HHI, and Sheffrin (2002) hourly structural screens.
powermkt_pivotal <- function(
  fleet,
  hours = NULL,
  basis = c("derated", "full"),
  elasticity = NULL,
  threads = 0L,
  binary = NULL
) {
  basis <- match.arg(basis)
  tmp_dir <- tempfile(pattern = "powermkt_piv_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE, force = TRUE), add = TRUE)

  if (is.null(hours)) {
    sp <- .powermkt_split_unified(fleet, tmp_dir)
    f_path <- sp$fleet
    h_path <- sp$hours
  } else {
    f_path <- .powermkt_write_csv(fleet, file.path(tmp_dir, "fleet.csv"))
    h_path <- .powermkt_write_csv(hours, file.path(tmp_dir, "hours.csv"))
  }

  args <- c("--fleet", shQuote(f_path), "--hours", shQuote(h_path), "--basis", basis)
  args <- .powermkt_opt(args, "--elasticity", elasticity)
  args <- .powermkt_opt(args, "--threads", as.integer(threads))

  raw <- .powermkt_run_cli("pivotal", args = args, binary = binary)
  diag_df <- as.data.frame(lapply(raw$summary$diagnostics, .powermkt_num_or_na), stringsAsFactors = FALSE)

  list(
    summary = .powermkt_pivotal_summary_df(raw$summary),
    quantiles = .powermkt_rsi_quantiles_df(raw$summary),
    diagnostics = diag_df,
    elapsed_ms = .powermkt_num_or_na(raw$elapsed_ms),
    raw = raw
  )
}

#' Solve Cournot-Nash oligopoly equilibrium via the Rust LCP/IBR solver.
powermkt_cournot <- function(
  fleet,
  demand_intercept = 150.0,
  demand_slope = 0.01,
  model = c("single", "poolco", "bilateral", "dcopf"),
  method = c("ibr", "lemke", "pgs"),
  binary = NULL
) {
  model <- match.arg(model)
  method <- match.arg(method)
  tmp_dir <- tempfile(pattern = "powermkt_crn_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE, force = TRUE), add = TRUE)

  f_path <- .powermkt_write_csv(fleet, file.path(tmp_dir, "fleet.csv"))
  header_line <- tolower(readLines(f_path, n = 1L, warn = FALSE))
  if (length(header_line) == 1L && grepl("record_type|row_type", header_line)) {
    f_path <- .powermkt_split_unified(f_path, tmp_dir)$fleet
  }

  args <- c("--fleet", shQuote(f_path))
  args <- .powermkt_opt(args, "--demand-intercept", demand_intercept)
  args <- .powermkt_opt(args, "--demand-slope", demand_slope)
  args <- c(args, "--model", model, "--method", method)

  raw <- .powermkt_run_cli("cournot", args = args, binary = binary)
  list(
    solution = .powermkt_cournot_df(raw$solution),
    elapsed_ms = .powermkt_num_or_na(raw$elapsed_ms),
    raw = raw
  )
}

#' Solve Klemperer-Meyer (1989) / Green-Newbery (1992) asymmetric linear SFE.
powermkt_sfe <- function(
  cost_slopes = c(0.02, 0.04),
  demand_slope = 10.0,
  cost_intercept = 20.0,
  price_min = NULL,
  price_max = NULL,
  grid = 21L,
  binary = NULL
) {
  if (!is.numeric(cost_slopes) || length(cost_slopes) < 2L) {
    stop("`cost_slopes` must be a numeric vector of length >= 2.", call. = FALSE)
  }
  slopes_csv <- paste(sprintf("%.17g", as.numeric(cost_slopes)), collapse = ",")
  args <- c("--cost-slopes", slopes_csv)
  args <- .powermkt_opt(args, "--demand-slope", demand_slope)
  args <- .powermkt_opt(args, "--cost-intercept", cost_intercept)
  args <- .powermkt_opt(args, "--price-min", price_min)
  args <- .powermkt_opt(args, "--price-max", price_max)
  args <- .powermkt_opt(args, "--grid", as.integer(grid))

  raw <- .powermkt_run_cli("sfe", args = args, binary = binary)
  betas <- as.numeric(unlist(raw$linear_slopes))
  list(
    slopes = data.frame(
      firm = seq_along(betas),
      cost_slope = as.numeric(cost_slopes),
      supply_slope = betas,
      stringsAsFactors = FALSE
    ),
    summary = data.frame(
      max_foc_residual = .powermkt_num_or_na(raw$max_foc_residual),
      is_monotone = .powermkt_lgl_or_na(raw$is_monotone),
      grid_points = .powermkt_int_or_na(raw$grid_points),
      elapsed_ms = .powermkt_num_or_na(raw$elapsed_ms),
      stringsAsFactors = FALSE
    ),
    raw = raw
  )
}

#' Run deterministic parity bundle returning tidy hourly & firm-level data.frames.
powermkt_parity <- function(
  data = NULL,
  fleet = NULL,
  hours = NULL,
  price_cap = 1000.0,
  elasticity = -0.2,
  demand_intercept = NULL,
  demand_slope = NULL,
  threads = 0L,
  binary = NULL
) {
  tmp_dir <- tempfile(pattern = "powermkt_par_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE, force = TRUE), add = TRUE)

  args <- character(0L)
  if (!is.null(data)) {
    in_path <- .powermkt_write_csv(data, file.path(tmp_dir, "input.csv"))
    args <- c(args, "--input", shQuote(in_path))
    if (!is.null(hours)) {
      h_path <- .powermkt_write_csv(hours, file.path(tmp_dir, "hours.csv"))
      args <- c(args, "--hours", shQuote(h_path))
    }
  } else if (!is.null(fleet)) {
    f_path <- .powermkt_write_csv(fleet, file.path(tmp_dir, "fleet.csv"))
    args <- c(args, "--fleet", shQuote(f_path))
    if (!is.null(hours)) {
      h_path <- .powermkt_write_csv(hours, file.path(tmp_dir, "hours.csv"))
      args <- c(args, "--hours", shQuote(h_path))
    }
  } else {
    stop("Provide either `data` or `fleet` (with optional `hours`).", call. = FALSE)
  }

  args <- .powermkt_opt(args, "--price-cap", price_cap)
  args <- .powermkt_opt(args, "--elasticity", elasticity)
  args <- .powermkt_opt(args, "--demand-intercept", demand_intercept)
  args <- .powermkt_opt(args, "--demand-slope", demand_slope)
  args <- .powermkt_opt(args, "--threads", as.integer(threads))

  raw <- .powermkt_run_cli("parity", args = args, binary = binary)

  comp_p <- as.numeric(unlist(lapply(raw$hourly_competitive_prices_full, .powermkt_num_or_na)))
  rsi_v <- as.numeric(unlist(lapply(raw$hourly_market_rsi_full, .powermkt_num_or_na)))
  hourly_df <- data.frame(
    hour = seq_along(comp_p) - 1L,
    competitive_price_full = comp_p,
    market_rsi_full = rsi_v,
    stringsAsFactors = FALSE
  )

  firm_q <- as.numeric(unlist(raw$cournot_firm_quantities_mw))
  firm_pi <- as.numeric(unlist(raw$cournot_firm_profits))
  firm_piv <- as.integer(unlist(raw$firm_pivotal_hours_full))
  firms_df <- data.frame(
    firm_index = seq_along(firm_q) - 1L,
    pivotal_hours_full = firm_piv,
    cournot_quantity_mw = firm_q,
    cournot_profit = firm_pi,
    stringsAsFactors = FALSE
  )

  list(
    hourly = hourly_df,
    firms = firms_df,
    bbw_full = .powermkt_bbw_summary_df(raw$bbw_full_capacity),
    bbw_derated = .powermkt_bbw_summary_df(raw$bbw_efor_derated),
    pivotal_full = .powermkt_pivotal_summary_df(raw$pivotal_full_capacity),
    pivotal_derated = .powermkt_pivotal_summary_df(raw$pivotal_efor_derated),
    cournot = .powermkt_cournot_df(raw$cournot_single_node),
    elapsed_ms = .powermkt_num_or_na(raw$elapsed_ms),
    raw = raw
  )
}

#' Top-level dispatcher calling any `powermkt` subcommand.
#'
#' @param command One of `"estimate"`, `"bbw"`, `"pivotal"`, `"cournot"`,
#'   `"sfe"`, `"parity"`, or `"info"`.
#' @param ... Arguments forwarded to `powermkt_<command>()`.
#' @return Tidy R list / data.frame returned by the chosen estimator.
powermkt <- function(
  command = c("estimate", "bbw", "pivotal", "cournot", "sfe", "parity", "info"),
  ...
) {
  command <- match.arg(command)
  switch(
    command,
    estimate = powermkt_estimate(...),
    bbw = powermkt_bbw(...),
    pivotal = powermkt_pivotal(...),
    cournot = powermkt_cournot(...),
    sfe = powermkt_sfe(...),
    parity = powermkt_parity(...),
    info = powermkt_info(...)
  )
}

# Runnable standalone example when invoked via `Rscript wrappers/r/powermkt.R`
if (sys.nframe() == 0L) {
  meta <- powermkt_info()
  cat(sprintf("powermkt %s (%s)\n", meta$version, powermkt_find_binary()))

  sfe_res <- powermkt_sfe(c(0.02, 0.05, 0.10), demand_slope = 8.0)
  print(sfe_res$slopes)

  fleet <- data.frame(
    id = c("U1", "U2", "U3"),
    firm_id = c(0L, 1L, 2L),
    firm_name = c("Alpha", "Beta", "Gamma"),
    is_strategic = c(TRUE, TRUE, TRUE),
    forward_contract_mw = c(50.0, 0.0, 0.0),
    capacity_mw = c(300.0, 300.0, 250.0),
    heat_rate = c(7.5, 9.0, 11.0),
    fuel_price = c(3.5, 3.5, 3.5),
    variable_om = c(2.0, 3.0, 4.0),
    efor = c(0.05, 0.05, 0.05),
    is_must_take = c(FALSE, FALSE, FALSE),
    stringsAsFactors = FALSE
  )
  h_idx <- 0:47
  hours <- data.frame(
    hour = h_idx,
    gross_demand_mw = 450.0 + 180.0 * abs(sin(h_idx * pi / 12.0)),
    must_take_mw = rep(0.0, length(h_idx)),
    net_imports_mw = rep(0.0, length(h_idx)),
    observed_price = 45.0 + 18.0 * abs(sin(h_idx * pi / 12.0)),
    stringsAsFactors = FALSE
  )
  est <- powermkt_estimate(fleet = fleet, hours = hours, draws = 0L, bootstrap = 0L, elasticity = -0.2)
  print(est)
  print(est$bbw_decomposition)
}
