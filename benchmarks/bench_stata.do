*! Independent StataNow 19.5 SE Reference Oracle & Benchmark for powermkt-rs
*
* Implements from scratch using strictly built-in Stata 19.5 SE commands
* (import delimited, regress, newey, ttest, summarize, timer, file) and Mata
* (zero external SSC packages):
*   1. Borenstein, Bushnell & Wolak (2002, AER) competitive benchmark merit-order
*      stack (full capacity, EFOR-derated, and chunked vectorized Monte Carlo
*      forced outages), three-way wholesale expenditure decomposition,
*      constant-elasticity Harberger DWL, Newey-West HAC / CR1 inference, and
*      circular moving-block bootstrap.
*   2. Pivotal Supplier Index (PSI), Residual Supply Index (RSI), k-pivotal /
*      FERC TPS, capacity & uncontracted HHI, BMS (2008) contract screens,
*      Sheffrin (2002) OLS regression (HC1, Newey-West HAC, day-cluster CR1),
*      Welch unequal-variance t-test, and Fisher-Yates permutation test.
*   3. Transmission-constrained Cournot-Nash oligopoly equilibrium:
*      - Single-node multi-unit Cournot via exact firm water-filling IBR
*      - Canonical 3-bus DC-OPF PTDF + lexicographic Lemke LCP solver for
*        POOLCO arbitrage, Competitive DC-OPF, and Bilateral no-arbitrage.
*   4. Klemperer-Meyer (1989) / Green-Newbery (1992) asymmetric SFE:
*      - Exact closed-form linear SFE via safeguarded Newton-Raphson
*      - Coupled Sherman-Morrison ODE via Dormand-Prince RK45(4) (rtol=atol=1e-12)
*      - Shock market clearing at theta = 400.
*
* Emits clean valid JSON to benchmarks/stata_results.json.

clear all
set more off
set seed 42
timer clear
set type double

* ---------------------------------------------------------------------------
* Mata Numerical, Econometric & Equilibrium Engine
* ---------------------------------------------------------------------------
mata:
mata set matastrict off

/* ---- JSON & Formatting Helpers ---- */

string scalar jescape(string scalar s)
{
    string scalar out
    out = subinstr(s, "\", "\\", .)
    out = subinstr(out, char(34), "\" + char(34), .)
    out = subinstr(out, char(9), "\t", .)
    out = subinstr(out, char(10), "\n", .)
    out = subinstr(out, char(13), "\r", .)
    return(out)
}

string scalar jquote(string scalar s)
{
    return(char(34) + jescape(s) + char(34))
}

string scalar jnum(real scalar x)
{
    string scalar s, head, tail
    real scalar epos
    if (missing(x)) return("null")
    if (x == 0) return("0.0")
    s = strtrim(strofreal(x, "%24.17g"))
    if (substr(s, 1, 1) == ".") {
        s = "0" + s
    }
    else if (substr(s, 1, 2) == "-.") {
        s = "-0." + substr(s, 3, .)
    }
    epos = strpos(s, "e")
    if (epos == 0) epos = strpos(s, "E")
    if (epos > 0) {
        head = substr(s, 1, epos - 1)
        tail = substr(s, epos, .)
        if (substr(head, strlen(head), 1) == ".") head = head + "0"
        s = head + tail
    }
    else {
        if (substr(s, strlen(s), 1) == ".") s = s + "0"
    }
    return(s)
}

string scalar jint(real scalar x)
{
    if (missing(x)) return("null")
    return(strtrim(strofreal(round(x), "%20.0f")))
}

string scalar jbool(real scalar b)
{
    if (b) return("true")
    return("false")
}

real scalar clamp_s(real scalar x, real scalar lo, real scalar hi)
{
    if (x < lo) return(lo)
    if (x > hi) return(hi)
    return(x)
}

real colvector clamp_col(real colvector x, real scalar lo, real scalar hi)
{
    real colvector r
    r = x
    r = r :+ (lo :- r) :* (r :< lo)
    r = r :+ (hi :- r) :* (r :> hi)
    return(r)
}

real rowvector clamp_row(real rowvector x, real scalar lo, real scalar hi)
{
    real rowvector r
    r = x
    r = r :+ (lo :- r) :* (r :< lo)
    r = r :+ (hi :- r) :* (r :> hi)
    return(r)
}

real scalar median_colvec(real colvector x)
{
    real colvector sx
    real scalar n
    n = rows(x)
    if (n <= 0) return(.)
    sx = sort(x, 1)
    if (mod(n, 2) == 1) return(sx[(n + 1) / 2])
    return(0.5 * (sx[n / 2] + sx[n / 2 + 1]))
}

real scalar quantile_type7_sorted(real colvector sx, real scalar prob)
{
    real scalar n, h, lo, hi, frac
    n = rows(sx)
    if (n <= 0) return(.)
    if (n == 1) return(sx[1])
    h = prob * (n - 1)
    lo = floor(h) + 1
    hi = ceil(h) + 1
    frac = h - floor(h)
    return(sx[lo] + frac * (sx[hi] - sx[lo]))
}

/* ---- Data Structures ---- */

struct MarketData {
    real scalar num_units
    real scalar num_firms
    real scalar num_hours
    string colvector unit_ids
    real colvector firm_ids          /* 1..F */
    string colvector firm_names
    real colvector firm_is_strategic /* F x 1, 0/1 */
    real colvector firm_forward_mw   /* F x 1 */
    real colvector node_ids
    real colvector capacity_mw
    real colvector min_load_mw
    real colvector heat_rate
    real colvector fuel_price
    real colvector variable_om
    real colvector emission_rate
    real colvector emission_price
    real colvector c2
    real colvector efor
    real colvector is_must_take      /* G x 1, 0/1 */
    real colvector hours             /* T x 1 */
    real colvector gross_demand_mw
    real colvector must_take_mw
    real colvector net_imports_mw
    real colvector observed_price
    real colvector price_cap
    real colvector has_price_cap     /* T x 1, 0/1 */
    real colvector demand_elasticity
    real colvector has_elasticity    /* T x 1, 0/1 */
    real colvector fuel_price_multiplier
    real colvector residual_demand_mw
    real scalar dispatchable_capacity_mw
    real colvector base_c1
}

struct BbwInference {
    real scalar mean_hourly_oligopoly_rent
    real scalar analytic_se_total_rent
    real scalar hac_bandwidth
    real scalar hac_se_total_rent
    real scalar num_clusters
    real scalar cluster_df
    real scalar cluster_se_total_rent
    real scalar lerner_analytic_se
    real scalar lerner_hac_se
    real scalar lerner_cluster_se
    real scalar hac_z_stat
    real scalar hac_p_value
    real scalar cluster_t_stat
    real scalar cluster_p_value
}

struct BbwResult {
    real scalar num_hours
    real scalar total_residual_energy_mwh
    real scalar total_observed_expenditure
    real scalar total_production_cost
    real scalar total_inframarginal_rent
    real scalar total_scarcity_rent
    real scalar total_oligopoly_rent
    real scalar weighted_observed_price
    real scalar weighted_competitive_price
    real scalar weighted_lerner_index
    real scalar oligopoly_rent_mc_se
    real scalar decomposition_residual
    real scalar total_deadweight_loss
    struct BbwInference scalar inference
    real colvector comp_prices
}

struct BbwBenchOut {
    real scalar weighted_observed_price
    real scalar weighted_competitive_price
    real scalar total_oligopoly_rent
    real scalar bbw_weighted_lerner_index
    real scalar bootstrap_rent_se
}

struct PivotalDiagnostics {
    real scalar sheffrin_rsi_slope
    real scalar sheffrin_rsi_hc1_se
    real scalar sheffrin_rsi_hac_se
    real scalar sheffrin_rsi_cluster_se
    real scalar sheffrin_rsi_hac_p_value
    real scalar sheffrin_r_squared
    real scalar mean_price_tight_hours
    real scalar mean_price_unconstrained_hours
    real scalar tight_price_premium
    real scalar welch_t_stat
    real scalar welch_p_value
    real scalar permutation_p_value
}

struct PivotalResult {
    real scalar total_hours
    real scalar positive_demand_hours
    real scalar non_positive_demand_hours
    real scalar mean_market_rsi
    real scalar std_market_rsi
    real scalar load_weighted_market_rsi
    real scalar min_market_rsi
    real colvector quantiles         /* p01..p99 (9 x 1) */
    real scalar has_quantiles
    real scalar share_hours_rsi_below_1
    real scalar share_hours_rsi_below_warning
    real scalar share_hours_net_rsi_below_1
    real scalar share_hours_joint_k_pivotal
    real scalar capacity_hhi
    real scalar mean_net_capacity_hhi
    struct PivotalDiagnostics scalar diag
    real colvector full_rsi
    real colvector firm_piv_hours
}

struct CournotResult {
    real scalar hub_price
    real scalar load_weighted_price
    real scalar total_quantity_mw
    real scalar total_production_cost
    real scalar total_consumer_surplus
    real scalar total_producer_surplus
    real scalar total_congestion_rent
    real scalar total_welfare
    real scalar output_hhi
    real scalar weighted_lerner_index
    real scalar kkt_residual
    real scalar iterations
    real scalar converged
    real colvector firm_quantities_mw
    real colvector firm_profits
}

struct Net3BusResult {
    real scalar ptdf_line0_bus1
    struct CournotResult scalar poolco
    struct CournotResult scalar competitive_dcopf
    struct CournotResult scalar bilateral
}

struct SfeResult {
    real colvector linear_slopes
    real colvector ode_terminal_quantities
    real colvector ode_terminal_slopes
    real scalar max_ode_linear_error
    real scalar shock_400_clearing_price
    real scalar shock_400_total_quantity_mw
    real scalar shock_400_weighted_lerner
}

struct ParityBundle {
    real scalar num_units
    real scalar num_firms
    real scalar num_hours
    real scalar elapsed_ms
    real scalar cournot_intercept
    real scalar cournot_slope
    real scalar elasticity
    real scalar price_cap
    struct BbwResult scalar bbw_full
    struct BbwResult scalar bbw_der
    real colvector hourly_comp_prices
    struct PivotalResult scalar piv_full
    struct PivotalResult scalar piv_der
    real colvector hourly_rsi
    real colvector firm_piv_hours
    struct CournotResult scalar crn_single
    struct Net3BusResult scalar net3
    struct SfeResult scalar sfe
}

struct BenchBundle {
    real scalar runs
    real scalar draws
    real scalar bootstrap_reps
    real scalar num_units
    real scalar num_firms
    real scalar num_hours
    real scalar median_ms
    real scalar mean_ms
    real scalar min_ms
    real scalar max_ms
    real colvector runs_ms
    real colvector comp_med_ms    /* bbw, pivotal, cournot, sfe */
    real scalar weighted_observed_price
    real scalar weighted_competitive_price
    real scalar total_oligopoly_rent
    real scalar bbw_weighted_lerner_index
    real scalar mean_market_rsi
    real scalar share_hours_rsi_below_1
    real scalar capacity_hhi
    real scalar cournot_hub_price
    real scalar cournot_weighted_lerner_index
    real scalar cournot_kkt_residual
}

/* ---- Load Unified CSV from Current Stata Dataset ---- */

real colvector parse_bool_col(string colvector sv, real scalar default_val)
{
    real scalar n, i
    real colvector out
    string scalar s
    n = rows(sv)
    out = J(n, 1, default_val)
    for (i = 1; i <= n; i++) {
        s = strlower(strtrim(sv[i]))
        if (s == "true" | s == "1" | s == "yes" | s == "y") {
            out[i] = 1
        }
        else if (s == "false" | s == "0" | s == "no" | s == "n") {
            out[i] = 0
        }
    }
    return(out)
}

real scalar is_all_digits(string scalar s)
{
    real scalar len, i, c
    len = strlen(s)
    if (len == 0) return(0)
    for (i = 1; i <= len; i++) {
        c = ascii(substr(s, i, 1))
        if (c < 48 | c > 57) return(0)
    }
    return(1)
}

struct MarketData scalar load_market_from_stata()
{
    struct MarketData scalar md
    string colvector rec, all_ids, all_fnames, all_fkeys
    string colvector u_fkeys, u_fnames, uniq_fkeys
    real colvector u_idx, h_idx, is_strat_all, is_mt_all
    real colvector fk_num, ord
    real scalar g, t_len, i, j, nf, all_dig
    string scalar fk, fn

    rec = strlower(strtrim(st_sdata(., "record_type")))
    u_idx = selectindex(rec :== "unit" :| rec :== "generator")
    h_idx = selectindex(rec :== "hour" :| rec :== "market_hour")

    g = rows(u_idx)
    t_len = rows(h_idx)

    all_ids = strtrim(st_sdata(., "id"))
    all_fkeys = strtrim(st_sdata(., "_firm_key"))
    all_fnames = strtrim(st_sdata(., "firm_name"))

    is_strat_all = parse_bool_col(st_sdata(., "_is_strategic_str"), 1)
    is_mt_all = parse_bool_col(st_sdata(., "_is_must_take_str"), 0)

    md.unit_ids = all_ids[u_idx]
    u_fkeys = all_fkeys[u_idx]
    u_fnames = all_fnames[u_idx]

    md.node_ids = st_data(u_idx, "node_id")
    for (i = 1; i <= g; i++) {
        if (missing(md.node_ids[i])) md.node_ids[i] = 0
    }
    md.capacity_mw = st_data(u_idx, "capacity_mw")
    md.min_load_mw = st_data(u_idx, "min_load_mw")
    for (i = 1; i <= g; i++) {
        if (missing(md.capacity_mw[i])) md.capacity_mw[i] = 0.0
        if (missing(md.min_load_mw[i])) md.min_load_mw[i] = 0.0
        if (md.min_load_mw[i] > md.capacity_mw[i]) md.min_load_mw[i] = md.capacity_mw[i]
    }
    md.heat_rate = st_data(u_idx, "heat_rate")
    md.fuel_price = st_data(u_idx, "fuel_price")
    md.variable_om = st_data(u_idx, "variable_om")
    md.emission_rate = st_data(u_idx, "emission_rate")
    md.emission_price = st_data(u_idx, "emission_price")
    md.c2 = st_data(u_idx, "c2")
    md.efor = st_data(u_idx, "efor")
    for (i = 1; i <= g; i++) {
        if (missing(md.heat_rate[i])) md.heat_rate[i] = 1.0
        if (missing(md.fuel_price[i])) md.fuel_price[i] = 0.0
        if (missing(md.variable_om[i])) md.variable_om[i] = 0.0
        if (missing(md.emission_rate[i])) md.emission_rate[i] = 0.0
        if (missing(md.emission_price[i])) md.emission_price[i] = 0.0
        if (missing(md.c2[i])) md.c2[i] = 0.0
        if (missing(md.efor[i])) md.efor[i] = 0.0
    }
    md.is_must_take = is_mt_all[u_idx]

    /* Collect unique firms in first-seen order, then sort numerically if all digits else lex */
    real colvector u_strat_v, u_fc_v, fk_ord, first_row_by_sort
    string scalar prev_fk
    u_strat_v = is_strat_all[u_idx]
    u_fc_v = st_data(u_idx, "forward_contract_mw")

    /* Fast sorted firm deduplication */
    fk_ord = order(u_fkeys, 1)
    uniq_fkeys = J(g, 1, "")
    nf = 0
    prev_fk = ""
    /* Preserve first-appearance row for firm metadata via index */
    first_row_by_sort = J(g, 1, 0)
    for (i = 1; i <= g; i++) {
        j = fk_ord[i]
        fk = u_fkeys[j]
        if (nf == 0 | fk != prev_fk) {
            nf = nf + 1
            uniq_fkeys[nf] = fk
            first_row_by_sort[nf] = j
            prev_fk = fk
        }
        else if (j < first_row_by_sort[nf]) {
            first_row_by_sort[nf] = j
        }
    }
    uniq_fkeys = uniq_fkeys[1..nf]
    first_row_by_sort = first_row_by_sort[1..nf]

    all_dig = 1
    for (i = 1; i <= nf; i++) {
        if (!is_all_digits(uniq_fkeys[i])) {
            all_dig = 0
            break
        }
    }
    if (all_dig) {
        fk_num = strtoreal(uniq_fkeys)
        ord = order(fk_num, 1)
    }
    else {
        ord = order(uniq_fkeys, 1)
    }
    uniq_fkeys = uniq_fkeys[ord]
    first_row_by_sort = first_row_by_sort[ord]

    md.firm_names = J(nf, 1, "")
    md.firm_is_strategic = J(nf, 1, 1)
    md.firm_forward_mw = J(nf, 1, 0.0)
    for (i = 1; i <= nf; i++) {
        j = first_row_by_sort[i]
        fn = u_fnames[j]
        md.firm_names[i] = (strlen(fn) > 0 ? fn : "Firm " + uniq_fkeys[i])
        md.firm_is_strategic[i] = u_strat_v[j]
        md.firm_forward_mw[i] = (missing(u_fc_v[j]) ? 0.0 : u_fc_v[j])
    }

    /* Map each unit's firm key to 1..nf via binary search on sorted key table */
    string colvector s_keys
    real colvector s_fids, key_ord
    key_ord = order(uniq_fkeys, 1)
    s_keys = uniq_fkeys[key_ord]
    s_fids = key_ord
    md.firm_ids = J(g, 1, 1)
    for (i = 1; i <= g; i++) {
        fk = u_fkeys[i]
        real scalar lo, hi, mid
        lo = 1
        hi = nf
        while (lo <= hi) {
            mid = floor((lo + hi) / 2)
            if (s_keys[mid] == fk) {
                md.firm_ids[i] = s_fids[mid]
                break
            }
            else if (s_keys[mid] < fk) {
                lo = mid + 1
            }
            else {
                hi = mid - 1
            }
        }
    }

    md.hours = st_data(h_idx, "hour")
    md.gross_demand_mw = st_data(h_idx, "gross_demand_mw")
    md.must_take_mw = st_data(h_idx, "must_take_mw")
    md.net_imports_mw = st_data(h_idx, "net_imports_mw")
    md.observed_price = st_data(h_idx, "observed_price")
    md.price_cap = st_data(h_idx, "price_cap")
    md.demand_elasticity = st_data(h_idx, "demand_elasticity")
    md.fuel_price_multiplier = st_data(h_idx, "fuel_price_multiplier")

    md.has_price_cap = (md.price_cap :< .)
    md.has_elasticity = (md.demand_elasticity :< .)
    for (i = 1; i <= t_len; i++) {
        if (missing(md.hours[i])) md.hours[i] = i - 1
        if (missing(md.gross_demand_mw[i])) md.gross_demand_mw[i] = 0.0
        if (missing(md.must_take_mw[i])) md.must_take_mw[i] = 0.0
        if (missing(md.net_imports_mw[i])) md.net_imports_mw[i] = 0.0
        if (missing(md.observed_price[i])) md.observed_price[i] = 0.0
        if (missing(md.price_cap[i])) md.price_cap[i] = 0.0
        if (missing(md.demand_elasticity[i])) md.demand_elasticity[i] = 0.0
        if (missing(md.fuel_price_multiplier[i])) md.fuel_price_multiplier[i] = 1.0
    }

    md.num_units = g
    md.num_firms = nf
    md.num_hours = t_len
    md.residual_demand_mw = md.gross_demand_mw :- md.must_take_mw :- md.net_imports_mw
    md.dispatchable_capacity_mw = quadsum(md.capacity_mw :* (md.is_must_take :== 0))
    md.base_c1 = md.heat_rate :* md.fuel_price :+ md.variable_om :+ md.emission_rate :* md.emission_price
    return(md)
}

void calibrate_cournot_demand(struct MarketData scalar md, real scalar a_out, real scalar b_out)
{
    real scalar disp_cap, sum_q, avg_p
    real colvector q, idx
    disp_cap = max((md.dispatchable_capacity_mw, 1.0))
    q = md.residual_demand_mw :* (md.residual_demand_mw :> 0.0)
    idx = selectindex((q :> 0.0) :& (md.observed_price :< .))
    sum_q = (rows(idx) > 0 ? quadsum(q[idx]) : 0.0)
    if (sum_q > 0.0) {
        avg_p = clamp_s(quadcross(md.observed_price[idx], q[idx]) / sum_q, 30.0, 250.0)
    }
    else {
        avg_p = 80.0
    }
    a_out = max((2.5 * avg_p, 150.0))
    b_out = max((a_out - 0.5 * avg_p, 20.0)) / disp_cap
}

/* ---- BBW (2002) Deterministic Stack, Elastic DWL, HAC/CR1, & Vectorized MC ---- */

real scalar const_elast_util_int(real scalar p_obs, real scalar q_res, real scalar eps, real scalar q0, real scalar q1)
{
    real scalar exponent
    if (q1 <= q0 | q0 <= 0.0) return(0.0)
    exponent = 1.0 + 1.0 / eps
    if (abs(exponent) < 1e-10) {
        return(p_obs * q_res * ln(q1 / q0))
    }
    return(p_obs * q_res * ((q1 / q_res)^exponent - (q0 / q_res)^exponent) / exponent)
}

real scalar bsearch_ge(real colvector v, real scalar target)
{
    /* Returns smallest 1-based index i in 1..rows(v) with v[i] >= target, or rows(v)+1 if none */
    real scalar lo, hi, mid
    lo = 1
    hi = rows(v) + 1
    while (lo < hi) {
        mid = floor((lo + hi) / 2)
        if (v[mid] < target) lo = mid + 1
        else hi = mid
    }
    return(lo)
}

void clear_step_det_single(
    real colvector c_sorted,
    real colvector k_sorted,
    real colvector cum_cap,
    real colvector cum_cost,
    real scalar q_res,
    real scalar p_obs,
    real scalar price_cap,
    real scalar has_eps,
    real scalar eps,
    real scalar comp_price,
    real scalar prod_cost,
    real scalar ir,
    real scalar sr,
    real scalar dwl
)
{
    real scalar m, k_avail, total_cost, c_min, c_max, tol, idx, prev_cap, prev_cost, dispatch
    real scalar lo, hi, mid, q_lo, d_at_c, q_star, p_star, p_cap_eff, d_at_cap, p_inv_k
    real scalar j, pc, pco, d, c_qstar, c_q0, gross_u

    m = rows(cum_cap)
    k_avail = (m > 0 ? cum_cap[m] : 0.0)
    total_cost = (m > 0 ? cum_cost[m] : 0.0)
    c_min = (m > 0 ? c_sorted[1] : 0.0)
    c_max = (m > 0 ? c_sorted[m] : 0.0)

    if (q_res <= 0.0) {
        comp_price = (m > 0 ? c_min : 0.0)
        prod_cost = 0.0
    }
    else if (m == 0 | q_res > k_avail + 1e-12 * max((k_avail, 1.0))) {
        comp_price = (m > 0 ? max((price_cap, c_max)) : price_cap)
        prod_cost = total_cost
    }
    else {
        tol = 1e-12 * max((q_res, 1.0))
        idx = bsearch_ge(cum_cap :+ tol, q_res)
        if (idx > m) idx = m
        prev_cap = (idx > 1 ? cum_cap[idx - 1] : 0.0)
        prev_cost = (idx > 1 ? cum_cost[idx - 1] : 0.0)
        dispatch = clamp_s(q_res - prev_cap, 0.0, k_sorted[idx])
        comp_price = c_sorted[idx]
        prod_cost = prev_cost + comp_price * dispatch
    }

    ir = min((comp_price, c_max)) * q_res - prod_cost
    sr = max((comp_price - c_max, 0.0)) * q_res

    if (!has_eps) {
        dwl = .
        return
    }
    if (eps == 0.0 | q_res <= 0.0 | p_obs <= 0.0 | k_avail <= 0.0 | m == 0) {
        dwl = 0.0
        return
    }

    /* Binary search first unit j where q_res * (c_sorted[j] / p_obs)^eps <= cum_cap[j] */
    lo = 1
    hi = m + 1
    while (lo < hi) {
        mid = floor((lo + hi) / 2)
        if (c_sorted[mid] <= 0.0) lo = mid + 1
        else if (q_res * (c_sorted[mid] / p_obs)^eps > cum_cap[mid]) lo = mid + 1
        else hi = mid
    }

    if (lo <= m) {
        q_lo = (lo > 1 ? cum_cap[lo - 1] : 0.0)
        d_at_c = q_res * (c_sorted[lo] / p_obs)^eps
        if (d_at_c < q_lo) {
            q_star = q_lo
            p_star = p_obs * (q_lo / q_res)^(1.0 / eps)
        }
        else {
            p_star = c_sorted[lo]
            q_star = d_at_c
        }
    }
    else {
        p_cap_eff = max((price_cap, c_max))
        d_at_cap = q_res * (p_cap_eff / p_obs)^eps
        if (d_at_cap <= k_avail) {
            p_inv_k = p_obs * (k_avail / q_res)^(1.0 / eps)
            p_star = min((p_inv_k, p_cap_eff))
            q_star = k_avail
        }
        else {
            p_star = p_cap_eff
            q_star = k_avail
        }
    }

    if (p_obs > p_star & q_star > q_res) {
        /* cost_at_q(q_star) */
        if (q_star <= 0.0) c_qstar = 0.0
        else if (q_star >= k_avail) c_qstar = total_cost
        else {
            j = bsearch_ge(cum_cap, q_star)
            if (j > m) j = m
            pc = (j > 1 ? cum_cap[j - 1] : 0.0)
            pco = (j > 1 ? cum_cost[j - 1] : 0.0)
            d = clamp_s(q_star - pc, 0.0, k_sorted[j])
            c_qstar = pco + c_sorted[j] * d
        }
        if (q_res <= k_avail) {
            c_q0 = prod_cost
        }
        else {
            real scalar q0_cap
            q0_cap = min((q_res, k_avail))
            if (q0_cap <= 0.0) c_q0 = 0.0
            else if (q0_cap >= k_avail) c_q0 = total_cost
            else {
                j = bsearch_ge(cum_cap, q0_cap)
                if (j > m) j = m
                pc = (j > 1 ? cum_cap[j - 1] : 0.0)
                pco = (j > 1 ? cum_cost[j - 1] : 0.0)
                d = clamp_s(q0_cap - pc, 0.0, k_sorted[j])
                c_q0 = pco + c_sorted[j] * d
            }
        }
        gross_u = const_elast_util_int(p_obs, q_res, eps, q_res, q_star)
        dwl = max((gross_u - (c_qstar - c_q0), 0.0))
    }
    else {
        dwl = 0.0
    }
}

struct BbwInference scalar compute_bbw_inference(
    real colvector dr,
    real colvector exp_v,
    real scalar total_e,
    real scalar total_dr,
    real scalar w_lerner,
    real scalar block_hours
)
{
    struct BbwInference scalar inf
    real scalar t_len, mean_dr, sum_y2, sum_u2, dof_scale, inv_abs_e
    real scalar hac_bw, lag, w, cov_y_hac, cov_u_hac
    real scalar raw_block, cl_size, m_cl, cl_df, cl_scale, cl_y_sq, cl_u_sq
    real scalar start, stop, gy, gu
    real colvector yc, ut

    t_len = rows(dr)
    mean_dr = total_dr / t_len
    inf.mean_hourly_oligopoly_rent = mean_dr
    if (t_len == 1) {
        inf.analytic_se_total_rent = 0.0
        inf.hac_bandwidth = 0
        inf.hac_se_total_rent = 0.0
        inf.num_clusters = 1
        inf.cluster_df = 0
        inf.cluster_se_total_rent = 0.0
        inf.lerner_analytic_se = 0.0
        inf.lerner_hac_se = 0.0
        inf.lerner_cluster_se = 0.0
        inf.hac_z_stat = 0.0
        inf.hac_p_value = 1.0
        inf.cluster_t_stat = 0.0
        inf.cluster_p_value = 1.0
        return(inf)
    }

    yc = dr :- mean_dr
    ut = dr :- w_lerner :* exp_v
    sum_y2 = quadcross(yc, yc)
    sum_u2 = quadcross(ut, ut)
    dof_scale = t_len / (t_len - 1.0)
    inv_abs_e = (abs(total_e) > 0.0 ? 1.0 / abs(total_e) : 0.0)

    inf.analytic_se_total_rent = sqrt(max((dof_scale * sum_y2, 0.0)))
    inf.lerner_analytic_se = sqrt(max((dof_scale * sum_u2, 0.0))) * inv_abs_e

    hac_bw = min((floor(4.0 * ((t_len / 100.0)^(2.0 / 9.0))), t_len - 1))
    inf.hac_bandwidth = hac_bw
    cov_y_hac = sum_y2
    cov_u_hac = sum_u2
    for (lag = 1; lag <= hac_bw; lag++) {
        w = 1.0 - lag / (hac_bw + 1.0)
        cov_y_hac = cov_y_hac + 2.0 * w * quadcross(yc[(1 + lag)..t_len], yc[1..(t_len - lag)])
        cov_u_hac = cov_u_hac + 2.0 * w * quadcross(ut[(1 + lag)..t_len], ut[1..(t_len - lag)])
    }
    inf.hac_se_total_rent = sqrt(max((dof_scale * cov_y_hac, 0.0)))
    inf.lerner_hac_se = sqrt(max((dof_scale * cov_u_hac, 0.0))) * inv_abs_e

    raw_block = max((block_hours, 1))
    cl_size = (t_len >= 2 * raw_block ? raw_block : 1)
    m_cl = ceil(t_len / cl_size)
    cl_df = m_cl - 1
    cl_scale = m_cl / cl_df
    cl_y_sq = 0.0
    cl_u_sq = 0.0
    for (start = 1; start <= t_len; start = start + cl_size) {
        stop = min((start + cl_size - 1, t_len))
        gy = quadsum(yc[start..stop])
        gu = quadsum(ut[start..stop])
        cl_y_sq = cl_y_sq + gy * gy
        cl_u_sq = cl_u_sq + gu * gu
    }
    inf.num_clusters = m_cl
    inf.cluster_df = cl_df
    inf.cluster_se_total_rent = sqrt(max((cl_scale * cl_y_sq, 0.0)))
    inf.lerner_cluster_se = sqrt(max((cl_scale * cl_u_sq, 0.0))) * inv_abs_e

    inf.hac_z_stat = (inf.hac_se_total_rent > 0.0 ? total_dr / inf.hac_se_total_rent : 0.0)
    if (inf.hac_se_total_rent > 0.0) {
        inf.hac_p_value = 2.0 * normal(-abs(inf.hac_z_stat))
    }
    else {
        inf.hac_p_value = (total_dr == 0.0 ? 1.0 : 0.0)
    }

    inf.cluster_t_stat = (inf.cluster_se_total_rent > 0.0 ? total_dr / inf.cluster_se_total_rent : 0.0)
    if (inf.cluster_se_total_rent > 0.0) {
        inf.cluster_p_value = 2.0 * ttail(cl_df, abs(inf.cluster_t_stat))
    }
    else {
        inf.cluster_p_value = (total_dr == 0.0 ? 1.0 : 0.0)
    }
    return(inf)
}

struct BbwResult scalar solve_bbw_deterministic(
    struct MarketData scalar md,
    real scalar derated,
    real scalar default_price_cap,
    real scalar default_elasticity
)
{
    struct BbwResult scalar res
    real colvector disp_idx, hr_d, fp_d, vom_d, er_d, ep_d, caps_d, base_c1
    real colvector ord_b, pos_ord, c_base, k_base, cum_cap_b, cum_cost_b
    real colvector q_res_all, p_obs_all, comp_p, prod_c, inf_r, scar_r, dwls
    real colvector mc_t, ord_t, pos_t, cs, ks, cc, cco, exp_all, dr_all
    real scalar m, t_len, i, t, fm, pcap, eps, has_eps, any_dwl
    real scalar cp, pc, ir, sr, d, acc_cap, acc_cost
    real scalar total_q, total_e, total_pc, total_ir, total_sr, total_dr

    disp_idx = selectindex((md.is_must_take :== 0) :& (md.capacity_mw :> 0.0))
    hr_d = md.heat_rate[disp_idx]
    fp_d = md.fuel_price[disp_idx]
    vom_d = md.variable_om[disp_idx]
    er_d = md.emission_rate[disp_idx]
    ep_d = md.emission_price[disp_idx]
    caps_d = (derated ? (1.0 :- md.efor[disp_idx]) :* md.capacity_mw[disp_idx] : md.capacity_mw[disp_idx])
    base_c1 = hr_d :* fp_d :+ vom_d :+ er_d :* ep_d

    ord_b = order((base_c1, (1::rows(base_c1))), (1, 2))
    pos_ord = ord_b[selectindex(caps_d[ord_b] :> 0.0)]
    c_base = base_c1[pos_ord]
    k_base = caps_d[pos_ord]
    m = rows(c_base)
    cum_cap_b = J(m, 1, 0.0)
    cum_cost_b = J(m, 1, 0.0)
    acc_cap = 0.0
    acc_cost = 0.0
    for (i = 1; i <= m; i++) {
        acc_cap = acc_cap + k_base[i]
        acc_cost = acc_cost + c_base[i] * k_base[i]
        cum_cap_b[i] = acc_cap
        cum_cost_b[i] = acc_cost
    }

    q_res_all = md.residual_demand_mw
    p_obs_all = md.observed_price
    t_len = md.num_hours
    comp_p = J(t_len, 1, 0.0)
    prod_c = J(t_len, 1, 0.0)
    inf_r = J(t_len, 1, 0.0)
    scar_r = J(t_len, 1, 0.0)
    dwls = J(t_len, 1, 0.0)
    any_dwl = 0

    cp = 0.0; pc = 0.0; ir = 0.0; sr = 0.0; d = 0.0
    for (t = 1; t <= t_len; t++) {
        fm = md.fuel_price_multiplier[t]
        pcap = (md.has_price_cap[t] ? md.price_cap[t] : default_price_cap)
        if (md.has_elasticity[t]) {
            has_eps = 1
            eps = md.demand_elasticity[t]
        }
        else if (!missing(default_elasticity)) {
            has_eps = 1
            eps = default_elasticity
        }
        else {
            has_eps = 0
            eps = 0.0
        }

        if (abs(fm - 1.0) <= 1e-15) {
            clear_step_det_single(c_base, k_base, cum_cap_b, cum_cost_b, q_res_all[t], p_obs_all[t], pcap, has_eps, eps, cp, pc, ir, sr, d)
        }
        else {
            mc_t = hr_d :* (fp_d :* fm) :+ vom_d :+ er_d :* ep_d
            ord_t = order((mc_t, (1::rows(mc_t))), (1, 2))
            pos_t = ord_t[selectindex(caps_d[ord_t] :> 0.0)]
            cs = mc_t[pos_t]
            ks = caps_d[pos_t]
            cc = J(rows(cs), 1, 0.0)
            cco = J(rows(cs), 1, 0.0)
            acc_cap = 0.0
            acc_cost = 0.0
            for (i = 1; i <= rows(cs); i++) {
                acc_cap = acc_cap + ks[i]
                acc_cost = acc_cost + cs[i] * ks[i]
                cc[i] = acc_cap
                cco[i] = acc_cost
            }
            clear_step_det_single(cs, ks, cc, cco, q_res_all[t], p_obs_all[t], pcap, has_eps, eps, cp, pc, ir, sr, d)
        }
        comp_p[t] = cp
        prod_c[t] = pc
        inf_r[t] = ir
        scar_r[t] = sr
        if (has_eps) {
            any_dwl = 1
            dwls[t] = d
        }
    }

    exp_all = p_obs_all :* q_res_all
    dr_all = (p_obs_all :- comp_p) :* q_res_all

    total_q = quadsum(q_res_all)
    total_e = quadsum(exp_all)
    total_pc = quadsum(prod_c)
    total_ir = quadsum(inf_r)
    total_sr = quadsum(scar_r)
    total_dr = quadsum(dr_all)

    res.num_hours = t_len
    res.total_residual_energy_mwh = total_q
    res.total_observed_expenditure = total_e
    res.total_production_cost = total_pc
    res.total_inframarginal_rent = total_ir
    res.total_scarcity_rent = total_sr
    res.total_oligopoly_rent = total_dr
    res.weighted_observed_price = (abs(total_q) > 0.0 ? total_e / total_q : 0.0)
    res.weighted_competitive_price = (abs(total_q) > 0.0 ? quadcross(comp_p, q_res_all) / total_q : 0.0)
    res.weighted_lerner_index = (abs(total_e) > 0.0 ? total_dr / total_e : 0.0)
    res.oligopoly_rent_mc_se = 0.0
    res.decomposition_residual = abs(total_e - (total_pc + total_ir + total_sr + total_dr))
    res.total_deadweight_loss = (any_dwl ? quadsum(dwls) : .)
    res.inference = compute_bbw_inference(dr_all, exp_all, total_e, total_dr, res.weighted_lerner_index, 24)
    res.comp_prices = comp_p
    return(res)
}

struct BbwBenchOut scalar solve_bbw_mc_and_bootstrap(
    struct MarketData scalar md,
    real scalar num_draws,
    real scalar bootstrap_reps,
    real scalar block_hours,
    real scalar default_price_cap
)
{
    struct BbwBenchOut scalar out
    struct BbwInference scalar inf
    real colvector disp_idx, base_c1, caps_d, efor_d, ord, c_sorted, k_sorted, avail_p
    real colvector q_res, p_obs, pcaps, comp_prices_h, comp_price_se_h, pc_h, ir_h, sr_h, exp_all, dr_all, pcq_all
    real scalar g_d, t_len, static_fm, h0, h1, batch_h, n_h, n_tot, i, h
    real rowvector q_rep, pcap_rep, tol, k_tot, any_av, short_flag, p_draw, c_draw, ir_draw, sr_draw
    real rowvector c_min_d, c_max_d, thresh, p_sum_row, c_sum_row, ir_sum_row, sr_sum_row, prev_k, prev_c, k_marg, partial
    real rowvector neg_cols, short_cols
    real scalar c_i, col_idx, r_scan
    real matrix avail_m, k_mat, cum_k, ck_mat, ck_cum, below, is_idx, prev_idx
    real scalar total_q, total_e, total_dr, w_lerner

    disp_idx = selectindex((md.is_must_take :== 0) :& (md.capacity_mw :> 0.0))
    base_c1 = md.base_c1[disp_idx]
    caps_d = md.capacity_mw[disp_idx]
    efor_d = md.efor[disp_idx]
    ord = order((base_c1, (1::rows(base_c1))), (1, 2))
    c_sorted = base_c1[ord]
    k_sorted = caps_d[ord]
    avail_p = 1.0 :- efor_d[ord]
    g_d = rows(c_sorted)
    t_len = md.num_hours
    q_res = md.residual_demand_mw
    p_obs = md.observed_price
    pcaps = md.has_price_cap :* md.price_cap :+ (1.0 :- md.has_price_cap) :* default_price_cap

    comp_prices_h = J(t_len, 1, 0.0)
    comp_price_se_h = J(t_len, 1, 0.0)
    pc_h = J(t_len, 1, 0.0)
    ir_h = J(t_len, 1, 0.0)
    sr_h = J(t_len, 1, 0.0)
    static_fm = (max(abs(md.fuel_price_multiplier :- 1.0)) <= 1e-15)

    if (static_fm & g_d > 0) {
        /* Vectorized batches of (hours x draws) keeping working matrix <= ~65 MB */
        batch_h = max((1, min((t_len, floor(200000 / max((num_draws * g_d, 1)))))))
        if (g_d <= 200 & batch_h < 60) batch_h = min((t_len, 60))
        if (g_d > 200) batch_h = min((t_len, max((1, floor(6000 / max((num_draws, 1)))))))

        for (h0 = 1; h0 <= t_len; h0 = h0 + batch_h) {
            h1 = min((t_len, h0 + batch_h - 1))
            n_h = h1 - h0 + 1
            n_tot = n_h * num_draws

            avail_m = (runiform(g_d, n_tot) :< avail_p)
            k_mat = avail_m :* k_sorted
            cum_k = k_mat
            ck_mat = k_mat :* c_sorted
            ck_cum = ck_mat
            for (i = 2; i <= g_d; i++) {
                cum_k[i, .] = cum_k[i - 1, .] :+ k_mat[i, .]
                ck_cum[i, .] = ck_cum[i - 1, .] :+ ck_mat[i, .]
            }

            q_rep = J(1, n_tot, 0.0)
            pcap_rep = J(1, n_tot, 0.0)
            for (i = 1; i <= n_h; i++) {
                q_rep[1, ((i - 1) * num_draws + 1)..(i * num_draws)] = J(1, num_draws, q_res[h0 + i - 1])
                pcap_rep[1, ((i - 1) * num_draws + 1)..(i * num_draws)] = J(1, num_draws, pcaps[h0 + i - 1])
            }
            tol = 1e-12 :* rowmax((q_rep', J(n_tot, 1, 1.0)))'
            k_tot = cum_k[g_d, .]
            any_av = (k_tot :> 0.0)
            short_flag = ((any_av :== 0) :| (q_rep :> (k_tot :+ 1e-12 :* rowmax((k_tot', J(n_tot, 1, 1.0)))')))

            /* Exact draw-specific c_min_d (only needed when q_rep <= 0) and c_max_d (only needed on shortages;
               for non-shortage draws p_draw <= c_max_d <= c_sorted[g_d], so min/max outcomes are bit-for-bit identical) */
            c_min_d = J(1, n_tot, 0.0)
            neg_cols = selectindex((q_rep :<= 0.0) :& any_av)
            for (c_i = 1; c_i <= cols(neg_cols); c_i++) {
                col_idx = neg_cols[c_i]
                for (r_scan = 1; r_scan <= g_d; r_scan++) {
                    if (avail_m[r_scan, col_idx] != 0) {
                        c_min_d[col_idx] = c_sorted[r_scan]
                        break
                    }
                }
            }
            c_max_d = any_av :* c_sorted[g_d]
            short_cols = selectindex(short_flag :& any_av)
            for (c_i = 1; c_i <= cols(short_cols); c_i++) {
                col_idx = short_cols[c_i]
                for (r_scan = g_d; r_scan >= 1; r_scan--) {
                    if (avail_m[r_scan, col_idx] != 0) {
                        c_max_d[col_idx] = c_sorted[r_scan]
                        break
                    }
                }
            }

            thresh = q_rep :- tol
            below = (cum_k :< thresh)
            is_idx = J(g_d, n_tot, 0.0)
            is_idx[1, .] = (below[1, .] :== 0)
            if (g_d > 1) {
                is_idx[2..g_d, .] = below[1..(g_d - 1), .] :- below[2..g_d, .]
            }

            p_draw = c_sorted' * is_idx
            p_draw = p_draw :+ (rowmax((pcap_rep', c_max_d'))' :- p_draw) :* short_flag
            p_draw = p_draw :+ (c_min_d :- p_draw) :* (q_rep :<= 0.0)

            /* Production cost = cumulative cost strictly below marginal unit + partial marginal dispatch */
            prev_idx = J(g_d, n_tot, 0.0)
            if (g_d > 1) {
                prev_idx[1..(g_d - 1), .] = is_idx[2..g_d, .]
            }
            prev_k = colsum(cum_k :* prev_idx)
            prev_c = colsum(ck_cum :* prev_idx)
            k_marg = colsum(k_mat :* is_idx)
            partial = q_rep :- prev_k
            partial = partial :* (partial :> 0.0)
            partial = partial :+ (k_marg :- partial) :* (partial :> k_marg)
            c_draw = prev_c :+ (c_sorted' * is_idx) :* partial
            c_draw = c_draw :+ (ck_cum[g_d, .] :- c_draw) :* short_flag
            c_draw = c_draw :* (q_rep :> 0.0)

            ir_draw = rowmin((p_draw', c_max_d'))' :* q_rep :- c_draw
            sr_draw = (p_draw :- c_max_d) :* ((p_draw :- c_max_d) :> 0.0) :* q_rep

            for (i = 1; i <= n_h; i++) {
                p_sum_row = p_draw[1, ((i - 1) * num_draws + 1)..(i * num_draws)]
                c_sum_row = c_draw[1, ((i - 1) * num_draws + 1)..(i * num_draws)]
                ir_sum_row = ir_draw[1, ((i - 1) * num_draws + 1)..(i * num_draws)]
                sr_sum_row = sr_draw[1, ((i - 1) * num_draws + 1)..(i * num_draws)]
                comp_prices_h[h0 + i - 1] = quadsum(p_sum_row) / num_draws
                if (num_draws >= 2) {
                    comp_price_se_h[h0 + i - 1] = sqrt(quadvariance(p_sum_row') / num_draws)
                }
                pc_h[h0 + i - 1] = quadsum(c_sum_row) / num_draws
                ir_h[h0 + i - 1] = quadsum(ir_sum_row) / num_draws
                sr_h[h0 + i - 1] = quadsum(sr_sum_row) / num_draws
            }
        }
    }
    else if (g_d > 0) {
        real colvector hr_d, fp_d, vom_d, er_d, ep_d, mc_t, ord_t, cs, ks, ap
        real scalar fm, qr, tol_s
        hr_d = md.heat_rate[disp_idx]
        fp_d = md.fuel_price[disp_idx]
        vom_d = md.variable_om[disp_idx]
        er_d = md.emission_rate[disp_idx]
        ep_d = md.emission_price[disp_idx]

        for (h = 1; h <= t_len; h++) {
            fm = md.fuel_price_multiplier[h]
            mc_t = hr_d :* (fp_d :* fm) :+ vom_d :+ er_d :* ep_d
            ord_t = order((mc_t, (1::rows(mc_t))), (1, 2))
            cs = mc_t[ord_t]
            ks = caps_d[ord_t]
            ap = 1.0 :- efor_d[ord_t]

            avail_m = (runiform(g_d, num_draws) :< ap)
            k_mat = avail_m :* ks
            cum_k = k_mat
            ck_mat = k_mat :* cs
            ck_cum = ck_mat
            for (i = 2; i <= g_d; i++) {
                cum_k[i, .] = cum_k[i - 1, .] :+ k_mat[i, .]
                ck_cum[i, .] = ck_cum[i - 1, .] :+ ck_mat[i, .]
            }
            k_tot = cum_k[g_d, .]
            any_av = (k_tot :> 0.0)
            qr = q_res[h]
            if (qr <= 0.0) {
                c_min_d = J(1, num_draws, 0.0)
                neg_cols = selectindex(any_av)
                for (c_i = 1; c_i <= cols(neg_cols); c_i++) {
                    col_idx = neg_cols[c_i]
                    for (r_scan = 1; r_scan <= g_d; r_scan++) {
                        if (avail_m[r_scan, col_idx] != 0) {
                            c_min_d[col_idx] = cs[r_scan]
                            break
                        }
                    }
                }
                p_draw = c_min_d
                comp_prices_h[h] = quadsum(p_draw) / num_draws
                if (num_draws >= 2) comp_price_se_h[h] = sqrt(quadvariance(p_draw') / num_draws)
                pc_h[h] = 0.0
                ir_h[h] = comp_prices_h[h] * qr
                sr_h[h] = 0.0
            }
            else {
                tol_s = 1e-12 * max((qr, 1.0))
                short_flag = ((any_av :== 0) :| (qr :> (k_tot :+ 1e-12 :* rowmax((k_tot', J(num_draws, 1, 1.0)))')))
                c_max_d = any_av :* cs[g_d]
                short_cols = selectindex(short_flag :& any_av)
                for (c_i = 1; c_i <= cols(short_cols); c_i++) {
                    col_idx = short_cols[c_i]
                    for (r_scan = g_d; r_scan >= 1; r_scan--) {
                        if (avail_m[r_scan, col_idx] != 0) {
                            c_max_d[col_idx] = cs[r_scan]
                            break
                        }
                    }
                }
                below = (cum_k :< (qr - tol_s))
                is_idx = J(g_d, num_draws, 0.0)
                is_idx[1, .] = (below[1, .] :== 0)
                if (g_d > 1) {
                    is_idx[2..g_d, .] = below[1..(g_d - 1), .] :- below[2..g_d, .]
                }
                p_draw = cs' * is_idx
                p_draw = p_draw :+ (rowmax((J(num_draws, 1, pcaps[h]), c_max_d'))' :- p_draw) :* short_flag
                prev_idx = J(g_d, num_draws, 0.0)
                if (g_d > 1) {
                    prev_idx[1..(g_d - 1), .] = is_idx[2..g_d, .]
                }
                prev_k = colsum(cum_k :* prev_idx)
                prev_c = colsum(ck_cum :* prev_idx)
                k_marg = colsum(k_mat :* is_idx)
                partial = qr :- prev_k
                partial = partial :* (partial :> 0.0)
                partial = partial :+ (k_marg :- partial) :* (partial :> k_marg)
                c_draw = prev_c :+ (cs' * is_idx) :* partial
                c_draw = c_draw :+ (ck_cum[g_d, .] :- c_draw) :* short_flag
                ir_draw = rowmin((p_draw', c_max_d'))' :* qr :- c_draw
                sr_draw = (p_draw :- c_max_d) :* ((p_draw :- c_max_d) :> 0.0) :* qr
                comp_prices_h[h] = quadsum(p_draw) / num_draws
                if (num_draws >= 2) comp_price_se_h[h] = sqrt(quadvariance(p_draw') / num_draws)
                pc_h[h] = quadsum(c_draw) / num_draws
                ir_h[h] = quadsum(ir_draw) / num_draws
                sr_h[h] = quadsum(sr_draw) / num_draws
            }
        }
    }

    exp_all = p_obs :* q_res
    dr_all = (p_obs :- comp_prices_h) :* q_res
    pcq_all = comp_prices_h :* q_res
    total_q = quadsum(q_res)
    total_e = quadsum(exp_all)
    total_dr = quadsum(dr_all)
    w_lerner = (abs(total_e) > 0.0 ? total_dr / total_e : 0.0)

    /* Full analytic / Newey-West HAC / CR1 inference + 1,000-draw Rademacher sign-permutation */
    inf = compute_bbw_inference(dr_all, exp_all, total_e, total_dr, w_lerner, block_hours)
    real scalar raw_blk, cl_sz, m_cl, b_i, b_s, b_e, obs_abs, perm_exc
    real colvector raw_blocks, perm_sums
    real matrix signs_m
    raw_blk = max((block_hours, 1))
    cl_sz = (t_len >= 2 * raw_blk ? raw_blk : 1)
    m_cl = ceil(t_len / cl_sz)
    raw_blocks = J(m_cl, 1, 0.0)
    b_i = 0
    for (b_s = 1; b_s <= t_len; b_s = b_s + cl_sz) {
        b_i = b_i + 1
        b_e = min((b_s + cl_sz - 1, t_len))
        raw_blocks[b_i] = quadsum(dr_all[b_s..b_e])
    }
    signs_m = (runiform(1000, m_cl) :< 0.5) :* 2.0 :- 1.0
    perm_sums = abs(signs_m * raw_blocks)
    obs_abs = abs(total_dr)
    perm_exc = quadsum(perm_sums :+ 1e-12 * (1.0 + obs_abs) :>= obs_abs)

    /* Full 4-series circular moving-block bootstrap matching Rust and Python */
    real scalar bs_se, bl, full_b, tail_l, r, _dummy
    real colvector ext_dr, cs_dr, bdr, sdr, ext_e, cs_e, be, se_v, ext_q, cs_q, bq, sq_v
    real colvector ext_pcq, cs_pcq, bpcq, spcq_v, starts, t_starts, offs, b_lerner, b_cp
    if (bootstrap_reps > 1) {
        bl = max((1, min((block_hours, t_len))))
        full_b = floor(t_len / bl)
        tail_l = mod(t_len, bl)
        ext_dr = (bl > 1 ? (dr_all \ dr_all[1..(bl - 1)]) : dr_all)
        cs_dr = 0.0 \ runningsum(ext_dr)
        bdr = cs_dr[(bl + 1)..(bl + t_len)] :- cs_dr[1..t_len]
        ext_e = (bl > 1 ? (exp_all \ exp_all[1..(bl - 1)]) : exp_all)
        cs_e = 0.0 \ runningsum(ext_e)
        be = cs_e[(bl + 1)..(bl + t_len)] :- cs_e[1..t_len]
        ext_q = (bl > 1 ? (q_res \ q_res[1..(bl - 1)]) : q_res)
        cs_q = 0.0 \ runningsum(ext_q)
        bq = cs_q[(bl + 1)..(bl + t_len)] :- cs_q[1..t_len]
        ext_pcq = (bl > 1 ? (pcq_all \ pcq_all[1..(bl - 1)]) : pcq_all)
        cs_pcq = 0.0 \ runningsum(ext_pcq)
        bpcq = cs_pcq[(bl + 1)..(bl + t_len)] :- cs_pcq[1..t_len]

        sdr = J(bootstrap_reps, 1, 0.0)
        se_v = J(bootstrap_reps, 1, 0.0)
        sq_v = J(bootstrap_reps, 1, 0.0)
        spcq_v = J(bootstrap_reps, 1, 0.0)
        for (r = 1; r <= bootstrap_reps; r++) {
            starts = floor(runiform(full_b, 1) :* t_len) :+ 1
            sdr[r] = (full_b > 0 ? quadsum(bdr[starts]) : 0.0)
            se_v[r] = (full_b > 0 ? quadsum(be[starts]) : 0.0)
            sq_v[r] = (full_b > 0 ? quadsum(bq[starts]) : 0.0)
            spcq_v[r] = (full_b > 0 ? quadsum(bpcq[starts]) : 0.0)
            if (tail_l > 0) {
                t_starts = floor(runiform(1, 1) * t_len)
                offs = mod(t_starts :+ (0::(tail_l - 1)), t_len) :+ 1
                sdr[r] = sdr[r] + quadsum(dr_all[offs])
                se_v[r] = se_v[r] + quadsum(exp_all[offs])
                sq_v[r] = sq_v[r] + quadsum(q_res[offs])
                spcq_v[r] = spcq_v[r] + quadsum(pcq_all[offs])
            }
        }
        b_lerner = sdr :/ (abs(se_v) :+ (abs(se_v) :== 0.0)) :* (abs(se_v) :> 0.0)
        b_cp = spcq_v :/ (abs(sq_v) :+ (abs(sq_v) :== 0.0)) :* (abs(sq_v) :> 0.0)
        bs_se = sqrt(quadvariance(sdr))
        _dummy = quantile_type7_sorted(sort(sdr, 1), 0.025) + quantile_type7_sorted(sort(b_lerner, 1), 0.975) + sqrt(quadvariance(b_cp)) + perm_exc + inf.hac_se_total_rent
    }
    else {
        bs_se = 0.0
    }

    out.weighted_observed_price = (abs(total_q) > 0.0 ? total_e / total_q : 0.0)
    out.weighted_competitive_price = (abs(total_q) > 0.0 ? quadcross(comp_prices_h, q_res) / total_q : 0.0)
    out.total_oligopoly_rent = total_dr
    out.bbw_weighted_lerner_index = w_lerner
    out.bootstrap_rent_se = bs_se
    return(out)
}

/* ---- Pivotal Supplier (PSI / RSI / TPS / HHI / Sheffrin OLS / Welch / Perm) ---- */

void ols_with_robust_se(
    real colvector x_vec,
    real colvector y_vec,
    real colvector clusters,
    real scalar slope,
    real scalar se_hc1,
    real scalar se_hac,
    real scalar se_cl,
    real scalar p_hac,
    real scalar r2
)
{
    real scalar n, k, df_resid, tss, rss, hc1_scale, bw, lag, w
    real scalar g_cl, cr1_scale, i, c_idx, t_hac
    real matrix X, XtX_inv, ux, gamma0, cov_hc1, meat_hac, gl, cov_hac
    real matrix scores, meat_cl, cov_cl
    real colvector beta, resid, uniq_cl

    n = rows(y_vec)
    k = 2
    df_resid = n - k
    X = J(n, 1, 1.0), x_vec
    XtX_inv = invsym(quadcross(X, X))
    beta = XtX_inv * quadcross(X, y_vec)
    resid = y_vec :- X * beta
    tss = quadcross(y_vec :- mean(y_vec), y_vec :- mean(y_vec))
    rss = quadcross(resid, resid)
    r2 = (tss > 0.0 ? 1.0 - rss / tss : 0.0)

    ux = X :* resid
    gamma0 = quadcross(ux, ux)
    hc1_scale = n / df_resid
    cov_hc1 = XtX_inv * (hc1_scale * gamma0) * XtX_inv
    se_hc1 = sqrt(max((cov_hc1[2, 2], 0.0)))

    bw = min((floor(4.0 * ((n / 100.0)^(2.0 / 9.0))), n - 1))
    meat_hac = gamma0
    for (lag = 1; lag <= bw; lag++) {
        w = 1.0 - lag / (bw + 1.0)
        gl = quadcross(ux[(1 + lag)..n, .], ux[1..(n - lag), .])
        meat_hac = meat_hac + w * (gl + gl')
    }
    cov_hac = XtX_inv * (hc1_scale * meat_hac) * XtX_inv
    se_hac = sqrt(max((cov_hac[2, 2], 0.0)))
    slope = beta[2]
    t_hac = (se_hac > 0.0 ? slope / se_hac : 0.0)
    if (se_hac > 0.0) {
        p_hac = 2.0 * ttail(df_resid, abs(t_hac))
    }
    else {
        p_hac = (slope == 0.0 ? 1.0 : 0.0)
    }

    uniq_cl = uniqrows(clusters)
    g_cl = rows(uniq_cl)
    if (g_cl >= 2) {
        scores = J(g_cl, k, 0.0)
        /* Fast map since clusters are sorted or arbitrary integers */
        for (i = 1; i <= n; i++) {
            c_idx = bsearch_ge(uniq_cl, clusters[i])
            scores[c_idx, .] = scores[c_idx, .] + ux[i, .]
        }
        cr1_scale = (g_cl / (g_cl - 1.0)) * ((n - 1.0) / df_resid)
        meat_cl = cr1_scale * quadcross(scores, scores)
        cov_cl = XtX_inv * meat_cl * XtX_inv
        se_cl = sqrt(max((cov_cl[2, 2], 0.0)))
    }
    else {
        se_cl = .
    }
}

struct PivotalResult scalar solve_pivotal(
    struct MarketData scalar md,
    real scalar derated,
    real scalar rsi_warning,
    real scalar joint_k,
    real scalar run_permutation
)
{
    struct PivotalResult scalar res
    real scalar n_firms, i, f, tot_cap, cap_hhi, net_tot, net_hhi, any_strat
    real scalar max_strat_cap, max_strat_net_cap, top_k_sum, n_pos, n_nonpos
    real colvector firm_caps, unit_caps, shares, net_caps, net_shares
    real colvector strat_mask, strat_caps_sorted, q_res, pos_idx, q_pos
    real colvector market_rsi_pos, market_rsi_net_pos, joint_k_rsi_pos, sx
    real colvector probs, p_pos, cl_pos, tight_idx, uncon_idx, p_t, p_u

    n_firms = md.num_firms
    firm_caps = J(n_firms, 1, 0.0)
    unit_caps = (derated ? (1.0 :- md.efor) :* md.capacity_mw : md.capacity_mw)
    for (i = 1; i <= md.num_units; i++) {
        if (md.is_must_take[i] == 0) {
            f = md.firm_ids[i]
            firm_caps[f] = firm_caps[f] + unit_caps[i]
        }
    }

    tot_cap = quadsum(firm_caps)
    shares = (tot_cap > 0.0 ? firm_caps :/ tot_cap : J(n_firms, 1, 0.0))
    cap_hhi = 10000.0 * quadcross(shares, shares)

    net_caps = firm_caps :- md.firm_forward_mw
    net_caps = net_caps :* (net_caps :> 0.0)
    net_tot = quadsum(net_caps)
    net_shares = (net_tot > 0.0 ? net_caps :/ net_tot : J(n_firms, 1, 0.0))
    net_hhi = 10000.0 * quadcross(net_shares, net_shares)

    any_strat = (quadsum(md.firm_is_strategic) > 0)
    strat_mask = (any_strat ? md.firm_is_strategic : J(n_firms, 1, 1))
    real colvector strat_caps, strat_net_caps
    strat_caps = firm_caps[selectindex(strat_mask)]
    strat_net_caps = net_caps[selectindex(strat_mask)]
    max_strat_cap = max(strat_caps)
    max_strat_net_cap = max(strat_net_caps)

    strat_caps_sorted = sort(strat_caps, -1)
    top_k_sum = quadsum(strat_caps_sorted[1..min((joint_k, rows(strat_caps_sorted)))])

    q_res = md.residual_demand_mw
    pos_idx = selectindex(q_res :> 0.0)
    n_pos = rows(pos_idx)
    n_nonpos = md.num_hours - n_pos

    res.total_hours = md.num_hours
    res.positive_demand_hours = n_pos
    res.non_positive_demand_hours = n_nonpos
    res.capacity_hhi = cap_hhi
    res.mean_net_capacity_hhi = net_hhi
    res.full_rsi = J(md.num_hours, 1, .)

    if (n_pos > 0) {
        q_pos = q_res[pos_idx]
        market_rsi_pos = (tot_cap - max_strat_cap) :/ q_pos
        market_rsi_net_pos = (tot_cap - max_strat_net_cap) :/ q_pos
        joint_k_rsi_pos = (tot_cap - top_k_sum) :/ q_pos
        res.full_rsi[pos_idx] = market_rsi_pos

        res.mean_market_rsi = mean(market_rsi_pos)
        res.std_market_rsi = (n_pos > 1 ? sqrt(quadvariance(market_rsi_pos)) : 0.0)
        res.load_weighted_market_rsi = quadcross(market_rsi_pos, q_pos) / quadsum(q_pos)
        res.min_market_rsi = min(market_rsi_pos)

        sx = sort(market_rsi_pos, 1)
        probs = (0.01 \ 0.05 \ 0.10 \ 0.25 \ 0.50 \ 0.75 \ 0.90 \ 0.95 \ 0.99)
        res.quantiles = J(9, 1, 0.0)
        for (i = 1; i <= 9; i++) {
            res.quantiles[i] = quantile_type7_sorted(sx, probs[i])
        }
        res.has_quantiles = 1

        res.share_hours_rsi_below_1 = mean(market_rsi_pos :< 1.0)
        res.share_hours_rsi_below_warning = mean(market_rsi_pos :< rsi_warning)
        res.share_hours_net_rsi_below_1 = mean(market_rsi_net_pos :< 1.0)
        res.share_hours_joint_k_pivotal = mean(joint_k_rsi_pos :< 1.0)

        res.firm_piv_hours = J(n_firms, 1, 0)
        for (f = 1; f <= n_firms; f++) {
            res.firm_piv_hours[f] = quadsum((tot_cap - firm_caps[f]) :< q_pos)
        }

        p_pos = md.observed_price[pos_idx]
        cl_pos = floor(md.hours[pos_idx] :/ 24.0)
        if (n_pos >= 3 & quadvariance(market_rsi_pos) > 1e-20) {
            real scalar s_sl, s_hc1, s_hac, s_cl, s_p, s_r2
            s_sl = 0.0; s_hc1 = 0.0; s_hac = 0.0; s_cl = 0.0; s_p = 0.0; s_r2 = 0.0
            ols_with_robust_se(market_rsi_pos, p_pos, cl_pos, s_sl, s_hc1, s_hac, s_cl, s_p, s_r2)
            res.diag.sheffrin_rsi_slope = s_sl
            res.diag.sheffrin_rsi_hc1_se = s_hc1
            res.diag.sheffrin_rsi_hac_se = s_hac
            res.diag.sheffrin_rsi_cluster_se = s_cl
            res.diag.sheffrin_rsi_hac_p_value = s_p
            res.diag.sheffrin_r_squared = s_r2
        }
        else {
            res.diag.sheffrin_rsi_slope = .
            res.diag.sheffrin_rsi_hc1_se = .
            res.diag.sheffrin_rsi_hac_se = .
            res.diag.sheffrin_rsi_cluster_se = .
            res.diag.sheffrin_rsi_hac_p_value = .
            res.diag.sheffrin_r_squared = .
        }

        tight_idx = selectindex(market_rsi_pos :< rsi_warning)
        uncon_idx = selectindex(market_rsi_pos :>= rsi_warning)
        p_t = (rows(tight_idx) > 0 ? p_pos[tight_idx] : J(0, 1, 0.0))
        p_u = (rows(uncon_idx) > 0 ? p_pos[uncon_idx] : J(0, 1, 0.0))
        res.diag.mean_price_tight_hours = (rows(p_t) > 0 ? mean(p_t) : .)
        res.diag.mean_price_unconstrained_hours = (rows(p_u) > 0 ? mean(p_u) : .)
        if (!missing(res.diag.mean_price_tight_hours) & !missing(res.diag.mean_price_unconstrained_hours)) {
            res.diag.tight_price_premium = res.diag.mean_price_tight_hours - res.diag.mean_price_unconstrained_hours
        }
        else {
            res.diag.tight_price_premium = .
        }

        if (rows(p_t) >= 2 & rows(p_u) >= 2) {
            real scalar v1, v2, denom, t_val, df_ws
            v1 = quadvariance(p_t) / rows(p_t)
            v2 = quadvariance(p_u) / rows(p_u)
            denom = v1 + v2
            if (denom > 0.0) {
                t_val = res.diag.tight_price_premium / sqrt(denom)
                df_ws = max((1.0, (denom * denom) / ((v1 * v1) / (rows(p_t) - 1.0) + (v2 * v2) / (rows(p_u) - 1.0))))
                res.diag.welch_t_stat = t_val
                res.diag.welch_p_value = 2.0 * ttail(df_ws, abs(t_val))
            }
            else {
                res.diag.welch_t_stat = 0.0
                res.diag.welch_p_value = (res.diag.tight_price_premium == 0.0 ? 1.0 : 0.0)
            }
        }
        else {
            res.diag.welch_t_stat = .
            res.diag.welch_p_value = .
        }

        if (run_permutation & rows(p_t) > 0 & rows(p_t) < n_pos) {
            real scalar obs_d, tot_sum, k_s, u_s, exceed, r, st, j_r, idx_tmp
            real colvector pool, samp
            obs_d = abs(missing(res.diag.tight_price_premium) ? 0.0 : res.diag.tight_price_premium)
            tot_sum = quadsum(p_pos)
            k_s = rows(p_t)
            u_s = n_pos - k_s
            exceed = 0
            pool = 1::n_pos
            for (r = 1; r <= 1000; r++) {
                /* Partial Fisher-Yates without replacement on k_s elements */
                for (i = 1; i <= k_s; i++) {
                    j_r = i + floor(runiform(1, 1) * (n_pos - i + 1))
                    idx_tmp = pool[i]
                    pool[i] = pool[j_r]
                    pool[j_r] = idx_tmp
                }
                samp = pool[1..k_s]
                st = quadsum(p_pos[samp])
                if (abs(st / k_s - (tot_sum - st) / u_s) + 1e-12 * (1.0 + obs_d) >= obs_d) {
                    exceed = exceed + 1
                }
            }
            res.diag.permutation_p_value = (exceed + 1.0) / 1001.0
        }
        else {
            res.diag.permutation_p_value = .
        }
    }
    else {
        res.mean_market_rsi = .
        res.std_market_rsi = .
        res.load_weighted_market_rsi = .
        res.min_market_rsi = .
        res.quantiles = J(0, 1, 0.0)
        res.has_quantiles = 0
        res.share_hours_rsi_below_1 = 0.0
        res.share_hours_rsi_below_warning = 0.0
        res.share_hours_net_rsi_below_1 = 0.0
        res.share_hours_joint_k_pivotal = 0.0
        res.firm_piv_hours = J(n_firms, 1, 0)
        res.diag.sheffrin_rsi_slope = .
        res.diag.sheffrin_rsi_hc1_se = .
        res.diag.sheffrin_rsi_hac_se = .
        res.diag.sheffrin_rsi_cluster_se = .
        res.diag.sheffrin_rsi_hac_p_value = .
        res.diag.sheffrin_r_squared = .
        res.diag.mean_price_tight_hours = .
        res.diag.mean_price_unconstrained_hours = .
        res.diag.tight_price_premium = .
        res.diag.welch_t_stat = .
        res.diag.welch_p_value = .
        res.diag.permutation_p_value = .
    }
    return(res)
}

/* ---- Cournot-Nash Single-Node Water-Filling IBR ---- */

void build_supply_segs_into(
    real colvector c1_in,
    real colvector c2_in,
    real colvector cap_in,
    real colvector out_ps,
    real colvector out_qls,
    real colvector out_qrs,
    real colvector out_sls,
    real scalar k_tot
)
{
    real colvector pos_idx, c1, c2, cap, ord
    real matrix ev
    real scalar n, ne, i, cur_q, cur_sl, prev_p, p, ql, jmp, ds, inv, ns

    pos_idx = selectindex(cap_in :> 0.0)
    n = rows(pos_idx)
    if (n == 0) {
        out_ps = J(0, 1, 0.0)
        out_qls = J(0, 1, 0.0)
        out_qrs = J(0, 1, 0.0)
        out_sls = J(0, 1, 0.0)
        k_tot = 0.0
        return
    }
    c1 = c1_in[pos_idx]
    c2 = c2_in[pos_idx]
    cap = cap_in[pos_idx]
    k_tot = quadsum(cap)

    ev = J(2 * n, 3, 0.0)
    ne = 0
    for (i = 1; i <= n; i++) {
        if (c2[i] == 0.0) {
            ne = ne + 1
            ev[ne, .] = (c1[i], cap[i], 0.0)
        }
        else {
            inv = 1.0 / c2[i]
            ne = ne + 1
            ev[ne, .] = (c1[i], 0.0, inv)
            ne = ne + 1
            ev[ne, .] = (c1[i] + c2[i] * cap[i], 0.0, -inv)
        }
    }
    ev = ev[1..ne, .]
    ord = order(ev[., 1], 1)
    ev = ev[ord, .]

    out_ps = J(ne, 1, 0.0)
    out_qls = J(ne, 1, 0.0)
    out_qrs = J(ne, 1, 0.0)
    out_sls = J(ne, 1, 0.0)
    ns = 0
    cur_q = 0.0
    cur_sl = 0.0
    prev_p = .
    i = 1
    while (i <= ne) {
        p = ev[i, 1]
        if (!missing(prev_p)) {
            cur_q = cur_q + cur_sl * (p - prev_p)
        }
        ql = cur_q
        jmp = 0.0
        ds = 0.0
        while (i <= ne) {
            if (abs(ev[i, 1] - p) <= 1e-13 * (1.0 + abs(p))) {
                jmp = jmp + ev[i, 2]
                ds = ds + ev[i, 3]
                i = i + 1
            }
            else {
                break
            }
        }
        cur_q = ql + jmp
        cur_sl = max((cur_sl + ds, 0.0))
        ns = ns + 1
        out_ps[ns] = p
        out_qls[ns] = ql
        out_qrs[ns] = cur_q
        out_sls[ns] = cur_sl
        prev_p = p
    }
    out_ps = out_ps[1..ns]
    out_qls = out_qls[1..ns]
    out_qrs = out_qrs[1..ns]
    out_sls = out_sls[1..ns]
}

void waterfill_packed(
    real colvector ps,
    real colvector qls,
    real colvector qrs,
    real colvector sls,
    real scalar s0,
    real scalar s1,
    real scalar k_tot,
    real scalar a_eff,
    real scalar slope_mr,
    real scalar mu_star,
    real scalar q_star
)
{
    real scalar inv, s_idx, p_k, q_l, q_r, sl_a, qd, qd_next
    if (s1 < s0 | a_eff <= 0.0) {
        mu_star = 0.0
        q_star = 0.0
        return
    }
    inv = 1.0 / slope_mr
    for (s_idx = s0; s_idx <= s1; s_idx++) {
        p_k = ps[s_idx]
        q_l = qls[s_idx]
        q_r = qrs[s_idx]
        sl_a = sls[s_idx]
        qd = (a_eff - p_k) * inv
        if (qd <= q_l) {
            mu_star = a_eff - slope_mr * q_l
            q_star = q_l
            return
        }
        if (qd <= q_r) {
            mu_star = p_k
            q_star = max((qd, 0.0))
            return
        }
        if (s_idx < s1) {
            qd_next = (a_eff - ps[s_idx + 1]) * inv
            if (qd_next < qls[s_idx + 1]) {
                mu_star = (a_eff * inv + sl_a * p_k - q_r) / (sl_a + inv)
                q_star = q_r + sl_a * (mu_star - p_k)
                return
            }
        }
    }
    mu_star = a_eff - slope_mr * k_tot
    q_star = k_tot
}

struct CournotResult scalar solve_cournot_single_node(
    struct MarketData scalar md,
    real scalar a,
    real scalar b,
    real scalar tol,
    real scalar max_iter,
    real scalar damping
)
{
    struct CournotResult scalar res
    real scalar g, n_firms, i, f, iters, max_chg, total_q, fringe_q
    real scalar slope_mr, alpha, oma, a_eff, mu_tmp, q_br, new_qf, new_fr
    real colvector c1_all, c2_all, cap_all, is_strat_u, firm_q
    real colvector seg_s0, seg_s1, seg_k, u_s0, u_s1, firm_unit_list
    real colvector ps_all, qls_all, qrs_all, sls_all, ps_f, qls_f, qrs_f, sls_f
    real colvector fr_ps, fr_qls, fr_qrs, fr_sls, fr_idx, f_idx_vec
    real scalar fr_k, cursor, ns, k_tmp, nu, u_cur

    g = md.num_units
    n_firms = md.num_firms
    c1_all = md.base_c1
    c2_all = md.c2
    cap_all = md.capacity_mw
    is_strat_u = (md.is_must_take :== 0) :& md.firm_is_strategic[md.firm_ids]

    /* Pack each strategic firm's unit indices and piecewise-linear supply segments */
    seg_s0 = J(n_firms, 1, 1)
    seg_s1 = J(n_firms, 1, 0)
    seg_k = J(n_firms, 1, 0.0)
    u_s0 = J(n_firms, 1, 1)
    u_s1 = J(n_firms, 1, 0)
    firm_unit_list = J(g, 1, 0)

    /* Group strategic units by firm cleanly using order() */
    real colvector st_u_idx, st_fids, st_ord
    st_u_idx = selectindex(is_strat_u)
    nu = rows(st_u_idx)
    if (nu > 0) {
        st_fids = md.firm_ids[st_u_idx]
        st_ord = order((st_fids, st_u_idx), (1, 2))
        st_u_idx = st_u_idx[st_ord]
        st_fids = st_fids[st_ord]
        firm_unit_list[1..nu] = st_u_idx
        u_cur = 1
        for (f = 1; f <= n_firms; f++) {
            u_s0[f] = u_cur
            while (u_cur <= nu) {
                if (st_fids[u_cur] == f) u_cur = u_cur + 1
                else break
            }
            u_s1[f] = u_cur - 1
        }
    }

    ps_all = J(2 * g + 4, 1, 0.0)
    qls_all = J(2 * g + 4, 1, 0.0)
    qrs_all = J(2 * g + 4, 1, 0.0)
    sls_all = J(2 * g + 4, 1, 0.0)
    cursor = 0
    k_tmp = 0.0
    ps_f = J(0, 1, 0.0); qls_f = J(0, 1, 0.0); qrs_f = J(0, 1, 0.0); sls_f = J(0, 1, 0.0)
    fr_ps = J(0, 1, 0.0); fr_qls = J(0, 1, 0.0); fr_qrs = J(0, 1, 0.0); fr_sls = J(0, 1, 0.0); fr_k = 0.0
    for (f = 1; f <= n_firms; f++) {
        if (u_s1[f] >= u_s0[f]) {
            f_idx_vec = firm_unit_list[u_s0[f]..u_s1[f]]
            build_supply_segs_into(c1_all[f_idx_vec], c2_all[f_idx_vec], cap_all[f_idx_vec], ps_f, qls_f, qrs_f, sls_f, k_tmp)
            ns = rows(ps_f)
            if (ns > 0) {
                seg_s0[f] = cursor + 1
                seg_s1[f] = cursor + ns
                ps_all[(cursor + 1)..(cursor + ns)] = ps_f
                qls_all[(cursor + 1)..(cursor + ns)] = qls_f
                qrs_all[(cursor + 1)..(cursor + ns)] = qrs_f
                sls_all[(cursor + 1)..(cursor + ns)] = sls_f
                cursor = cursor + ns
            }
            seg_k[f] = k_tmp
        }
    }
    if (cursor > 0) {
        ps_all = ps_all[1..cursor]
        qls_all = qls_all[1..cursor]
        qrs_all = qrs_all[1..cursor]
        sls_all = sls_all[1..cursor]
    }

    fr_idx = selectindex(is_strat_u :== 0)
    if (rows(fr_idx) > 0) {
        build_supply_segs_into(c1_all[fr_idx], c2_all[fr_idx], cap_all[fr_idx], fr_ps, fr_qls, fr_qrs, fr_sls, fr_k)
    }
    else {
        fr_ps = J(0, 1, 0.0)
        fr_qls = J(0, 1, 0.0)
        fr_qrs = J(0, 1, 0.0)
        fr_sls = J(0, 1, 0.0)
        fr_k = 0.0
    }

    firm_q = J(n_firms, 1, 0.0)
    fringe_q = 0.0
    total_q = 0.0
    slope_mr = 2.0 * b
    alpha = min((damping, 1.0))
    oma = 1.0 - alpha
    real scalar stop_tol
    stop_tol = tol * 0.1 * alpha / (1.0 + b * max((n_firms, 1)))

    iters = 0
    mu_tmp = 0.0; q_br = 0.0
    while (iters < max_iter) {
        max_chg = 0.0
        for (f = 1; f <= n_firms; f++) {
            if (seg_s1[f] < seg_s0[f]) continue
            a_eff = a - b * (total_q - firm_q[f] - md.firm_forward_mw[f])
            waterfill_packed(ps_all, qls_all, qrs_all, sls_all, seg_s0[f], seg_s1[f], seg_k[f], a_eff, slope_mr, mu_tmp, q_br)
            new_qf = oma * firm_q[f] + alpha * q_br
            if (abs(new_qf - firm_q[f]) > max_chg) max_chg = abs(new_qf - firm_q[f])
            total_q = total_q + (new_qf - firm_q[f])
            firm_q[f] = new_qf
        }
        if (rows(fr_ps) > 0) {
            a_eff = a - b * (total_q - fringe_q)
            waterfill_packed(fr_ps, fr_qls, fr_qrs, fr_sls, 1, rows(fr_ps), fr_k, a_eff, b, mu_tmp, q_br)
            new_fr = oma * fringe_q + alpha * q_br
            if (abs(new_fr - fringe_q) > max_chg) max_chg = abs(new_fr - fringe_q)
            total_q = total_q + (new_fr - fringe_q)
            fringe_q = new_fr
        }
        iters = iters + 1
        if (max_chg <= stop_tol) break
    }

    /* Allocate exact unit quantities consistent with equilibrium marginal revenue */
    real colvector q_u, ties
    real scalar mu_f, q_star, t_mu, alloc, qi, rem, n_ties, d_val, ui
    mu_f = 0.0; q_star = 0.0
    q_u = J(g, 1, 0.0)
    for (f = 1; f <= n_firms; f++) {
        if (u_s1[f] < u_s0[f]) continue
        a_eff = a - b * (total_q - firm_q[f] - md.firm_forward_mw[f])
        waterfill_packed(ps_all, qls_all, qrs_all, sls_all, seg_s0[f], seg_s1[f], seg_k[f], a_eff, slope_mr, mu_f, q_star)
        t_mu = 1e-12 * (1.0 + abs(mu_f))
        alloc = 0.0
        ties = J(u_s1[f] - u_s0[f] + 1, 1, 0)
        n_ties = 0
        for (ui = u_s0[f]; ui <= u_s1[f]; ui++) {
            i = firm_unit_list[ui]
            if (c2_all[i] > 0.0) {
                qi = (mu_f > c1_all[i] ? min(((mu_f - c1_all[i]) / c2_all[i], cap_all[i])) : 0.0)
                q_u[i] = qi
                alloc = alloc + qi
            }
            else if (mu_f > c1_all[i] + t_mu) {
                q_u[i] = cap_all[i]
                alloc = alloc + cap_all[i]
            }
            else if (abs(mu_f - c1_all[i]) <= t_mu) {
                n_ties = n_ties + 1
                ties[n_ties] = i
            }
        }
        rem = max((q_star - alloc, 0.0))
        for (ui = 1; ui <= n_ties; ui++) {
            i = ties[ui]
            d_val = min((rem, cap_all[i]))
            q_u[i] = d_val
            rem = rem - d_val
        }
    }
    if (rows(fr_idx) > 0 & rows(fr_ps) > 0) {
        a_eff = a - b * (total_q - fringe_q)
        waterfill_packed(fr_ps, fr_qls, fr_qrs, fr_sls, 1, rows(fr_ps), fr_k, a_eff, b, mu_f, q_star)
        t_mu = 1e-12 * (1.0 + abs(mu_f))
        alloc = 0.0
        ties = J(rows(fr_idx), 1, 0)
        n_ties = 0
        for (ui = 1; ui <= rows(fr_idx); ui++) {
            i = fr_idx[ui]
            if (c2_all[i] > 0.0) {
                qi = (mu_f > c1_all[i] ? min(((mu_f - c1_all[i]) / c2_all[i], cap_all[i])) : 0.0)
                q_u[i] = qi
                alloc = alloc + qi
            }
            else if (mu_f > c1_all[i] + t_mu) {
                q_u[i] = cap_all[i]
                alloc = alloc + cap_all[i]
            }
            else if (abs(mu_f - c1_all[i]) <= t_mu) {
                n_ties = n_ties + 1
                ties[n_ties] = i
            }
        }
        rem = max((q_star - alloc, 0.0))
        for (ui = 1; ui <= n_ties; ui++) {
            i = ties[ui]
            d_val = min((rem, cap_all[i]))
            q_u[i] = d_val
            rem = rem - d_val
        }
    }

    real scalar q_tot, p_clear, kkt, w_lerner, cs, ps
    real colvector fq_exact, fq_strat, mr_u, mc_u, lam_u, f_cost, f_mcq, f_rev, f_prof, f_share

    q_tot = quadsum(q_u)
    p_clear = a - b * q_tot
    fq_exact = J(n_firms, 1, 0.0)
    fq_strat = J(n_firms, 1, 0.0)
    f_cost = J(n_firms, 1, 0.0)
    f_mcq = J(n_firms, 1, 0.0)

    mc_u = c1_all :+ c2_all :* q_u
    for (i = 1; i <= g; i++) {
        f = md.firm_ids[i]
        fq_exact[f] = fq_exact[f] + q_u[i]
        if (is_strat_u[i]) fq_strat[f] = fq_strat[f] + q_u[i]
        f_cost[f] = f_cost[f] + c1_all[i] * q_u[i] + 0.5 * c2_all[i] * q_u[i] * q_u[i]
        f_mcq[f] = f_mcq[f] + mc_u[i] * q_u[i]
    }

    mr_u = J(g, 1, p_clear)
    for (i = 1; i <= g; i++) {
        if (is_strat_u[i]) {
            f = md.firm_ids[i]
            mr_u[i] = p_clear - b * (fq_strat[f] - md.firm_forward_mw[f])
        }
    }
    lam_u = (mr_u :- mc_u) :* ((mr_u :- mc_u) :> 0.0)
    kkt = max((
        max(abs(rowmin((q_u, mc_u :+ lam_u :- mr_u)))),
        max(abs(rowmin((lam_u, cap_all :- q_u))))
    ))

    f_rev = p_clear :* fq_exact
    f_prof = f_rev :- f_cost
    f_share = (q_tot > 0.0 ? fq_exact :/ q_tot : J(n_firms, 1, 0.0))
    w_lerner = 0.0
    for (f = 1; f <= n_firms; f++) {
        if (fq_exact[f] > 1e-12 & p_clear > 0.0) {
            w_lerner = w_lerner + f_share[f] * ((p_clear - (f_mcq[f] / fq_exact[f])) / p_clear)
        }
    }
    cs = 0.5 * b * q_tot * q_tot
    ps = quadsum(f_prof)

    res.hub_price = p_clear
    res.load_weighted_price = p_clear
    res.total_quantity_mw = q_tot
    res.total_production_cost = quadsum(f_cost)
    res.total_consumer_surplus = cs
    res.total_producer_surplus = ps
    res.total_congestion_rent = 0.0
    res.total_welfare = cs + ps
    res.output_hhi = 10000.0 * quadcross(f_share, f_share)
    res.weighted_lerner_index = w_lerner
    res.kkt_residual = kkt
    res.iterations = iters
    res.converged = (kkt <= tol)
    res.firm_quantities_mw = fq_exact
    res.firm_profits = f_prof
    return(res)
}

/* ---- Independent Lemke Pivoting Solver & Canonical 3-Bus DC-OPF / POOLCO / Bilateral ---- */

void solve_lcp_lemke(
    real matrix M,
    real colvector q,
    real scalar max_pivots,
    real scalar piv_tol,
    real colvector z_out,
    real scalar res_out,
    real scalar pivots_out
)
{
    real scalar n, rhs_col, z0_col, i, leave, enter, dropped, pivots, c_idx
    real scalar min_r, mv, min_rhs, r_idx, var
    real matrix tab
    real colvector basis, col_v, cands, ratios, tied, vals, factors, w
    real rowvector piv_row

    n = rows(q)
    if (min(q) >= -1e-14) {
        z_out = J(n, 1, 0.0)
        res_out = max(abs(rowmin((z_out, q))))
        pivots_out = 0
        return
    }

    z0_col = 2 * n + 1
    rhs_col = 2 * n + 2
    tab = J(n, 2 * n + 2, 0.0)
    tab[., 1..n] = I(n)
    tab[., (n + 1)..(2 * n)] = -M
    tab[., z0_col] = J(n, 1, -1.0)
    tab[., rhs_col] = q
    basis = 1::n

    /* First argmin of q */
    leave = 1
    min_rhs = tab[1, rhs_col]
    for (i = 2; i <= n; i++) {
        if (tab[i, rhs_col] < min_rhs) {
            min_rhs = tab[i, rhs_col]
            leave = i
        }
    }
    enter = z0_col

    dropped = basis[leave]
    tab[leave, .] = tab[leave, .] :/ tab[leave, enter]
    piv_row = tab[leave, .]
    factors = tab[., enter]
    factors[leave] = 0.0
    tab = tab :- factors * piv_row
    basis[leave] = enter
    pivots = 1

    while (pivots < max_pivots) {
        if (dropped == z0_col) break
        enter = (dropped <= n ? dropped + n : dropped - n)
        col_v = tab[., enter]
        cands = selectindex(col_v :> piv_tol)
        if (rows(cands) == 0) {
            _error(3498, "Lemke ray termination encountered")
        }
        ratios = tab[cands, rhs_col] :/ col_v[cands]
        min_r = min(ratios)
        tied = cands[selectindex(ratios :<= min_r + 1e-12 * (1.0 + abs(min_r)))]
        if (rows(tied) > 1) {
            for (c_idx = 1; c_idx <= n; c_idx++) {
                vals = tab[tied, c_idx] :/ col_v[tied]
                mv = min(vals)
                tied = tied[selectindex(vals :<= mv + 1e-12 * (1.0 + abs(mv)))]
                if (rows(tied) == 1) break
            }
        }
        leave = tied[1]
        dropped = basis[leave]
        tab[leave, .] = tab[leave, .] :/ tab[leave, enter]
        piv_row = tab[leave, .]
        factors = tab[., enter]
        factors[leave] = 0.0
        tab = tab :- factors * piv_row
        basis[leave] = enter
        pivots = pivots + 1
    }

    z_out = J(n, 1, 0.0)
    for (r_idx = 1; r_idx <= n; r_idx++) {
        var = basis[r_idx]
        if (var > n & var <= 2 * n) {
            z_out[var - n] = max((0.0, tab[r_idx, rhs_col]))
        }
    }
    w = M * z_out + q
    res_out = max(abs(rowmin((z_out, w))))
    pivots_out = pivots
}

struct CournotResult scalar solve_3bus_poolco_or_dcopf(
    real colvector a_n,
    real colvector b_n,
    real matrix H,
    real colvector u_firm,
    real colvector u_node,
    real colvector u_cap,
    real colvector u_c1,
    real colvector u_c2,
    real colvector f_lims,
    real scalar strategic
)
{
    struct CournotResult scalar out
    real scalar g, l_cnt, n_firms, dim, i, j, f, b_agg, a_bar, p_hub, cs, cong, ps, q_tot, wl
    real colvector h_bar, d0, r, z, q_v, mu_p, mu_m, omega, p_n, d_n, f_q, f_rev, f_cost, f_mcq, sh
    real matrix Ht, Sigma, W, M, M_qq
    real scalar kkt, iters

    g = rows(u_firm)
    l_cnt = rows(f_lims)
    n_firms = max(u_firm)

    b_agg = 1.0 / quadsum(1.0 :/ b_n)
    a_bar = b_agg * quadsum(a_n :/ b_n)
    h_bar = b_agg * (H * (1.0 :/ b_n))
    Ht = H :- h_bar
    d0 = Ht * (a_n :/ b_n)
    Sigma = Ht * diag(1.0 :/ b_n) * Ht'
    W = Ht[., u_node]

    dim = 2 * g + 2 * l_cnt
    M = J(dim, dim, 0.0)
    r = J(dim, 1, 0.0)
    M_qq = J(g, g, b_agg)
    if (strategic) {
        for (i = 1; i <= g; i++) {
            for (j = 1; j <= g; j++) {
                if (u_firm[i] == u_firm[j]) M_qq[i, j] = M_qq[i, j] + b_agg
            }
        }
    }
    M_qq = M_qq + diag(u_c2)
    M[1..g, 1..g] = M_qq
    M[1..g, (g + 1)..(2 * g)] = I(g)
    M[(g + 1)..(2 * g), 1..g] = -I(g)
    M[1..g, (2 * g + 1)..(2 * g + l_cnt)] = W'
    M[1..g, (2 * g + l_cnt + 1)..dim] = -W'
    M[(2 * g + 1)..(2 * g + l_cnt), 1..g] = -W
    M[(2 * g + l_cnt + 1)..dim, 1..g] = W
    M[(2 * g + 1)..(2 * g + l_cnt), (2 * g + 1)..(2 * g + l_cnt)] = Sigma
    M[(2 * g + 1)..(2 * g + l_cnt), (2 * g + l_cnt + 1)..dim] = -Sigma
    M[(2 * g + l_cnt + 1)..dim, (2 * g + 1)..(2 * g + l_cnt)] = -Sigma
    M[(2 * g + l_cnt + 1)..dim, (2 * g + l_cnt + 1)..dim] = Sigma

    r[1..g] = u_c1 :- a_bar
    r[(g + 1)..(2 * g)] = u_cap
    r[(2 * g + 1)..(2 * g + l_cnt)] = f_lims :+ d0
    r[(2 * g + l_cnt + 1)..dim] = f_lims :- d0

    z = J(dim, 1, 0.0); kkt = 0.0; iters = 0
    solve_lcp_lemke(M, r, 5000, 1e-13, z, kkt, iters)
    q_v = z[1..g]
    mu_p = z[(2 * g + 1)..(2 * g + l_cnt)]
    mu_m = z[(2 * g + l_cnt + 1)..dim]
    omega = H' * (mu_p - mu_m)
    p_hub = b_agg * (quadsum((a_n :+ omega) :/ b_n) - quadsum(q_v))
    p_n = p_hub :- omega
    d_n = (a_n :- p_n) :/ b_n
    cs = 0.5 * quadsum(b_n :* d_n :* d_n)
    cong = quadsum((mu_p :+ mu_m) :* f_lims)

    f_q = J(n_firms, 1, 0.0)
    f_rev = J(n_firms, 1, 0.0)
    f_cost = J(n_firms, 1, 0.0)
    f_mcq = J(n_firms, 1, 0.0)
    for (i = 1; i <= g; i++) {
        f = u_firm[i]
        f_q[f] = f_q[f] + q_v[i]
        f_rev[f] = f_rev[f] + p_n[u_node[i]] * q_v[i]
        f_cost[f] = f_cost[f] + u_c1[i] * q_v[i] + 0.5 * u_c2[i] * q_v[i]^2
        f_mcq[f] = f_mcq[f] + (u_c1[i] + u_c2[i] * q_v[i]) * q_v[i]
    }
    ps = quadsum(f_rev :- f_cost)
    q_tot = quadsum(q_v)
    sh = f_q :/ q_tot
    wl = 0.0
    for (f = 1; f <= n_firms; f++) {
        if (f_q[f] > 1e-12) wl = wl + sh[f] * ((f_rev[f] - f_mcq[f]) / f_rev[f])
    }

    out.hub_price = p_hub
    out.load_weighted_price = quadcross(p_n, d_n) / quadsum(d_n)
    out.total_quantity_mw = q_tot
    out.total_production_cost = quadsum(f_cost)
    out.total_consumer_surplus = cs
    out.total_producer_surplus = ps
    out.total_congestion_rent = cong
    out.total_welfare = cs + ps + cong
    out.output_hhi = 10000.0 * quadcross(sh, sh)
    out.weighted_lerner_index = wl
    out.kkt_residual = kkt
    out.iterations = iters
    out.converged = 1
    return(out)
}

struct CournotResult scalar solve_3bus_bilateral(
    real colvector a_n,
    real colvector b_n,
    real matrix H,
    real colvector u_firm,
    real colvector u_node,
    real colvector u_cap,
    real colvector u_c1,
    real colvector u_c2,
    real colvector f_lims,
    real scalar slack
)
{
    struct CournotResult scalar out
    real scalar g, l_cnt, n_firms, n_bus, off_s, off_q, off_lam, off_thp, off_thm, off_mup, off_mum, dim
    real scalar f, n, gf, row, i, rq, rl, ni, li, rp, rm, kkt, iters, cs, cong, ps, q_tot, wl
    real matrix M, s_mat
    real colvector r, z, q_v, mu_p, mu_m, omega, d_n, p_n, f_q, f_cost, f_mcq, f_wgen, net_rev, sh

    g = rows(u_firm)
    l_cnt = rows(f_lims)
    n_firms = max(u_firm)
    n_bus = rows(a_n)

    off_s = 0
    off_q = n_firms * n_bus
    off_lam = off_q + g
    off_thp = off_lam + g
    off_thm = off_thp + n_firms
    off_mup = off_thm + n_firms
    off_mum = off_mup + l_cnt
    dim = off_mum + l_cnt

    M = J(dim, dim, 0.0)
    r = J(dim, 1, 0.0)

    for (f = 1; f <= n_firms; f++) {
        for (n = 1; n <= n_bus; n++) {
            row = off_s + (f - 1) * n_bus + n
            for (gf = 1; gf <= n_firms; gf++) {
                M[row, off_s + (gf - 1) * n_bus + n] = (gf == f ? 2.0 * b_n[n] : b_n[n])
            }
            M[row, off_thp + f] = 1.0
            M[row, off_thm + f] = -1.0
            for (li = 1; li <= l_cnt; li++) {
                M[row, off_mup + li] = -H[li, n]
                M[row, off_mum + li] = H[li, n]
            }
            r[row] = -a_n[n]
        }
    }
    for (i = 1; i <= g; i++) {
        rq = off_q + i
        rl = off_lam + i
        f = u_firm[i]
        ni = u_node[i]
        M[rq, rq] = u_c2[i]
        M[rq, rl] = 1.0
        M[rq, off_thp + f] = -1.0
        M[rq, off_thm + f] = 1.0
        for (li = 1; li <= l_cnt; li++) {
            M[rq, off_mup + li] = H[li, ni]
            M[rq, off_mum + li] = -H[li, ni]
        }
        r[rq] = u_c1[i]
        M[rl, rq] = -1.0
        r[rl] = u_cap[i]
    }
    for (f = 1; f <= n_firms; f++) {
        rp = off_thp + f
        rm = off_thm + f
        for (i = 1; i <= g; i++) {
            if (u_firm[i] == f) {
                M[rp, off_q + i] = 1.0
                M[rm, off_q + i] = -1.0
            }
        }
        for (n = 1; n <= n_bus; n++) {
            M[rp, off_s + (f - 1) * n_bus + n] = -1.0
            M[rm, off_s + (f - 1) * n_bus + n] = 1.0
        }
    }
    for (li = 1; li <= l_cnt; li++) {
        rp = off_mup + li
        rm = off_mum + li
        for (i = 1; i <= g; i++) {
            M[rp, off_q + i] = M[rp, off_q + i] - H[li, u_node[i]]
            M[rm, off_q + i] = M[rm, off_q + i] + H[li, u_node[i]]
        }
        for (f = 1; f <= n_firms; f++) {
            for (n = 1; n <= n_bus; n++) {
                M[rp, off_s + (f - 1) * n_bus + n] = M[rp, off_s + (f - 1) * n_bus + n] + H[li, n]
                M[rm, off_s + (f - 1) * n_bus + n] = M[rm, off_s + (f - 1) * n_bus + n] - H[li, n]
            }
        }
        r[rp] = f_lims[li]
        r[rm] = f_lims[li]
    }

    z = J(dim, 1, 0.0); kkt = 0.0; iters = 0
    solve_lcp_lemke(M, r, 5000, 1e-13, z, kkt, iters)
    s_mat = J(n_firms, n_bus, 0.0)
    for (f = 1; f <= n_firms; f++) {
        s_mat[f, .] = z[(off_s + (f - 1) * n_bus + 1)..(off_s + f * n_bus)]'
    }
    q_v = z[(off_q + 1)..off_lam]
    mu_p = z[(off_mup + 1)..off_mum]
    mu_m = z[(off_mum + 1)..dim]
    omega = H' * (mu_p - mu_m)
    d_n = colsum(s_mat)'
    p_n = a_n :- b_n :* d_n
    cs = 0.5 * quadsum(b_n :* d_n :* d_n)
    cong = quadsum((mu_p :+ mu_m) :* f_lims)

    f_q = J(n_firms, 1, 0.0)
    f_cost = J(n_firms, 1, 0.0)
    f_mcq = J(n_firms, 1, 0.0)
    f_wgen = J(n_firms, 1, 0.0)
    for (i = 1; i <= g; i++) {
        f = u_firm[i]
        f_q[f] = f_q[f] + q_v[i]
        f_cost[f] = f_cost[f] + u_c1[i] * q_v[i] + 0.5 * u_c2[i] * q_v[i]^2
        f_mcq[f] = f_mcq[f] + (u_c1[i] + u_c2[i] * q_v[i]) * q_v[i]
        f_wgen[f] = f_wgen[f] + omega[u_node[i]] * q_v[i]
    }
    net_rev = J(n_firms, 1, 0.0)
    for (f = 1; f <= n_firms; f++) {
        net_rev[f] = quadcross((p_n :+ omega), s_mat[f, .]') - f_wgen[f]
    }
    ps = quadsum(net_rev :- f_cost)
    q_tot = quadsum(d_n)
    sh = f_q :/ q_tot
    wl = 0.0
    for (f = 1; f <= n_firms; f++) {
        if (f_q[f] > 1e-12) wl = wl + sh[f] * ((net_rev[f] - f_mcq[f]) / net_rev[f])
    }

    out.hub_price = p_n[slack]
    out.load_weighted_price = quadcross(p_n, d_n) / q_tot
    out.total_quantity_mw = q_tot
    out.total_production_cost = quadsum(f_cost)
    out.total_consumer_surplus = cs
    out.total_producer_surplus = ps
    out.total_congestion_rent = cong
    out.total_welfare = cs + ps + cong
    out.output_hhi = 10000.0 * quadcross(sh, sh)
    out.weighted_lerner_index = wl
    out.kkt_residual = kkt
    out.iterations = iters
    out.converged = 1
    return(out)
}

struct Net3BusResult scalar solve_canonical_3bus_parity()
{
    struct Net3BusResult scalar out
    real colvector a_n, b_n, u_firm, u_node, u_cap, u_c1, u_c2, f_lims
    real matrix lines, B_red, H
    real colvector red, e, delta
    real scalar n_bus, l_cnt, slack, li, fo, to, x, bl, rn, bus, do_v, dd_v

    a_n = (100.0 \ 140.0 \ 120.0)
    b_n = (0.5 \ 0.5 \ 0.5)
    /* 1-based bus indices: (1, 2), (2, 3), (1, 3), slack = 1 */
    lines = (1, 2, 0.1, 15.0 \ 2, 3, 0.1, 50.0 \ 1, 3, 0.1, 50.0)
    n_bus = 3
    l_cnt = 3
    slack = 1

    red = (2 \ 3)
    B_red = J(2, 2, 0.0)
    for (li = 1; li <= l_cnt; li++) {
        fo = lines[li, 1]
        to = lines[li, 2]
        x = lines[li, 3]
        bl = 1.0 / x
        if (fo != slack) B_red[fo - 1, fo - 1] = B_red[fo - 1, fo - 1] + bl
        if (to != slack) B_red[to - 1, to - 1] = B_red[to - 1, to - 1] + bl
        if (fo != slack & to != slack) {
            B_red[fo - 1, to - 1] = B_red[fo - 1, to - 1] - bl
            B_red[to - 1, fo - 1] = B_red[to - 1, fo - 1] - bl
        }
    }

    H = J(l_cnt, n_bus, 0.0)
    for (rn = 1; rn <= 2; rn++) {
        bus = red[rn]
        e = J(2, 1, 0.0)
        e[rn] = 1.0
        delta = lusolve(B_red, e)
        for (li = 1; li <= l_cnt; li++) {
            fo = lines[li, 1]
            to = lines[li, 2]
            x = lines[li, 3]
            do_v = (fo != slack ? delta[fo - 1] : 0.0)
            dd_v = (to != slack ? delta[to - 1] : 0.0)
            H[li, bus] = (do_v - dd_v) / x
        }
    }

    u_firm = (1 \ 2 \ 2)
    u_node = (1 \ 2 \ 3)
    u_cap = (200.0 \ 200.0 \ 150.0)
    u_c1 = (15.0 \ 35.0 \ 30.0)
    u_c2 = (0.05 \ 0.05 \ 0.05)
    f_lims = lines[., 4]

    out.ptdf_line0_bus1 = H[1, 2]
    out.poolco = solve_3bus_poolco_or_dcopf(a_n, b_n, H, u_firm, u_node, u_cap, u_c1, u_c2, f_lims, 1)
    out.competitive_dcopf = solve_3bus_poolco_or_dcopf(a_n, b_n, H, u_firm, u_node, u_cap, u_c1, u_c2, f_lims, 0)
    out.bilateral = solve_3bus_bilateral(a_n, b_n, H, u_firm, u_node, u_cap, u_c1, u_c2, f_lims, slack)
    return(out)
}

/* ---- Asymmetric SFE: Exact Linear Fixed Point + Dormand-Prince RK45(4) ODE ---- */

real colvector sfe_rhs(real scalar p, real colvector s, real scalar c0, real colvector c2, real scalar gamma)
{
    real scalar m
    real colvector R
    m = rows(s)
    R = s :/ (p - c0 :- c2 :* s)
    return((quadsum(R) / (m - 1.0)) :- R :- gamma / (m - 1.0))
}

struct SfeResult scalar solve_sfe_parity()
{
    struct SfeResult scalar out
    real scalar c0, gamma, A, lo, hi, z, g, dg, cand, sum_beta, sum_dbeta
    real scalar p_start, p_end, p, h, rtol, atol, err, fac, h_new, n_steps
    real scalar theta, b_sum, p_clear, q_tot, w_lerner, max_ode_err, it
    real colvector c2, u, sq, betas, dbeta, s, k1, k2, k3, k4, k5, k6, k7, s_new, s_err, sc
    real colvector s_end, slopes_end, q_i, mc_i, exact_end

    c0 = 20.0
    c2 = (0.02 \ 0.05 \ 0.10)
    gamma = 8.0
    A = 2000.0

    /* Safeguarded Newton-Raphson for exact asymmetric linear SFE fixed point */
    lo = gamma
    hi = gamma + quadsum(1.0 :/ c2)
    z = 0.5 * (lo + hi)
    for (it = 1; it <= 100; it++) {
        u = c2 :* z
        sq = sqrt(4.0 :+ u :* u)
        betas = (2.0 * z) :/ (2.0 :+ u :+ sq)
        dbeta = 2.0 :/ (sq :* (sq :+ u))
        sum_beta = quadsum(betas)
        sum_dbeta = quadsum(dbeta)
        g = z - gamma - sum_beta
        if (g < 0.0) lo = z
        else hi = z
        if (abs(g) <= 1e-15 * (1.0 + z) | (hi - lo) <= 1e-15 * (1.0 + z)) break
        dg = 1.0 - sum_dbeta
        cand = (abs(dg) > 1e-14 ? z - g / dg : 0.5 * (lo + hi))
        z = (cand > lo & cand < hi ? cand : 0.5 * (lo + hi))
    }
    u = c2 :* z
    sq = sqrt(4.0 :+ u :* u)
    betas = (2.0 * z) :/ (2.0 :+ u :+ sq)

    /* Dormand-Prince RK45(4) FSAL from p_start = 30.0 to p_end = 80.0 */
    p_start = 30.0
    p_end = 80.0
    rtol = 1e-12
    atol = 1e-12
    p = p_start
    s = betas :* (p_start - c0)
    h = 0.25
    k1 = sfe_rhs(p, s, c0, c2, gamma)
    n_steps = 0

    while (p < p_end - 1e-14 & n_steps < 50000) {
        if (p + h > p_end) h = p_end - p
        k2 = sfe_rhs(p + (1.0 / 5.0) * h, s + h * (1.0 / 5.0) * k1, c0, c2, gamma)
        k3 = sfe_rhs(p + (3.0 / 10.0) * h, s + h * ((3.0 / 40.0) * k1 + (9.0 / 40.0) * k2), c0, c2, gamma)
        k4 = sfe_rhs(p + (4.0 / 5.0) * h, s + h * ((44.0 / 45.0) * k1 - (56.0 / 15.0) * k2 + (32.0 / 9.0) * k3), c0, c2, gamma)
        k5 = sfe_rhs(p + (8.0 / 9.0) * h, s + h * ((19372.0 / 6561.0) * k1 - (25360.0 / 2187.0) * k2 + (64448.0 / 6561.0) * k3 - (212.0 / 729.0) * k4), c0, c2, gamma)
        k6 = sfe_rhs(p + h, s + h * ((9017.0 / 3168.0) * k1 - (355.0 / 33.0) * k2 + (46732.0 / 5247.0) * k3 + (49.0 / 176.0) * k4 - (5103.0 / 18656.0) * k5), c0, c2, gamma)
        s_new = s + h * ((35.0 / 384.0) * k1 + (500.0 / 1113.0) * k3 + (125.0 / 192.0) * k4 - (2187.0 / 6784.0) * k5 + (11.0 / 84.0) * k6)
        k7 = sfe_rhs(p + h, s_new, c0, c2, gamma)
        s_err = h * ((71.0 / 57600.0) * k1 - (71.0 / 16695.0) * k3 + (71.0 / 1920.0) * k4 - (17253.0 / 339200.0) * k5 + (22.0 / 525.0) * k6 - (1.0 / 40.0) * k7)
        sc = atol :+ rtol :* rowmax((abs(s), abs(s_new)))
        err = sqrt(mean((s_err :/ sc) :^ 2))
        if (err <= 1.0) {
            p = p + h
            s = s_new
            k1 = k7
            n_steps = n_steps + 1
        }
        fac = (err > 0.0 ? 0.9 * (err ^ (-0.2)) : 5.0)
        fac = clamp_s(fac, 0.2, 5.0)
        h_new = clamp_s(h * fac, 1e-12, 5.0)
        h = h_new
    }

    s_end = s
    slopes_end = sfe_rhs(p_end, s_end, c0, c2, gamma)
    exact_end = betas :* (p_end - c0)
    max_ode_err = max((max(abs(s_end :- exact_end)), max(abs(slopes_end :- betas))))

    theta = 400.0
    b_sum = quadsum(betas)
    p_clear = (A + theta + b_sum * c0) / (gamma + b_sum)
    q_i = betas :* (p_clear - c0)
    q_tot = quadsum(q_i)
    mc_i = c0 :+ c2 :* q_i
    w_lerner = quadsum((q_i :/ q_tot) :* ((p_clear :- mc_i) :/ p_clear))

    out.linear_slopes = betas
    out.ode_terminal_quantities = s_end
    out.ode_terminal_slopes = slopes_end
    out.max_ode_linear_error = max_ode_err
    out.shock_400_clearing_price = p_clear
    out.shock_400_total_quantity_mw = q_tot
    out.shock_400_weighted_lerner = w_lerner
    return(out)
}

/* ---- Top-Level Parity Oracle & Timed Benchmark Pipelines ---- */

struct ParityBundle scalar run_parity_oracle(struct MarketData scalar md, real scalar elapsed_ms)
{
    struct ParityBundle scalar pb
    real scalar a, b
    a = 0.0; b = 0.0
    calibrate_cournot_demand(md, a, b)

    pb.num_units = md.num_units
    pb.num_firms = md.num_firms
    pb.num_hours = md.num_hours
    pb.elapsed_ms = elapsed_ms
    pb.cournot_intercept = a
    pb.cournot_slope = b
    pb.elasticity = -0.2
    pb.price_cap = 1000.0

    pb.bbw_full = solve_bbw_deterministic(md, 0, 1000.0, -0.2)
    pb.bbw_der = solve_bbw_deterministic(md, 1, 1000.0, -0.2)
    pb.hourly_comp_prices = pb.bbw_full.comp_prices[1..min((250, rows(pb.bbw_full.comp_prices)))]

    pb.piv_full = solve_pivotal(md, 0, 1.10, 3, 0)
    pb.piv_der = solve_pivotal(md, 1, 1.10, 3, 0)
    pb.hourly_rsi = pb.piv_full.full_rsi[1..min((250, rows(pb.piv_full.full_rsi)))]
    pb.firm_piv_hours = pb.piv_full.firm_piv_hours

    pb.crn_single = solve_cournot_single_node(md, a, b, 1e-11, 10000, 0.35)
    pb.net3 = solve_canonical_3bus_parity()
    pb.sfe = solve_sfe_parity()
    return(pb)
}

struct BenchBundle scalar make_bench_bundle(
    real scalar runs,
    real scalar draws,
    real scalar bootstrap_reps,
    struct MarketData scalar md,
    real colvector runs_ms,
    real colvector c_bbw,
    real colvector c_piv,
    real colvector c_crn,
    real colvector c_sfe,
    struct BbwBenchOut scalar bbw_res,
    struct PivotalResult scalar piv_res,
    struct CournotResult scalar crn_res
)
{
    struct BenchBundle scalar bb
    bb.runs = runs
    bb.draws = draws
    bb.bootstrap_reps = bootstrap_reps
    bb.num_units = md.num_units
    bb.num_firms = md.num_firms
    bb.num_hours = md.num_hours
    bb.runs_ms = runs_ms
    bb.median_ms = median_colvec(runs_ms)
    bb.mean_ms = mean(runs_ms)
    bb.min_ms = min(runs_ms)
    bb.max_ms = max(runs_ms)
    bb.comp_med_ms = (median_colvec(c_bbw) \ median_colvec(c_piv) \ median_colvec(c_crn) \ median_colvec(c_sfe))
    bb.weighted_observed_price = bbw_res.weighted_observed_price
    bb.weighted_competitive_price = bbw_res.weighted_competitive_price
    bb.total_oligopoly_rent = bbw_res.total_oligopoly_rent
    bb.bbw_weighted_lerner_index = bbw_res.bbw_weighted_lerner_index
    bb.mean_market_rsi = piv_res.mean_market_rsi
    bb.share_hours_rsi_below_1 = piv_res.share_hours_rsi_below_1
    bb.capacity_hhi = piv_res.capacity_hhi
    bb.cournot_hub_price = crn_res.hub_price
    bb.cournot_weighted_lerner_index = crn_res.weighted_lerner_index
    bb.cournot_kkt_residual = crn_res.kkt_residual
    return(bb)
}

/* ---- JSON Serialization Matching benchmarks/python_results.json ---- */

_JCAP = 2048
_JLEN = 0
_JLINES = J(_JCAP, 1, "")

void jpush(string scalar line)
{
    external string colvector _JLINES
    external real scalar _JLEN, _JCAP
    if (_JLEN >= _JCAP) {
        _JCAP = _JCAP * 2
        _JLINES = _JLINES \ J(_JCAP - rows(_JLINES), 1, "")
    }
    _JLEN = _JLEN + 1
    _JLINES[_JLEN] = line
}

void jpush_numvec(string scalar ind, string scalar key, real colvector v, real scalar comma, real scalar as_int)
{
    real scalar n, i
    string scalar suf
    n = rows(v)
    jpush(ind + jquote(key) + ": [")
    for (i = 1; i <= n; i++) {
        suf = (i < n ? "," : "")
        jpush(ind + "  " + (as_int ? jint(v[i]) : jnum(v[i])) + suf)
    }
    jpush(ind + "]" + (comma ? "," : ""))
}

void jemit_bbw(string scalar ind, string scalar key, struct BbwResult scalar b, real scalar comma)
{
    jpush(ind + jquote(key) + ": {")
    jpush(ind + "  " + jquote("num_hours") + ": " + jint(b.num_hours) + ",")
    jpush(ind + "  " + jquote("total_residual_energy_mwh") + ": " + jnum(b.total_residual_energy_mwh) + ",")
    jpush(ind + "  " + jquote("total_observed_expenditure") + ": " + jnum(b.total_observed_expenditure) + ",")
    jpush(ind + "  " + jquote("total_production_cost") + ": " + jnum(b.total_production_cost) + ",")
    jpush(ind + "  " + jquote("total_inframarginal_rent") + ": " + jnum(b.total_inframarginal_rent) + ",")
    jpush(ind + "  " + jquote("total_scarcity_rent") + ": " + jnum(b.total_scarcity_rent) + ",")
    jpush(ind + "  " + jquote("total_oligopoly_rent") + ": " + jnum(b.total_oligopoly_rent) + ",")
    jpush(ind + "  " + jquote("weighted_observed_price") + ": " + jnum(b.weighted_observed_price) + ",")
    jpush(ind + "  " + jquote("weighted_competitive_price") + ": " + jnum(b.weighted_competitive_price) + ",")
    jpush(ind + "  " + jquote("weighted_lerner_index") + ": " + jnum(b.weighted_lerner_index) + ",")
    jpush(ind + "  " + jquote("oligopoly_rent_mc_se") + ": " + jnum(b.oligopoly_rent_mc_se) + ",")
    jpush(ind + "  " + jquote("decomposition_residual") + ": " + jnum(b.decomposition_residual) + ",")
    jpush(ind + "  " + jquote("total_deadweight_loss") + ": " + jnum(b.total_deadweight_loss) + ",")
    jpush(ind + "  " + jquote("inference") + ": {")
    jpush(ind + "    " + jquote("mean_hourly_oligopoly_rent") + ": " + jnum(b.inference.mean_hourly_oligopoly_rent) + ",")
    jpush(ind + "    " + jquote("analytic_se_total_rent") + ": " + jnum(b.inference.analytic_se_total_rent) + ",")
    jpush(ind + "    " + jquote("hac_bandwidth") + ": " + jint(b.inference.hac_bandwidth) + ",")
    jpush(ind + "    " + jquote("hac_se_total_rent") + ": " + jnum(b.inference.hac_se_total_rent) + ",")
    jpush(ind + "    " + jquote("num_clusters") + ": " + jint(b.inference.num_clusters) + ",")
    jpush(ind + "    " + jquote("cluster_df") + ": " + jint(b.inference.cluster_df) + ",")
    jpush(ind + "    " + jquote("cluster_se_total_rent") + ": " + jnum(b.inference.cluster_se_total_rent) + ",")
    jpush(ind + "    " + jquote("lerner_analytic_se") + ": " + jnum(b.inference.lerner_analytic_se) + ",")
    jpush(ind + "    " + jquote("lerner_hac_se") + ": " + jnum(b.inference.lerner_hac_se) + ",")
    jpush(ind + "    " + jquote("lerner_cluster_se") + ": " + jnum(b.inference.lerner_cluster_se) + ",")
    jpush(ind + "    " + jquote("hac_z_stat") + ": " + jnum(b.inference.hac_z_stat) + ",")
    jpush(ind + "    " + jquote("hac_p_value") + ": " + jnum(b.inference.hac_p_value) + ",")
    jpush(ind + "    " + jquote("cluster_t_stat") + ": " + jnum(b.inference.cluster_t_stat) + ",")
    jpush(ind + "    " + jquote("cluster_p_value") + ": " + jnum(b.inference.cluster_p_value))
    jpush(ind + "  }")
    jpush(ind + "}" + (comma ? "," : ""))
}

void jemit_pivotal(string scalar ind, string scalar key, struct PivotalResult scalar p, real scalar comma)
{
    string rowvector qkeys
    real scalar i
    qkeys = ("p01", "p05", "p10", "p25", "p50", "p75", "p90", "p95", "p99")
    jpush(ind + jquote(key) + ": {")
    jpush(ind + "  " + jquote("total_hours") + ": " + jint(p.total_hours) + ",")
    jpush(ind + "  " + jquote("positive_demand_hours") + ": " + jint(p.positive_demand_hours) + ",")
    jpush(ind + "  " + jquote("non_positive_demand_hours") + ": " + jint(p.non_positive_demand_hours) + ",")
    jpush(ind + "  " + jquote("mean_market_rsi") + ": " + jnum(p.mean_market_rsi) + ",")
    jpush(ind + "  " + jquote("std_market_rsi") + ": " + jnum(p.std_market_rsi) + ",")
    jpush(ind + "  " + jquote("load_weighted_market_rsi") + ": " + jnum(p.load_weighted_market_rsi) + ",")
    jpush(ind + "  " + jquote("min_market_rsi") + ": " + jnum(p.min_market_rsi) + ",")
    if (p.has_quantiles) {
        jpush(ind + "  " + jquote("market_rsi_quantiles") + ": {")
        for (i = 1; i <= 9; i++) {
            jpush(ind + "    " + jquote(qkeys[i]) + ": " + jnum(p.quantiles[i]) + (i < 9 ? "," : ""))
        }
        jpush(ind + "  },")
    }
    else {
        jpush(ind + "  " + jquote("market_rsi_quantiles") + ": null,")
    }
    jpush(ind + "  " + jquote("share_hours_rsi_below_1") + ": " + jnum(p.share_hours_rsi_below_1) + ",")
    jpush(ind + "  " + jquote("share_hours_rsi_below_warning") + ": " + jnum(p.share_hours_rsi_below_warning) + ",")
    jpush(ind + "  " + jquote("share_hours_net_rsi_below_1") + ": " + jnum(p.share_hours_net_rsi_below_1) + ",")
    jpush(ind + "  " + jquote("share_hours_joint_k_pivotal") + ": " + jnum(p.share_hours_joint_k_pivotal) + ",")
    jpush(ind + "  " + jquote("capacity_hhi") + ": " + jnum(p.capacity_hhi) + ",")
    jpush(ind + "  " + jquote("mean_net_capacity_hhi") + ": " + jnum(p.mean_net_capacity_hhi) + ",")
    jpush(ind + "  " + jquote("diagnostics") + ": {")
    jpush(ind + "    " + jquote("sheffrin_rsi_slope") + ": " + jnum(p.diag.sheffrin_rsi_slope) + ",")
    jpush(ind + "    " + jquote("sheffrin_rsi_hc1_se") + ": " + jnum(p.diag.sheffrin_rsi_hc1_se) + ",")
    jpush(ind + "    " + jquote("sheffrin_rsi_hac_se") + ": " + jnum(p.diag.sheffrin_rsi_hac_se) + ",")
    jpush(ind + "    " + jquote("sheffrin_rsi_cluster_se") + ": " + jnum(p.diag.sheffrin_rsi_cluster_se) + ",")
    jpush(ind + "    " + jquote("sheffrin_rsi_hac_p_value") + ": " + jnum(p.diag.sheffrin_rsi_hac_p_value) + ",")
    jpush(ind + "    " + jquote("sheffrin_r_squared") + ": " + jnum(p.diag.sheffrin_r_squared) + ",")
    jpush(ind + "    " + jquote("mean_price_tight_hours") + ": " + jnum(p.diag.mean_price_tight_hours) + ",")
    jpush(ind + "    " + jquote("mean_price_unconstrained_hours") + ": " + jnum(p.diag.mean_price_unconstrained_hours) + ",")
    jpush(ind + "    " + jquote("tight_price_premium") + ": " + jnum(p.diag.tight_price_premium) + ",")
    jpush(ind + "    " + jquote("welch_t_stat") + ": " + jnum(p.diag.welch_t_stat) + ",")
    jpush(ind + "    " + jquote("welch_p_value") + ": " + jnum(p.diag.welch_p_value) + ",")
    jpush(ind + "    " + jquote("permutation_p_value") + ": " + jnum(p.diag.permutation_p_value))
    jpush(ind + "  }")
    jpush(ind + "}" + (comma ? "," : ""))
}

void jemit_cournot_obj(string scalar ind, string scalar key, struct CournotResult scalar c, real scalar include_conv, real scalar comma)
{
    jpush(ind + jquote(key) + ": {")
    jpush(ind + "  " + jquote("hub_price") + ": " + jnum(c.hub_price) + ",")
    jpush(ind + "  " + jquote("load_weighted_price") + ": " + jnum(c.load_weighted_price) + ",")
    jpush(ind + "  " + jquote("total_quantity_mw") + ": " + jnum(c.total_quantity_mw) + ",")
    jpush(ind + "  " + jquote("total_production_cost") + ": " + jnum(c.total_production_cost) + ",")
    jpush(ind + "  " + jquote("total_consumer_surplus") + ": " + jnum(c.total_consumer_surplus) + ",")
    jpush(ind + "  " + jquote("total_producer_surplus") + ": " + jnum(c.total_producer_surplus) + ",")
    jpush(ind + "  " + jquote("total_congestion_rent") + ": " + jnum(c.total_congestion_rent) + ",")
    jpush(ind + "  " + jquote("total_welfare") + ": " + jnum(c.total_welfare) + ",")
    jpush(ind + "  " + jquote("output_hhi") + ": " + jnum(c.output_hhi) + ",")
    jpush(ind + "  " + jquote("weighted_lerner_index") + ": " + jnum(c.weighted_lerner_index) + ",")
    jpush(ind + "  " + jquote("kkt_residual") + ": " + jnum(c.kkt_residual) + ",")
    jpush(ind + "  " + jquote("iterations") + ": " + jint(c.iterations) + (include_conv ? "," : ""))
    if (include_conv) {
        jpush(ind + "  " + jquote("converged") + ": " + jbool(c.converged))
    }
    jpush(ind + "}" + (comma ? "," : ""))
}

void jemit_parity_obj(string scalar ind, string scalar key, struct ParityBundle scalar pb, real scalar comma)
{
    jpush(ind + jquote(key) + ": {")
    jpush(ind + "  " + jquote("engine") + ": " + jquote("StataNow 19.5 SE") + ",")
    jpush(ind + "  " + jquote("num_units") + ": " + jint(pb.num_units) + ",")
    jpush(ind + "  " + jquote("num_firms") + ": " + jint(pb.num_firms) + ",")
    jpush(ind + "  " + jquote("num_hours") + ": " + jint(pb.num_hours) + ",")
    jpush(ind + "  " + jquote("elapsed_ms") + ": " + jnum(pb.elapsed_ms) + ",")
    jpush(ind + "  " + jquote("demand_calibration") + ": {")
    jpush(ind + "    " + jquote("cournot_intercept") + ": " + jnum(pb.cournot_intercept) + ",")
    jpush(ind + "    " + jquote("cournot_slope") + ": " + jnum(pb.cournot_slope) + ",")
    jpush(ind + "    " + jquote("elasticity") + ": " + jnum(pb.elasticity) + ",")
    jpush(ind + "    " + jquote("price_cap") + ": " + jnum(pb.price_cap))
    jpush(ind + "  },")
    jemit_bbw(ind + "  ", "bbw_full_capacity", pb.bbw_full, 1)
    jemit_bbw(ind + "  ", "bbw_efor_derated", pb.bbw_der, 1)
    jpush_numvec(ind + "  ", "hourly_competitive_prices_full", pb.hourly_comp_prices, 1, 0)
    jemit_pivotal(ind + "  ", "pivotal_full_capacity", pb.piv_full, 1)
    jemit_pivotal(ind + "  ", "pivotal_efor_derated", pb.piv_der, 1)
    jpush_numvec(ind + "  ", "hourly_market_rsi_full", pb.hourly_rsi, 1, 0)
    jpush_numvec(ind + "  ", "firm_pivotal_hours_full", pb.firm_piv_hours, 1, 1)
    jemit_cournot_obj(ind + "  ", "cournot_single_node", pb.crn_single, 1, 1)
    jpush_numvec(ind + "  ", "cournot_firm_quantities_mw", pb.crn_single.firm_quantities_mw, 1, 0)
    jpush_numvec(ind + "  ", "cournot_firm_profits", pb.crn_single.firm_profits, 1, 0)
    jpush(ind + "  " + jquote("network_3bus_parity") + ": {")
    jpush(ind + "    " + jquote("ptdf_line0_bus1") + ": " + jnum(pb.net3.ptdf_line0_bus1) + ",")
    jemit_cournot_obj(ind + "    ", "poolco", pb.net3.poolco, 0, 1)
    jemit_cournot_obj(ind + "    ", "competitive_dcopf", pb.net3.competitive_dcopf, 0, 1)
    jemit_cournot_obj(ind + "    ", "bilateral", pb.net3.bilateral, 0, 0)
    jpush(ind + "  },")
    jpush(ind + "  " + jquote("sfe_parity") + ": {")
    jpush_numvec(ind + "    ", "linear_slopes", pb.sfe.linear_slopes, 1, 0)
    jpush_numvec(ind + "    ", "ode_terminal_quantities", pb.sfe.ode_terminal_quantities, 1, 0)
    jpush_numvec(ind + "    ", "ode_terminal_slopes", pb.sfe.ode_terminal_slopes, 1, 0)
    jpush(ind + "    " + jquote("max_ode_linear_error") + ": " + jnum(pb.sfe.max_ode_linear_error) + ",")
    jpush(ind + "    " + jquote("shock_400_clearing_price") + ": " + jnum(pb.sfe.shock_400_clearing_price) + ",")
    jpush(ind + "    " + jquote("shock_400_total_quantity_mw") + ": " + jnum(pb.sfe.shock_400_total_quantity_mw) + ",")
    jpush(ind + "    " + jquote("shock_400_weighted_lerner") + ": " + jnum(pb.sfe.shock_400_weighted_lerner))
    jpush(ind + "  }")
    jpush(ind + "}" + (comma ? "," : ""))
}

void jemit_bench_obj(string scalar ind, string scalar key, struct BenchBundle scalar bb, real scalar comma)
{
    jpush(ind + jquote(key) + ": {")
    jpush(ind + "  " + jquote("runs") + ": " + jint(bb.runs) + ",")
    jpush(ind + "  " + jquote("draws") + ": " + jint(bb.draws) + ",")
    jpush(ind + "  " + jquote("bootstrap_replications") + ": " + jint(bb.bootstrap_reps) + ",")
    jpush(ind + "  " + jquote("num_units") + ": " + jint(bb.num_units) + ",")
    jpush(ind + "  " + jquote("num_firms") + ": " + jint(bb.num_firms) + ",")
    jpush(ind + "  " + jquote("num_hours") + ": " + jint(bb.num_hours) + ",")
    jpush(ind + "  " + jquote("median_ms") + ": " + jnum(bb.median_ms) + ",")
    jpush(ind + "  " + jquote("mean_ms") + ": " + jnum(bb.mean_ms) + ",")
    jpush(ind + "  " + jquote("min_ms") + ": " + jnum(bb.min_ms) + ",")
    jpush(ind + "  " + jquote("max_ms") + ": " + jnum(bb.max_ms) + ",")
    jpush_numvec(ind + "  ", "runs_ms", bb.runs_ms, 1, 0)
    jpush(ind + "  " + jquote("median_component_ms") + ": {")
    jpush(ind + "    " + jquote("bbw") + ": " + jnum(bb.comp_med_ms[1]) + ",")
    jpush(ind + "    " + jquote("pivotal") + ": " + jnum(bb.comp_med_ms[2]) + ",")
    jpush(ind + "    " + jquote("cournot") + ": " + jnum(bb.comp_med_ms[3]) + ",")
    jpush(ind + "    " + jquote("sfe") + ": " + jnum(bb.comp_med_ms[4]))
    jpush(ind + "  },")
    jpush(ind + "  " + jquote("key_estimates") + ": {")
    jpush(ind + "    " + jquote("weighted_observed_price") + ": " + jnum(bb.weighted_observed_price) + ",")
    jpush(ind + "    " + jquote("weighted_competitive_price") + ": " + jnum(bb.weighted_competitive_price) + ",")
    jpush(ind + "    " + jquote("total_oligopoly_rent") + ": " + jnum(bb.total_oligopoly_rent) + ",")
    jpush(ind + "    " + jquote("bbw_weighted_lerner_index") + ": " + jnum(bb.bbw_weighted_lerner_index) + ",")
    jpush(ind + "    " + jquote("mean_market_rsi") + ": " + jnum(bb.mean_market_rsi) + ",")
    jpush(ind + "    " + jquote("share_hours_rsi_below_1") + ": " + jnum(bb.share_hours_rsi_below_1) + ",")
    jpush(ind + "    " + jquote("capacity_hhi") + ": " + jnum(bb.capacity_hhi) + ",")
    jpush(ind + "    " + jquote("cournot_hub_price") + ": " + jnum(bb.cournot_hub_price) + ",")
    jpush(ind + "    " + jquote("cournot_weighted_lerner_index") + ": " + jnum(bb.cournot_weighted_lerner_index) + ",")
    jpush(ind + "    " + jquote("cournot_kkt_residual") + ": " + jnum(bb.cournot_kkt_residual))
    jpush(ind + "  }")
    jpush(ind + "}" + (comma ? "," : ""))
}

end

* ---------------------------------------------------------------------------
* Helper Program: Normalize Raw Columns for Mata Ingestion
* ---------------------------------------------------------------------------
program define prep_unified_cols
    capture confirm string variable firm_id
    if _rc != 0 {
        quietly gen str64 _firm_key = strtrim(string(firm_id, "%20.0f")) if !missing(firm_id)
        quietly replace _firm_key = "" if missing(firm_id)
    }
    else {
        quietly gen str64 _firm_key = strtrim(firm_id)
    }

    capture confirm string variable is_strategic
    if _rc != 0 {
        quietly gen str8 _is_strategic_str = cond(is_strategic == 1, "true", cond(is_strategic == 0, "false", ""))
    }
    else {
        quietly gen str8 _is_strategic_str = strtrim(is_strategic)
    }

    capture confirm string variable is_must_take
    if _rc != 0 {
        quietly gen str8 _is_must_take_str = cond(is_must_take == 1, "true", cond(is_must_take == 0, "false", ""))
    }
    else {
        quietly gen str8 _is_must_take_str = strtrim(is_must_take)
    }
end

* ---------------------------------------------------------------------------
* Path Resolution (works from repo root or benchmarks/ subdirectory)
* ---------------------------------------------------------------------------
local data_dir "benchmarks/data"
local out_json "benchmarks/stata_results.json"
capture confirm file "benchmarks/data/parity.csv"
if _rc != 0 {
    capture confirm file "data/parity.csv"
    if _rc == 0 {
        local data_dir "data"
        local out_json "stata_results.json"
    }
}

* ---------------------------------------------------------------------------
* Stage 1: Parity Dataset (benchmarks/data/parity.csv)
* ---------------------------------------------------------------------------
timer on 1
timer on 10
import delimited using "`data_dir'/parity.csv", varnames(1) clear
timer off 10
quietly timer list 10
local p_io_ms = r(t10) * 1000.0

prep_unified_cols
timer on 11
mata:
_P_DATA = load_market_from_stata()
end
timer on 12
mata:
_P_PAR = run_parity_oracle(_P_DATA, 0.0)
end
timer off 12
timer off 11
timer off 1

quietly timer list 1
local parity_ms = r(t1) * 1000.0
quietly timer list 12
local p_oracle_ms = r(t12) * 1000.0
mata: _P_PAR.elapsed_ms = `p_oracle_ms'

* Built-in Stata cross-verification (regress HC1, newey HAC, regress cluster, Welch ttest)
* on parity.csv positive-demand hours against Mata diagnostics
preserve
quietly gen byte _is_hr = (lower(strtrim(record_type)) == "hour" | lower(strtrim(record_type)) == "market_hour")
quietly keep if _is_hr == 1
quietly gen double _q_res = gross_demand_mw - must_take_mw - net_imports_mw
quietly gen double _market_rsi = .
mata:
st_store(., "_market_rsi", _P_PAR.piv_full.full_rsi)
end
quietly keep if _q_res > 0 & !missing(_market_rsi)
quietly gen long _hour_seq = _n
quietly gen long _day_cl = floor(hour / 24)
quietly gen byte _tight = (_market_rsi < 1.10)
quietly gen byte _unconstrained = (_market_rsi >= 1.10)

quietly regress observed_price _market_rsi, vce(robust)
local stata_hc1_slope = _b[_market_rsi]
local stata_hc1_se = _se[_market_rsi]
local stata_r2 = e(r2)

quietly tsset _hour_seq
local bw = min(floor(4 * ((_N / 100)^(2/9))), _N - 1)
quietly newey observed_price _market_rsi, lag(`bw')
local stata_hac_se = _se[_market_rsi]
local stata_hac_p = 2 * ttail(e(df_r), abs(_b[_market_rsi] / _se[_market_rsi]))

quietly regress observed_price _market_rsi, vce(cluster _day_cl)
local stata_cl_se = _se[_market_rsi]

quietly ttest observed_price, by(_unconstrained) unequal
local stata_welch_t = r(t)
local stata_welch_p = r(p)

mata:
_diff_hc1 = abs(`stata_hc1_se' - _P_PAR.piv_full.diag.sheffrin_rsi_hc1_se)
_diff_hac = abs(`stata_hac_se' - _P_PAR.piv_full.diag.sheffrin_rsi_hac_se)
_diff_cl  = abs(`stata_cl_se'  - _P_PAR.piv_full.diag.sheffrin_rsi_cluster_se)
_diff_wt  = abs(`stata_welch_t' - _P_PAR.piv_full.diag.welch_t_stat)
printf("Built-in Stata cross-check diffs: HC1=%10.3e HAC=%10.3e CL=%10.3e WelchT=%10.3e\n", _diff_hc1, _diff_hac, _diff_cl, _diff_wt)
assert(_diff_hc1 < 1e-11 & _diff_hac < 1e-11 & _diff_cl < 1e-11 & _diff_wt < 1e-11)
end
restore

* Timed Benchmark on parity.csv (3 runs, 30 MC draws, 200 bootstrap reps)
local p_runs = 3
local b_draws = 30
local b_boot = 200
mata:
_P_RUNS_MS = J(`p_runs', 1, 0.0)
_P_COMP_BBW = J(`p_runs', 1, 0.0)
_P_COMP_PIV = J(`p_runs', 1, 0.0)
_P_COMP_CRN = J(`p_runs', 1, 0.0)
_P_COMP_SFE = J(`p_runs', 1, 0.0)
_pa = 0.0; _pb = 0.0
calibrate_cournot_demand(_P_DATA, _pa, _pb)
end

forvalues r = 1/`p_runs' {
    timer clear 30
    timer clear 31
    timer clear 32
    timer clear 33
    timer clear 34

    timer on 30
    timer on 31
    mata: _PB_BBW = solve_bbw_mc_and_bootstrap(_P_DATA, `b_draws', `b_boot', 24, 1000.0)
    timer off 31

    timer on 32
    mata: _PB_PIV = solve_pivotal(_P_DATA, 1, 1.10, 3, 1)
    timer off 32

    timer on 33
    mata: _PB_CRN = solve_cournot_single_node(_P_DATA, _pa, _pb, 1e-9, 4000, 0.35)
    timer off 33

    timer on 34
    mata: _PB_SFE = solve_sfe_parity()
    timer off 34
    timer off 30

    quietly timer list 30
    local r_tot = r(t30) * 1000.0
    quietly timer list 31
    local r_bbw = r(t31) * 1000.0
    quietly timer list 32
    local r_piv = r(t32) * 1000.0
    quietly timer list 33
    local r_crn = r(t33) * 1000.0
    quietly timer list 34
    local r_sfe = r(t34) * 1000.0

    mata: _P_RUNS_MS[`r'] = `r_tot'
    mata: _P_COMP_BBW[`r'] = `r_bbw'
    mata: _P_COMP_PIV[`r'] = `r_piv'
    mata: _P_COMP_CRN[`r'] = `r_crn'
    mata: _P_COMP_SFE[`r'] = `r_sfe'
}

mata:
_P_BENCH = make_bench_bundle(`p_runs', `b_draws', `b_boot', _P_DATA, _P_RUNS_MS, _P_COMP_BBW, _P_COMP_PIV, _P_COMP_CRN, _P_COMP_SFE, _PB_BBW, _PB_PIV, _PB_CRN)
end

* ---------------------------------------------------------------------------
* Stage 2: Scale Dataset (benchmarks/data/scale.csv — 1,500 units x 8,760 hrs)
* ---------------------------------------------------------------------------
timer on 2
timer on 40
import delimited using "`data_dir'/scale.csv", varnames(1) clear
timer off 40
quietly timer list 40
local s_io_ms = r(t40) * 1000.0

prep_unified_cols
timer on 41
mata:
_S_DATA = load_market_from_stata()
_S_PAR = run_parity_oracle(_S_DATA, 0.0)
end
timer off 41
quietly timer list 41
local s_oracle_ms = r(t41) * 1000.0
mata: _S_PAR.elapsed_ms = `s_oracle_ms'

* Run 3 timed benchmark iterations on full uncapped scale.csv (30 draws, 200 bootstrap)
* Monitor elapsed after run 1; if single run > 15s, cap iterations to 1 to stay < 60s.
local s_runs = 3
mata:
_S_RUNS_MS = J(3, 1, 0.0)
_S_COMP_BBW = J(3, 1, 0.0)
_S_COMP_PIV = J(3, 1, 0.0)
_S_COMP_CRN = J(3, 1, 0.0)
_S_COMP_SFE = J(3, 1, 0.0)
_sa = 0.0; _sb = 0.0
calibrate_cournot_demand(_S_DATA, _sa, _sb)
end

local actual_s_runs = 0
forvalues r = 1/`s_runs' {
    if (`r' == 2 & `actual_s_runs' == 1) {
        mata: st_local("_r1_s", strofreal(_S_RUNS_MS[1] / 1000.0))
        if (`_r1_s' > 15.0) {
            continue, break
        }
    }
    timer clear 50
    timer clear 51
    timer clear 52
    timer clear 53
    timer clear 54

    timer on 50
    timer on 51
    mata: _SB_BBW = solve_bbw_mc_and_bootstrap(_S_DATA, `b_draws', `b_boot', 24, 1000.0)
    timer off 51

    timer on 52
    mata: _SB_PIV = solve_pivotal(_S_DATA, 1, 1.10, 3, 1)
    timer off 52

    timer on 53
    mata: _SB_CRN = solve_cournot_single_node(_S_DATA, _sa, _sb, 1e-9, 4000, 0.35)
    timer off 53

    timer on 54
    mata: _SB_SFE = solve_sfe_parity()
    timer off 54
    timer off 50

    quietly timer list 50
    local r_tot = r(t50) * 1000.0
    quietly timer list 51
    local r_bbw = r(t51) * 1000.0
    quietly timer list 52
    local r_piv = r(t52) * 1000.0
    quietly timer list 53
    local r_crn = r(t53) * 1000.0
    quietly timer list 54
    local r_sfe = r(t54) * 1000.0

    local actual_s_runs = `actual_s_runs' + 1
    mata: _S_RUNS_MS[`actual_s_runs'] = `r_tot'
    mata: _S_COMP_BBW[`actual_s_runs'] = `r_bbw'
    mata: _S_COMP_PIV[`actual_s_runs'] = `r_piv'
    mata: _S_COMP_CRN[`actual_s_runs'] = `r_crn'
    mata: _S_COMP_SFE[`actual_s_runs'] = `r_sfe'
}
timer off 2
quietly timer list 2
local scale_total_ms = r(t2) * 1000.0

if `actual_s_runs' < `s_runs' {
    local scale_note "Uncapped 1,500 units x 8,760 hours (30 MC draws, 200 bootstrap); runs capped from 3 to 1 to stay within 60s timeout."
}
else {
    local scale_note "Uncapped: full 1,500 units x 8,760 hours in scale.csv (3 runs x 30 MC draws, 200 bootstrap)."
}

mata:
_S_RUNS_MS = _S_RUNS_MS[1..`actual_s_runs']
_S_COMP_BBW = _S_COMP_BBW[1..`actual_s_runs']
_S_COMP_PIV = _S_COMP_PIV[1..`actual_s_runs']
_S_COMP_CRN = _S_COMP_CRN[1..`actual_s_runs']
_S_COMP_SFE = _S_COMP_SFE[1..`actual_s_runs']

_S_BENCH = make_bench_bundle(`actual_s_runs', `b_draws', `b_boot', _S_DATA, _S_RUNS_MS, _S_COMP_BBW, _S_COMP_PIV, _S_COMP_CRN, _S_COMP_SFE, _SB_BBW, _SB_PIV, _SB_CRN)

/* ---------------------------------------------------------------------------
 * Stage 3: Emit Clean Valid JSON to benchmarks/stata_results.json
 * --------------------------------------------------------------------------- */
_JLEN = 0
jpush("{")
jpush("  " + jquote("engine") + ": " + jquote("StataNow 19.5 SE") + ",")
jpush("  " + jquote("stata_version") + ": " + jquote(strtrim(strofreal(c("stata_version"))) + " " + c("edition_real")) + ",")
jpush("  " + jquote("parity_ms") + ": " + jnum(`parity_ms') + ",")
jpush("  " + jquote("scale_ms_median") + ": " + jnum(_S_BENCH.median_ms) + ",")
jpush_numvec("  ", "scale_runs_ms", _S_BENCH.runs_ms, 1, 0)
jpush("  " + jquote("scale_n") + ": " + jint(_S_DATA.num_hours) + ",")
jpush("  " + jquote("scale_total_ms") + ": " + jnum(`scale_total_ms') + ",")
jpush("  " + jquote("scale_note") + ": " + jquote(st_local("scale_note")) + ",")
jemit_parity_obj("  ", "parity_metrics", _P_PAR, 1)
jpush("  " + jquote("parity_dataset") + ": {")
jpush("    " + jquote("path") + ": " + jquote("benchmarks/data/parity.csv") + ",")
jpush("    " + jquote("io_ms") + ": " + jnum(`p_io_ms') + ",")
jemit_parity_obj("    ", "parity", _P_PAR, 1)
jemit_bench_obj("    ", "bench", _P_BENCH, 0)
jpush("  },")
jpush("  " + jquote("scale_dataset") + ": {")
jpush("    " + jquote("path") + ": " + jquote("benchmarks/data/scale.csv") + ",")
jpush("    " + jquote("io_ms") + ": " + jnum(`s_io_ms') + ",")
jemit_parity_obj("    ", "parity", _S_PAR, 1)
jemit_bench_obj("    ", "bench", _S_BENCH, 0)
jpush("  }")
jpush("}")

_out_path = st_local("out_json")
(void) _unlink(_out_path)
_jfh = fopen(_out_path, "w")
for (_ji = 1; _ji <= _JLEN; _ji++) {
    fput(_jfh, _JLINES[_ji])
}
fclose(_jfh)
end

display as text "StataNow 19.5 SE benchmark complete:"
display as text "  parity_ms        = " %12.3f `parity_ms'
display as text "  scale_total_ms   = " %12.3f `scale_total_ms'
mata: printf("  scale_ms_median  = %12.3f\n", _S_BENCH.median_ms)

exit, clear
