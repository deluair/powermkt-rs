*! version 0.1.0  29dec2026
*! powermkt -- Zero-extra-crate Stata wrapper for the powermkt-rs Rust engine
*!
*! Calls the compiled `powermkt` (`powermkt-cli`) binary via temporary CSV + `shell`,
*! parses the JSON result in built-in Mata (zero SSC dependencies), and stores
*! all estimates in both `e()` and `r()` scalars/matrices.
*!
*! Syntax:
*!   powermkt [subcmd] [using filename] [if] [in] [, options]
*!
*! Subcommands:
*!   estimate  (default) Full BBW + Pivotal/RSI + Cournot + SFE suite
*!   bbw       Borenstein, Bushnell & Wolak (2002, AER) markup decomposition
*!   pivotal   PSI, RSI, TPS, HHI & Sheffrin (2002) hourly market screens
*!   cournot   Cournot-Nash oligopoly equilibrium (LCP Lemke / PGS / IBR)
*!   sfe       Klemperer-Meyer (1989) / Green-Newbery (1992) asymmetric SFE
*!   parity    Exact deterministic parity bundle
*!   info      Query compiled binary defaults and thread parallelism
*!
*! Examples:
*!   adopath ++ "wrappers/stata"
*!   powermkt estimate using "benchmarks/data/parity.csv", draws(30) bootstrap(200)
*!   ereturn list
*!   return list
*!   display "BBW Lerner = " %6.4f e(bbw_lerner) " (HAC SE = " %6.4f e(bbw_lerner_hac_se) ")"
*!
*!   import delimited "benchmarks/data/parity.csv", clear
*!   powermkt estimate, draws(30) bootstrap(200) elasticity(-0.2)
*!   powermkt sfe, costslopes("0.02,0.05,0.10") slope(8.0)

program define powermkt, eclass
    version 14.0

    syntax [anything(name=subcmd id="subcommand")] [using/] [if] [in] [, ///
        INPut(string)          ///
        FLeet(string)          ///
        HOurs(string)          ///
        EIA860(string)         ///
        EIA923(string)         ///
        STate(string)          ///
        MAXunits(integer 0)    ///
        NUMhours(integer 0)    ///
        DRaws(integer -1)      ///
        SEed(string)           ///
        BOotstrap(integer -1)  ///
        BLockhours(integer 24) ///
        PRICEcap(real 1000)    ///
        ELasticity(string)     ///
        INTercept(string)      ///
        SLope(string)          ///
        MOdel(string)          ///
        MEthod(string)         ///
        BAsis(string)          ///
        COSTSlopes(string)     ///
        COSTIntercept(string)  ///
        PMIn(string)           ///
        PMAx(string)           ///
        GRid(integer 21)       ///
        THreads(integer 0)     ///
        BIN(string)            ///
        NOHeader               ///
    ]

    local subcmd = lower(trim(`"`subcmd'"'))
    if `"`subcmd'"' == "" {
        local subcmd "estimate"
    }
    if !inlist(`"`subcmd'"', "estimate", "bbw", "pivotal", "cournot", "sfe", "parity", "info") {
        display as error `"powermkt: unknown subcommand `"`subcmd'"' (expected estimate, bbw, pivotal, cournot, sfe, parity, or info)"'
        exit 198
    }

    if `"`using'"' != "" {
        if `"`input'"' != "" {
            display as error "powermkt: specify either `using' or `input()', not both"
            exit 198
        }
        local input `"`using'"'
    }

    * 1. Locate compiled Rust binary (`powermkt` / `powermkt-cli`)
    _powermkt_find_bin, bin(`"`bin'"')
    local rustbin `"`r(binary)'"'

    * 2. Marshal dataset or file arguments to temporary CSVs
    tempfile tmp_in tmp_fleet tmp_hours tmp_out tmp_err
    local cli_args ""

    if inlist(`"`subcmd'"', "estimate", "parity") {
        if `"`input'"' != "" {
            confirm file `"`input'"'
            local cli_args `"`cli_args' --input "`input'""'
            if `"`hours'"' != "" {
                confirm file `"`hours'"'
                local cli_args `"`cli_args' --hours "`hours'""'
            }
        }
        else if `"`eia860'"' != "" {
            confirm file `"`eia860'"'
            local cli_args `"`cli_args' --eia860 "`eia860'""'
            if `"`eia923'"' != "" {
                confirm file `"`eia923'"'
                local cli_args `"`cli_args' --eia923 "`eia923'""'
            }
            if `"`hours'"' != "" {
                confirm file `"`hours'"'
                local cli_args `"`cli_args' --hours "`hours'""'
            }
        }
        else if `"`fleet'"' != "" {
            confirm file `"`fleet'"'
            local cli_args `"`cli_args' --fleet "`fleet'""'
            if `"`hours'"' != "" {
                confirm file `"`hours'"'
                local cli_args `"`cli_args' --hours "`hours'""'
            }
        }
        else {
            if _N == 0 {
                display as error "powermkt: no observations in memory and no `using'/`input()'/`fleet()' file supplied"
                exit 2000
            }
            _powermkt_export_mem `if' `in', outfile(`"`tmp_in'"')
            local cli_args `"`cli_args' --input "`tmp_in'""'
            if `"`hours'"' != "" {
                confirm file `"`hours'"'
                local cli_args `"`cli_args' --hours "`hours'""'
            }
        }
    }
    else if inlist(`"`subcmd'"', "bbw", "pivotal") {
        if `"`fleet'"' != "" {
            confirm file `"`fleet'"'
            if `"`hours'"' == "" {
                display as error `"powermkt `subcmd': specify `hours(filename)' alongside `fleet()'"'
                exit 198
            }
            confirm file `"`hours'"'
            local cli_args `"`cli_args' --fleet "`fleet'" --hours "`hours'""'
        }
        else if `"`eia860'"' != "" {
            confirm file `"`eia860'"'
            if `"`eia923'"' == "" | `"`hours'"' == "" {
                display as error `"powermkt `subcmd': `eia860()' requires both `eia923()' and `hours()'"'
                exit 198
            }
            confirm file `"`eia923'"'
            confirm file `"`hours'"'
            local cli_args `"`cli_args' --eia860 "`eia860'" --eia923 "`eia923'" --hours "`hours'""'
        }
        else if `"`input'"' != "" {
            confirm file `"`input'"'
            mata: _pm_split_unified_csv(`"`input'"', `"`tmp_fleet'"', `"`tmp_hours'"')
            local cli_args `"`cli_args' --fleet "`tmp_fleet'" --hours "`tmp_hours'""'
        }
        else {
            if _N == 0 {
                display as error "powermkt: no observations in memory and no input file supplied"
                exit 2000
            }
            _powermkt_export_mem `if' `in', outfile(`"`tmp_in'"')
            if `"`hours'"' != "" {
                confirm file `"`hours'"'
                local cli_args `"`cli_args' --fleet "`tmp_in'" --hours "`hours'""'
            }
            else {
                mata: _pm_split_unified_csv(`"`tmp_in'"', `"`tmp_fleet'"', `"`tmp_hours'"')
                local cli_args `"`cli_args' --fleet "`tmp_fleet'" --hours "`tmp_hours'""'
            }
        }
    }
    else if `"`subcmd'"' == "cournot" {
        if `"`fleet'"' != "" {
            confirm file `"`fleet'"'
            local cli_args `"`cli_args' --fleet "`fleet'""'
        }
        else if `"`eia860'"' != "" {
            confirm file `"`eia860'"'
            if `"`eia923'"' == "" {
                display as error "powermkt cournot: `eia860()' requires `eia923()'"
                exit 198
            }
            confirm file `"`eia923'"'
            local cli_args `"`cli_args' --eia860 "`eia860'" --eia923 "`eia923'""'
        }
        else if `"`input'"' != "" {
            confirm file `"`input'"'
            mata: _pm_extract_fleet_csv(`"`input'"', `"`tmp_fleet'"')
            local cli_args `"`cli_args' --fleet "`tmp_fleet'""'
        }
        else {
            if _N == 0 {
                display as error "powermkt: no observations in memory and no fleet file supplied"
                exit 2000
            }
            _powermkt_export_mem `if' `in', outfile(`"`tmp_in'"')
            mata: _pm_extract_fleet_csv(`"`tmp_in'"', `"`tmp_fleet'"')
            local cli_args `"`cli_args' --fleet "`tmp_fleet'""'
        }
    }

    * 3. Append subcommand-specific CLI options
    if inlist(`"`subcmd'"', "estimate", "bbw", "pivotal", "parity") {
        local cli_args `"`cli_args' --threads `threads'"'
    }
    if inlist(`"`subcmd'"', "estimate", "bbw") {
        if `draws' >= 0 {
            local cli_args `"`cli_args' --draws `draws'"'
        }
        if `"`seed'"' != "" {
            local cli_args `"`cli_args' --seed `seed'"'
        }
        if `bootstrap' >= 0 {
            local cli_args `"`cli_args' --bootstrap `bootstrap'"'
        }
        local cli_args `"`cli_args' --block-hours `blockhours'"'
        local cli_args `"`cli_args' --price-cap `pricecap'"'
    }
    if `"`subcmd'"' == "parity" {
        local cli_args `"`cli_args' --price-cap `pricecap'"'
    }
    if inlist(`"`subcmd'"', "estimate", "bbw", "pivotal", "parity") & `"`elasticity'"' != "" {
        local cli_args `"`cli_args' --elasticity `elasticity'"'
    }
    if inlist(`"`subcmd'"', "estimate", "bbw", "pivotal", "cournot") {
        if `"`state'"' != "" {
            local cli_args `"`cli_args' --state `state'"'
        }
        if `maxunits' > 0 {
            local cli_args `"`cli_args' --max-units `maxunits'"'
        }
    }
    if `"`subcmd'"' == "estimate" & `numhours' > 0 {
        local cli_args `"`cli_args' --num-hours `numhours'"'
    }
    if `"`subcmd'"' == "pivotal" & `"`basis'"' != "" {
        local cli_args `"`cli_args' --basis `basis'"'
    }
    if inlist(`"`subcmd'"', "estimate", "parity", "cournot") {
        if `"`intercept'"' != "" {
            local cli_args `"`cli_args' --demand-intercept `intercept'"'
        }
        if `"`slope'"' != "" {
            local cli_args `"`cli_args' --demand-slope `slope'"'
        }
    }
    if `"`subcmd'"' == "cournot" {
        if `"`model'"' != "" {
            local cli_args `"`cli_args' --model `model'"'
        }
        if `"`method'"' != "" {
            local cli_args `"`cli_args' --method `method'"'
        }
    }
    if `"`subcmd'"' == "sfe" {
        if `"`costslopes'"' != "" {
            local cli_args `"`cli_args' --cost-slopes `costslopes'"'
        }
        if `"`slope'"' != "" {
            local cli_args `"`cli_args' --demand-slope `slope'"'
        }
        if `"`costintercept'"' != "" {
            local cli_args `"`cli_args' --cost-intercept `costintercept'"'
        }
        if `"`pmin'"' != "" {
            local cli_args `"`cli_args' --price-min `pmin'"'
        }
        if `"`pmax'"' != "" {
            local cli_args `"`cli_args' --price-max `pmax'"'
        }
        local cli_args `"`cli_args' --grid `grid'"'
    }

    * 4. Execute compiled Rust engine via `shell`
    if "`c(os)'" == "Windows" {
        if `"`subcmd'"' == "info" {
            quietly shell "`rustbin'" info > "`tmp_out'" 2> "`tmp_err'"
        }
        else {
            quietly shell "`rustbin'" `subcmd' `cli_args' --output "`tmp_out'" > NUL 2> "`tmp_err'"
        }
    }
    else {
        if `"`subcmd'"' == "info" {
            quietly shell "`rustbin'" info > "`tmp_out'" 2> "`tmp_err'"
        }
        else {
            quietly shell "`rustbin'" `subcmd' `cli_args' --output "`tmp_out'" > /dev/null 2> "`tmp_err'"
        }
    }

    capture confirm file `"`tmp_out'"'
    if _rc != 0 {
        display as error "powermkt: Rust CLI failed to produce JSON output"
        capture type `"`tmp_err'"'
        exit 198
    }

    * 5. Parse JSON payload in Mata into temporary Stata matrices & locals
    tempname pm_scalars pm_slopes pm_slopes_r pm_b pm_V pm_l pm_se
    local pm_has_scalars 0
    local pm_has_slopes 0
    local pm_version ""
    local pm_schema ""
    local pm_hsrc ""

    mata: _pm_parse_json_to_stata(`"`tmp_out'"', `"`subcmd'"', "`pm_scalars'", "`pm_slopes'")

    if !`pm_has_scalars' {
        display as error "powermkt: failed to parse CLI JSON output"
        capture type `"`tmp_err'"'
        exit 198
    }

    * 6. Store results into `e()` (posting exact 1x1 b/V for BBW Lerner when HAC SE > 0)
    local posted_bv 0
    if inlist(`"`subcmd'"', "estimate", "bbw") {
        local idx_l = colnumb(`pm_scalars', "bbw_lerner")
        local idx_se = colnumb(`pm_scalars', "bbw_lerner_hac_se")
        local idx_n = colnumb(`pm_scalars', "bbw_num_hours")
        if `idx_l' != . & `idx_se' != . {
            scalar `pm_l' = `pm_scalars'[1, `idx_l']
            scalar `pm_se' = `pm_scalars'[1, `idx_se']
            if !missing(`pm_l') & !missing(`pm_se') & `pm_se' > 0 {
                matrix `pm_b' = (`pm_l')
                matrix colnames `pm_b' = bbw_lerner
                matrix `pm_V' = (`pm_se' * `pm_se')
                matrix rownames `pm_V' = bbw_lerner
                matrix colnames `pm_V' = bbw_lerner
                if `idx_n' != . {
                    local n_obs = round(`pm_scalars'[1, `idx_n'])
                    ereturn post `pm_b' `pm_V', obs(`n_obs')
                }
                else {
                    ereturn post `pm_b' `pm_V'
                }
                local posted_bv 1
            }
        }
    }
    if !`posted_bv' {
        ereturn clear
    }

    local scols : colnames `pm_scalars'
    local k_sc = colsof(`pm_scalars')
    forvalues j = 1/`k_sc' {
        local nm : word `j' of `scols'
        ereturn scalar `nm' = `pm_scalars'[1, `j']
    }

    if `pm_has_slopes' {
        matrix `pm_slopes_r' = `pm_slopes'
        ereturn matrix sfe_slopes = `pm_slopes'
    }

    ereturn local cmd "powermkt"
    ereturn local subcmd `"`subcmd'"'
    ereturn local binary `"`rustbin'"'
    if `"`pm_version'"' != "" ereturn local version `"`pm_version'"'
    if `"`pm_schema'"' != "" ereturn local input_schema `"`pm_schema'"'
    if `"`pm_hsrc'"' != "" ereturn local hours_source `"`pm_hsrc'"'

    * 7. Display concise econometric summary table
    if "`noheader'" == "" {
        _powermkt_display `"`subcmd'"' "`pm_scalars'" "`pm_has_slopes'" "`pm_slopes_r'"
    }

    * 8. Mirror all scalars & matrices into `r()` via final rclass helper
    _powermkt_return_r "`pm_scalars'" `"`subcmd'"' `"`rustbin'"' "`pm_has_slopes'" "`pm_slopes_r'"
end

program define _powermkt_export_mem
    version 14.0
    syntax [if] [in], OUTfile(string)
    if `"`if'`in'"' != "" {
        marksample touse, novarlist
        preserve
        quietly keep if `touse'
        if _N == 0 {
            restore
            display as error "powermkt: no observations satisfy `if'/`in' condition"
            exit 2000
        }
        quietly export delimited using `"`outfile'"', replace
        restore
    }
    else {
        quietly export delimited using `"`outfile'"', replace
    }
end

program define _powermkt_find_bin, rclass
    version 14.0
    syntax [, BIN(string)]

    local is_win = ("`c(os)'" == "Windows")
    if `"`bin'"' != "" {
        confirm file `"`bin'"'
        return local binary `"`bin'"'
        exit
    }

    local env_bin : environment POWERMKT_BIN
    if `"`env_bin'"' != "" {
        capture confirm file `"`env_bin'"'
        if _rc == 0 {
            return local binary `"`env_bin'"'
            exit
        }
    }

    local cargo_target : environment CARGO_TARGET_DIR
    local dirs ""
    if `"`cargo_target'"' != "" {
        local dirs `"`dirs' "`cargo_target'""'
    }
    local dirs `"`dirs' "target" "../target" "../../target""'

    if `is_win' {
        local names "powermkt.exe powermkt-cli.exe powermkt powermkt-cli"
    }
    else {
        local names "powermkt powermkt-cli"
    }

    foreach d of local dirs {
        foreach prof in release debug {
            foreach nm of local names {
                local cand `"`d'/`prof'/`nm'"'
                capture confirm file `"`cand'"'
                if _rc == 0 {
                    return local binary `"`cand'"'
                    exit
                }
            }
        }
    }

    * Fallback to executable on PATH
    return local binary "powermkt"
end

program define _powermkt_return_r, rclass
    version 14.0
    args matname subcmd rustbin has_slopes slopes_mat

    local scols : colnames `matname'
    local k_sc = colsof(`matname')
    forvalues j = 1/`k_sc' {
        local nm : word `j' of `scols'
        return scalar `nm' = `matname'[1, `j']
    }
    if `has_slopes' {
        return matrix sfe_slopes = `slopes_mat'
    }
    return local cmd "powermkt"
    return local subcmd `"`subcmd'"'
    return local binary `"`rustbin'"'
end

program define _powermkt_display
    version 14.0
    args subcmd matname has_slopes slopes_mat

    local idx_ms = colnumb(`matname', "elapsed_ms")
    local ms_str ""
    if `idx_ms' != . {
        local ms_val : display %8.2f `matname'[1, `idx_ms']
        local ms_str " (`=trim("`ms_val'")' ms)"
    }

    display as text ""
    display as text "{hline 72}"
    display as text "powermkt-rs (" as result `"`subcmd'"' as text ")" as text `"`ms_str'"'
    display as text "{hline 72}"

    if `"`subcmd'"' == "info" {
        local i_par = colnumb(`matname', "available_parallelism")
        local i_cap = colnumb(`matname', "bbw_default_price_cap")
        local v_par = .
        local v_cap = .
        if `i_par' != . local v_par = `matname'[1, `i_par']
        if `i_cap' != . local v_cap = `matname'[1, `i_cap']
        display as text "Engine Info"
        display as text "  Available Parallelism      : " as result %12.0f `v_par' as text " threads"
        display as text "  Default Price Cap (VOLL)   : " as result %12.2f `v_cap' as text " $/MWh"
    }
    if inlist(`"`subcmd'"', "estimate", "bbw", "parity") {
        local i_po = colnumb(`matname', "bbw_obs_price")
        local i_pc = colnumb(`matname', "bbw_comp_price")
        local i_ln = colnumb(`matname', "bbw_lerner")
        local i_lse = colnumb(`matname', "bbw_lerner_hac_se")
        local i_or = colnumb(`matname', "bbw_oligopoly_rent")
        local i_hp = colnumb(`matname', "bbw_hac_p")
        if `i_pc' != . {
            local v_po = .
            local v_pc = `matname'[1, `i_pc']
            local v_ln = .
            local v_lse = .
            local v_or = .
            local v_hp = .
            if `i_po' != . local v_po = `matname'[1, `i_po']
            if `i_ln' != . local v_ln = `matname'[1, `i_ln']
            if `i_lse' != . local v_lse = `matname'[1, `i_lse']
            if `i_or' != . local v_or = `matname'[1, `i_or']
            if `i_hp' != . local v_hp = `matname'[1, `i_hp']
            display as text "BBW (2002) Competitive Benchmark"
            display as text "  Weighted Observed Price    : " as result %12.4f `v_po' as text " $/MWh"
            display as text "  Weighted Competitive Price : " as result %12.4f `v_pc' as text " $/MWh"
            display as text "  Load-Weighted Lerner Index : " as result %12.6f `v_ln' ///
                as text "   (HAC SE: " as result %8.6f `v_lse' as text ")"
            display as text "  Total Oligopoly Rent       : " as result %14.2fc `v_or' ///
                as text "   (HAC p:  " as result %8.4f `v_hp' as text ")"
        }
    }
    if inlist(`"`subcmd'"', "estimate", "pivotal", "parity") {
        local i_rsi = colnumb(`matname', "piv_mean_rsi")
        local i_sh1 = colnumb(`matname', "piv_share_rsi_lt1")
        local i_hhi = colnumb(`matname', "piv_cap_hhi")
        if `i_rsi' != . {
            local v_rsi = `matname'[1, `i_rsi']
            local v_sh1 = .
            local v_hhi = .
            if `i_sh1' != . local v_sh1 = 100 * `matname'[1, `i_sh1']
            if `i_hhi' != . local v_hhi = `matname'[1, `i_hhi']
            display as text "Pivotal Supplier & RSI Screens"
            display as text "  Mean Market RSI            : " as result %12.4f `v_rsi'
            display as text "  Share Hours RSI < 1.0      : " as result %11.2f `v_sh1' as text "%"
            display as text "  Capacity HHI               : " as result %12.2f `v_hhi'
        }
    }
    if inlist(`"`subcmd'"', "estimate", "cournot", "parity") {
        local i_cp = colnumb(`matname', "crn_hub_price")
        local i_cl = colnumb(`matname', "crn_lerner")
        local i_kk = colnumb(`matname', "crn_kkt_residual")
        if `i_cp' != . {
            local v_cp = `matname'[1, `i_cp']
            local v_cl = .
            local v_kk = .
            if `i_cl' != . local v_cl = `matname'[1, `i_cl']
            if `i_kk' != . local v_kk = `matname'[1, `i_kk']
            display as text "Cournot-Nash Equilibrium"
            display as text "  Hub Price                  : " as result %12.4f `v_cp' as text " $/MWh"
            display as text "  Weighted Lerner Index      : " as result %12.6f `v_cl'
            display as text "  KKT Residual               : " as result %12.3e `v_kk'
        }
    }
    if inlist(`"`subcmd'"', "estimate", "sfe", "parity") & `has_slopes' {
        local nf = colsof(`slopes_mat')
        display as text "Asymmetric SFE Linear Slopes (" as result `nf' as text " firms stored in e(sfe_slopes) / r(sfe_slopes))"
    }
    display as text "{hline 72}"
end

* ---------------------------------------------------------------------------
* Built-in Mata Helpers: Unified CSV Splitter & RFC-8259 JSON Parser
* ---------------------------------------------------------------------------
mata:
mata set matastrict off

real scalar _pm_find_record_type_col(string scalar header)
{
    real scalar pos, n, col, in_q
    string scalar ch, cell, clean
    n = strlen(header)
    col = 1
    in_q = 0
    cell = ""
    for (pos = 1; pos <= n; pos++) {
        ch = substr(header, pos, 1)
        if (ch == char(34)) {
            in_q = !in_q
        }
        else if (ch == "," & !in_q) {
            clean = strlower(strtrim(cell))
            if (clean == "record_type" | clean == "row_type") return(col)
            col++
            cell = ""
        }
        else {
            cell = cell + ch
        }
    }
    clean = strlower(strtrim(cell))
    if (clean == "record_type" | clean == "row_type") return(col)
    return(0)
}

void _pm_split_unified_csv(string scalar src_path, string scalar fleet_path, string scalar hours_path)
{
    real scalar fh_in, fh_f, fh_h, type_col, n_u, n_h
    string scalar header, line, kind

    fh_in = fopen(src_path, "r")
    header = fget(fh_in)
    if (header == J(0, 0, "")) {
        fclose(fh_in)
        _error(3498, "powermkt: input CSV is empty")
    }
    type_col = _pm_find_record_type_col(header)
    if (type_col == 0) {
        fclose(fh_in)
        _error(3498, "powermkt: CSV has no record_type column; pass both fleet() and hours()")
    }

    fh_f = fopen(fleet_path, "w")
    fh_h = fopen(hours_path, "w")
    fput(fh_f, header)
    fput(fh_h, header)
    n_u = 0
    n_h = 0

    while ((line = fget(fh_in)) != J(0, 0, "")) {
        kind = strlower(strtrim(_pm_csv_cell(line, type_col)))
        if (kind == "unit" | kind == "generator") {
            fput(fh_f, line)
            n_u++
        }
        else if (kind == "hour" | kind == "market_hour") {
            fput(fh_h, line)
            n_h++
        }
    }
    fclose(fh_in)
    fclose(fh_f)
    fclose(fh_h)
    if (n_u == 0 | n_h == 0) {
        _error(3498, "powermkt: unified CSV must contain both unit and hour rows")
    }
}

void _pm_extract_fleet_csv(string scalar src_path, string scalar fleet_path)
{
    real scalar fh_in, fh_f, type_col
    string scalar header, line, kind

    fh_in = fopen(src_path, "r")
    header = fget(fh_in)
    if (header == J(0, 0, "")) {
        fclose(fh_in)
        _error(3498, "powermkt: input CSV is empty")
    }
    type_col = _pm_find_record_type_col(header)

    fh_f = fopen(fleet_path, "w")
    fput(fh_f, header)
    while ((line = fget(fh_in)) != J(0, 0, "")) {
        if (type_col == 0) {
            fput(fh_f, line)
        }
        else {
            kind = strlower(strtrim(_pm_csv_cell(line, type_col)))
            if (kind == "unit" | kind == "generator") {
                fput(fh_f, line)
            }
        }
    }
    fclose(fh_in)
    fclose(fh_f)
}

string scalar _pm_csv_cell(string scalar line, real scalar target_col)
{
    real scalar pos, n, col, in_q
    string scalar ch, out
    n = strlen(line)
    col = 1
    in_q = 0
    out = ""
    for (pos = 1; pos <= n; pos++) {
        ch = substr(line, pos, 1)
        if (ch == char(34)) {
            in_q = !in_q
        }
        else if (ch == "," & !in_q) {
            if (col == target_col) return(out)
            col++
            out = ""
        }
        else if (col == target_col) {
            out = out + ch
        }
    }
    if (col == target_col) return(out)
    return("")
}

struct _pm_jstate {
    string scalar s
    real scalar pos
    real scalar n
    string colvector skeys
    real colvector svals
    string colvector tkeys
    string colvector tvals
    real rowvector slopes
    real scalar has_slopes
}

void _pm_jws(struct _pm_jstate scalar st)
{
    string scalar ch
    while (st.pos <= st.n) {
        ch = substr(st.s, st.pos, 1)
        if (ch == " " | ch == char(9) | ch == char(10) | ch == char(13)) {
            st.pos = st.pos + 1
        }
        else {
            break
        }
    }
}

string scalar _pm_jstr(struct _pm_jstate scalar st)
{
    string scalar out, ch, esc
    out = ""
    if (substr(st.s, st.pos, 1) != char(34)) _error(3498, "JSON: expected quote")
    st.pos = st.pos + 1
    while (st.pos <= st.n) {
        ch = substr(st.s, st.pos, 1)
        st.pos = st.pos + 1
        if (ch == char(34)) return(out)
        if (ch == "\") {
            esc = substr(st.s, st.pos, 1)
            st.pos = st.pos + 1
            if (esc == "n") out = out + char(10)
            else if (esc == "r") out = out + char(13)
            else if (esc == "t") out = out + char(9)
            else if (esc == "u") {
                st.pos = st.pos + 4
            }
            else out = out + esc
        }
        else {
            out = out + ch
        }
    }
    _error(3498, "JSON: unterminated string")
    return(out)
}

real scalar _pm_jnum(struct _pm_jstate scalar st)
{
    real scalar start
    string scalar ch, tok
    start = st.pos
    while (st.pos <= st.n) {
        ch = substr(st.s, st.pos, 1)
        if (strpos("-+0123456789.eE", ch) > 0) {
            st.pos = st.pos + 1
        }
        else {
            break
        }
    }
    tok = substr(st.s, start, st.pos - start)
    return(strtoreal(tok))
}

void _pm_jval(struct _pm_jstate scalar st, string scalar path)
{
    string scalar ch, key, child, s_val
    real scalar num_val, is_slope_arr
    real rowvector arr

    _pm_jws(st)
    if (st.pos > st.n) return
    ch = substr(st.s, st.pos, 1)

    if (ch == "{") {
        st.pos = st.pos + 1
        _pm_jws(st)
        if (st.pos <= st.n & substr(st.s, st.pos, 1) == "}") {
            st.pos = st.pos + 1
            return
        }
        while (st.pos <= st.n) {
            _pm_jws(st)
            key = _pm_jstr(st)
            _pm_jws(st)
            if (substr(st.s, st.pos, 1) != ":") _error(3498, "JSON: expected :")
            st.pos = st.pos + 1
            child = (path == "" ? key : path + "." + key)
            _pm_jval(st, child)
            _pm_jws(st)
            ch = substr(st.s, st.pos, 1)
            if (ch == "}") {
                st.pos = st.pos + 1
                return
            }
            if (ch != ",") _error(3498, "JSON: expected , or }")
            st.pos = st.pos + 1
        }
        return
    }

    if (ch == "[") {
        st.pos = st.pos + 1
        _pm_jws(st)
        if (st.pos <= st.n & substr(st.s, st.pos, 1) == "]") {
            st.pos = st.pos + 1
            return
        }
        is_slope_arr = (path == "linear_slopes" | path == "sfe.linear_slopes" | path == "sfe_parity.linear_slopes")
        arr = J(1, 0, .)
        while (st.pos <= st.n) {
            _pm_jws(st)
            if (is_slope_arr) {
                if (substr(st.s, st.pos, 4) == "null") {
                    st.pos = st.pos + 4
                    arr = (arr, .)
                }
                else {
                    arr = (arr, _pm_jnum(st))
                }
            }
            else {
                _pm_jval(st, "")
            }
            _pm_jws(st)
            ch = substr(st.s, st.pos, 1)
            if (ch == "]") {
                st.pos = st.pos + 1
                if (is_slope_arr & cols(arr) > 0) {
                    st.slopes = arr
                    st.has_slopes = 1
                }
                return
            }
            if (ch != ",") _error(3498, "JSON: expected , or ]")
            st.pos = st.pos + 1
        }
        return
    }

    if (ch == char(34)) {
        s_val = _pm_jstr(st)
        if (path != "") {
            st.tkeys = st.tkeys \ path
            st.tvals = st.tvals \ s_val
        }
        return
    }

    if (substr(st.s, st.pos, 4) == "true") {
        st.pos = st.pos + 4
        if (path != "") {
            st.skeys = st.skeys \ path
            st.svals = st.svals \ 1
        }
        return
    }
    if (substr(st.s, st.pos, 5) == "false") {
        st.pos = st.pos + 5
        if (path != "") {
            st.skeys = st.skeys \ path
            st.svals = st.svals \ 0
        }
        return
    }
    if (substr(st.s, st.pos, 4) == "null") {
        st.pos = st.pos + 4
        return
    }

    num_val = _pm_jnum(st)
    if (path != "" & !missing(num_val)) {
        st.skeys = st.skeys \ path
        st.svals = st.svals \ num_val
    }
}

string scalar _pm_map_scalar_name(string scalar subcmd, string scalar path)
{
    string scalar p

    if (path == "num_units") return("num_units")
    if (path == "num_firms") return("num_firms")
    if (path == "num_hours") return("num_hours")
    if (path == "threads") return("threads")
    if (path == "elapsed_ms") return("elapsed_ms")
    if (path == "io_ms") return("io_ms")
    if (path == "compute_ms") return("compute_ms")
    if (path == "component_ms.bbw") return("bbw_ms")
    if (path == "component_ms.pivotal") return("pivotal_ms")
    if (path == "component_ms.cournot") return("cournot_ms")
    if (path == "component_ms.sfe") return("sfe_ms")

    /* info fields */
    if (subcmd == "info") {
        if (path == "available_parallelism") return("available_parallelism")
        if (path == "bbw_default_price_cap") return("bbw_default_price_cap")
        if (path == "pivotal_rsi_warning_threshold") return("piv_rsi_warn_thresh")
        if (path == "sfe_rtol") return("sfe_rtol")
        if (path == "cournot_tolerance") return("cournot_tolerance")
        return("")
    }

    /* BBW fields (estimate: bbw.*, bbw: summary.*, parity: bbw_full_capacity.*) */
    p = ""
    if (substr(path, 1, 4) == "bbw.") p = substr(path, 5, .)
    else if (subcmd == "bbw" & substr(path, 1, 8) == "summary.") p = substr(path, 9, .)
    else if (subcmd == "parity" & substr(path, 1, 18) == "bbw_full_capacity.") p = substr(path, 19, .)
    if (p != "") {
        if (p == "num_hours") return("bbw_num_hours")
        if (p == "total_residual_energy_mwh") return("bbw_residual_mwh")
        if (p == "total_observed_expenditure") return("bbw_obs_exp")
        if (p == "total_production_cost") return("bbw_prod_cost")
        if (p == "total_inframarginal_rent") return("bbw_inframarginal_rent")
        if (p == "total_scarcity_rent") return("bbw_scarcity_rent")
        if (p == "total_oligopoly_rent") return("bbw_oligopoly_rent")
        if (p == "weighted_observed_price") return("bbw_obs_price")
        if (p == "weighted_competitive_price") return("bbw_comp_price")
        if (p == "weighted_lerner_index") return("bbw_lerner")
        if (p == "oligopoly_rent_mc_se") return("bbw_oligopoly_mc_se")
        if (p == "decomposition_residual") return("bbw_decomp_residual")
        if (p == "total_deadweight_loss") return("bbw_dwl")
        if (p == "inference.mean_hourly_oligopoly_rent") return("bbw_mean_hourly_rent")
        if (p == "inference.analytic_se_total_rent") return("bbw_rent_analytic_se")
        if (p == "inference.hac_bandwidth") return("bbw_hac_bw")
        if (p == "inference.hac_se_total_rent") return("bbw_rent_hac_se")
        if (p == "inference.num_clusters") return("bbw_num_clusters")
        if (p == "inference.cluster_df") return("bbw_cluster_df")
        if (p == "inference.cluster_se_total_rent") return("bbw_rent_cluster_se")
        if (p == "inference.lerner_analytic_se") return("bbw_lerner_analytic_se")
        if (p == "inference.lerner_hac_se") return("bbw_lerner_hac_se")
        if (p == "inference.lerner_cluster_se") return("bbw_lerner_cluster_se")
        if (p == "inference.hac_z_stat") return("bbw_hac_z")
        if (p == "inference.hac_p_value") return("bbw_hac_p")
        if (p == "inference.cluster_t_stat") return("bbw_cluster_t")
        if (p == "inference.cluster_p_value") return("bbw_cluster_p")
        if (p == "inference.sign_permutation_p_value") return("bbw_sign_perm_p")
        if (p == "bootstrap.replications") return("bbw_boot_reps")
        if (p == "bootstrap.block_hours") return("bbw_boot_block_hrs")
        if (p == "bootstrap.oligopoly_rent_se") return("bbw_boot_rent_se")
        if (p == "bootstrap.oligopoly_rent_ci_low") return("bbw_boot_rent_ci_lo")
        if (p == "bootstrap.oligopoly_rent_ci_high") return("bbw_boot_rent_ci_hi")
        if (p == "bootstrap.lerner_index_se") return("bbw_boot_lerner_se")
        if (p == "bootstrap.lerner_index_ci_low") return("bbw_boot_lerner_ci_lo")
        if (p == "bootstrap.lerner_index_ci_high") return("bbw_boot_lerner_ci_hi")
        if (p == "bootstrap.competitive_price_se") return("bbw_boot_pcomp_se")
        return("")
    }

    /* Pivotal fields (estimate: pivotal.*, pivotal: summary.*, parity: pivotal_full_capacity.*) */
    p = ""
    if (substr(path, 1, 8) == "pivotal.") p = substr(path, 9, .)
    else if (subcmd == "pivotal" & substr(path, 1, 8) == "summary.") p = substr(path, 9, .)
    else if (subcmd == "parity" & substr(path, 1, 22) == "pivotal_full_capacity.") p = substr(path, 23, .)
    if (p != "") {
        if (p == "total_hours") return("piv_total_hours")
        if (p == "positive_demand_hours") return("piv_pos_hours")
        if (p == "mean_market_rsi") return("piv_mean_rsi")
        if (p == "std_market_rsi") return("piv_std_rsi")
        if (p == "load_weighted_market_rsi") return("piv_lw_rsi")
        if (p == "min_market_rsi") return("piv_min_rsi")
        if (p == "market_rsi_quantiles.p05") return("piv_rsi_p05")
        if (p == "market_rsi_quantiles.p25") return("piv_rsi_p25")
        if (p == "market_rsi_quantiles.p50") return("piv_rsi_p50")
        if (p == "market_rsi_quantiles.p75") return("piv_rsi_p75")
        if (p == "market_rsi_quantiles.p95") return("piv_rsi_p95")
        if (p == "share_hours_rsi_below_1") return("piv_share_rsi_lt1")
        if (p == "share_hours_rsi_below_warning") return("piv_share_rsi_warn")
        if (p == "share_hours_net_rsi_below_1") return("piv_share_net_rsi_lt1")
        if (p == "share_hours_joint_k_pivotal") return("piv_share_joint_k")
        if (p == "capacity_hhi") return("piv_cap_hhi")
        if (p == "mean_net_capacity_hhi") return("piv_net_cap_hhi")
        if (p == "diagnostics.sheffrin_rsi_slope") return("piv_sheffrin_slope")
        if (p == "diagnostics.sheffrin_rsi_hc1_se") return("piv_sheffrin_hc1_se")
        if (p == "diagnostics.sheffrin_rsi_hac_se") return("piv_sheffrin_hac_se")
        if (p == "diagnostics.sheffrin_rsi_cluster_se") return("piv_sheffrin_cl_se")
        if (p == "diagnostics.sheffrin_rsi_hac_p_value") return("piv_sheffrin_hac_p")
        if (p == "diagnostics.sheffrin_r_squared") return("piv_sheffrin_r2")
        if (p == "diagnostics.mean_price_tight_hours") return("piv_p_tight")
        if (p == "diagnostics.mean_price_unconstrained_hours") return("piv_p_unconstrained")
        if (p == "diagnostics.tight_price_premium") return("piv_tight_premium")
        if (p == "diagnostics.welch_t_stat") return("piv_welch_t")
        if (p == "diagnostics.welch_p_value") return("piv_welch_p")
        if (p == "diagnostics.permutation_p_value") return("piv_perm_p")
        return("")
    }

    /* Cournot fields (estimate: cournot.*, cournot: solution.*, parity: cournot_single_node.*) */
    p = ""
    if (substr(path, 1, 8) == "cournot.") p = substr(path, 9, .)
    else if (subcmd == "cournot" & substr(path, 1, 9) == "solution.") p = substr(path, 10, .)
    else if (subcmd == "parity" & substr(path, 1, 20) == "cournot_single_node.") p = substr(path, 21, .)
    if (p != "") {
        if (p == "hub_price") return("crn_hub_price")
        if (p == "load_weighted_price") return("crn_lw_price")
        if (p == "total_quantity_mw") return("crn_total_q")
        if (p == "total_production_cost") return("crn_prod_cost")
        if (p == "total_consumer_surplus") return("crn_cs")
        if (p == "total_producer_surplus") return("crn_ps")
        if (p == "total_congestion_rent") return("crn_cong_rent")
        if (p == "total_welfare") return("crn_welfare")
        if (p == "output_hhi") return("crn_output_hhi")
        if (p == "weighted_lerner_index") return("crn_lerner")
        if (p == "kkt_residual") return("crn_kkt_residual")
        if (p == "iterations") return("crn_iterations")
        if (p == "converged") return("crn_converged")
        return("")
    }

    /* SFE fields */
    p = ""
    if (substr(path, 1, 4) == "sfe.") p = substr(path, 5, .)
    else if (subcmd == "sfe") p = path
    else if (subcmd == "parity" & substr(path, 1, 11) == "sfe_parity.") p = substr(path, 12, .)
    if (p != "") {
        if (p == "max_foc_residual" | p == "linear_max_foc_residual") return("sfe_lin_foc_res")
        if (p == "ode_max_foc_residual") return("sfe_ode_foc_res")
        if (p == "ode_accepted_steps") return("sfe_ode_steps")
        if (p == "is_monotone" | p == "ode_is_monotone") return("sfe_is_monotone")
        if (p == "grid_points") return("sfe_grid_points")
        if (p == "shock_400_clearing_price") return("sfe_shock400_p")
        if (p == "shock_400_total_quantity_mw") return("sfe_shock400_q")
        if (p == "shock_400_weighted_lerner") return("sfe_shock400_lerner")
        return("")
    }

    return("")
}

void _pm_parse_json_to_stata(
    string scalar json_path,
    string scalar subcmd,
    string scalar scalar_mat,
    string scalar slopes_mat
)
{
    string colvector lines, out_names
    real rowvector out_vals
    struct _pm_jstate scalar st
    real scalar i, k
    string scalar mapped, tk, tv
    string matrix stripe

    lines = cat(json_path)
    if (rows(lines) == 0) {
        st_local("pm_has_scalars", "0")
        return
    }

    st.s = invtokens(lines', " ")
    st.pos = 1
    st.n = strlen(st.s)
    st.skeys = J(0, 1, "")
    st.svals = J(0, 1, .)
    st.tkeys = J(0, 1, "")
    st.tvals = J(0, 1, "")
    st.slopes = J(1, 0, .)
    st.has_slopes = 0

    _pm_jval(st, "")

    out_names = J(0, 1, "")
    out_vals = J(1, 0, .)
    for (i = 1; i <= rows(st.skeys); i++) {
        mapped = _pm_map_scalar_name(subcmd, st.skeys[i])
        if (mapped != "" & !missing(st.svals[i])) {
            out_names = out_names \ mapped
            out_vals = (out_vals, st.svals[i])
        }
    }

    k = cols(out_vals)
    if (k > 0) {
        st_matrix(scalar_mat, out_vals)
        stripe = (J(k, 1, ""), out_names)
        st_matrixcolstripe(scalar_mat, stripe)
        st_local("pm_has_scalars", "1")
    }
    else {
        st_local("pm_has_scalars", "0")
    }

    if (st.has_slopes & cols(st.slopes) > 0) {
        st_matrix(slopes_mat, st.slopes)
        stripe = (J(cols(st.slopes), 1, ""), ("firm" :+ strofreal((1::cols(st.slopes)))))
        st_matrixcolstripe(slopes_mat, stripe)
        st_local("pm_has_slopes", "1")
    }
    else {
        st_local("pm_has_slopes", "0")
    }

    for (i = 1; i <= rows(st.tkeys); i++) {
        tk = st.tkeys[i]
        tv = st.tvals[i]
        if (tk == "version") st_local("pm_version", tv)
        else if (tk == "input_schema") st_local("pm_schema", tv)
        else if (tk == "hours_source") st_local("pm_hsrc", tv)
    }
}

end
