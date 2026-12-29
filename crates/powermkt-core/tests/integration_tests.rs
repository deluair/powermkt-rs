//! Comprehensive Stage 6 integration, analytical parity, finite-difference,
//! Monte Carlo, numerical invariance, and edge-case tests for `powermkt-core`.

use std::path::Path;

use powermkt_core::{
    axpy_unrolled_4, bfgs_minimize, bivariate_normal_cdf, brent_root, build_fleet_from_eia_csvs,
    chi2_cdf, chi2_inv_cdf, dot_unrolled_4, empirical_quantile_sorted, erf, f_cdf, f_inv_cdf,
    format_csv, ln_gamma, load_fleet_csv, load_market_hours_csv, log_sum_exp,
    newton_raphson_system, normal_cdf, normal_inv_cdf, parse_csv, regularized_incomplete_beta,
    regularized_lower_gamma, rk45_integrate, solve_lcp, solve_lp, student_t_cdf, student_t_inv_cdf,
    sum_sq_unrolled_4, sum_unrolled_4, two_sided_t_pvalue, two_sided_z_pvalue, BbwConfig,
    BbwEstimator, BfgsConfig, CapacityBasis, CholeskyFactorization, CompensatedSum,
    ConcentrationRegime, CournotConfig, CournotModel, CournotSolver, CournotSolverMethod,
    CsrMatrix, CsvOptions, DenseMatrix, EiaFleetBuildConfig, Firm, Fleet, FuelType, GeneratorUnit,
    JsonValue, LcpConfig, LcpMethod, LcpProblem, LpProblem, LuFactorization, MarketHour,
    NetworkNode, OlsFit, OutageMode, PivotalAnalyzer, PivotalConfig, PowermktError, PrimeMover,
    QrFactorization, Rk45Config, SfeBoundaryCondition, SfeConfig, SfeDemandSpec, SfeFirmSpec,
    SfeSolver, SplitMix64, StackTieConvention, SymmetricEigen, TrajectoryTermination,
    TransmissionLine, TransmissionNetwork, WelfordStats, Xoshiro256StarStar,
};

fn approx_eq(a: f64, b: f64, tol: f64) {
    assert!(
        (a - b).abs() <= tol,
        "assertion failed: |{a} - {b}| = {:.3e} > tol {tol:.3e}",
        (a - b).abs()
    );
}

#[allow(clippy::too_many_arguments)]
fn make_unit(
    id: &str,
    firm_id: usize,
    node_id: usize,
    cap: f64,
    c1: f64,
    c2: f64,
    efor: f64,
    must_take: bool,
) -> GeneratorUnit {
    GeneratorUnit {
        id: id.to_string(),
        firm_id,
        node_id,
        capacity_mw: cap,
        min_load_mw: 0.0,
        heat_rate_mmbtu_per_mwh: 1.0,
        fuel_price_per_mmbtu: c1,
        variable_om_per_mwh: 0.0,
        emission_rate_ton_per_mwh: 0.0,
        emission_price_per_ton: 0.0,
        marginal_cost_slope: c2,
        efor,
        is_must_take: must_take,
        fuel_type: if must_take {
            FuelType::Nuclear
        } else {
            FuelType::NaturalGas
        },
        prime_mover: PrimeMover::CombinedCycle,
    }
}

fn temp_test_file(tag: &str, name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "powermkt_int_{}_{}_{name}",
        std::process::id(),
        tag
    ))
}

// ============================================================================
// A. EXACT CLOSED-FORM ANALYTICAL SOLUTIONS (<= 1e-10)
// ============================================================================

#[test]
fn exact_bbw_merit_order_stack_step_tie_conventions() {
    let fleet = Fleet {
        firms: vec![
            Firm {
                id: 0,
                name: "FirmA".to_string(),
                is_strategic: true,
                forward_contract_mw: 0.0,
            },
            Firm {
                id: 1,
                name: "FirmB".to_string(),
                is_strategic: true,
                forward_contract_mw: 0.0,
            },
        ],
        units: vec![
            make_unit("u1", 0, 0, 100.0, 20.0, 0.0, 0.1, false),
            make_unit("u2", 0, 0, 100.0, 50.0, 0.0, 0.1, false),
            make_unit("u3", 1, 0, 100.0, 90.0, 0.0, 0.1, false),
        ],
    };
    // Exact boundary at Q = 100 MW (between u1=$20 and u2=$50), interior Q = 160 MW, scarcity Q = 330 MW
    let hours = vec![
        MarketHour::new(0, 100.0, 0.0, 0.0, 60.0),
        MarketHour::new(1, 160.0, 0.0, 0.0, 80.0),
        MarketHour::new(2, 330.0, 0.0, 0.0, 400.0),
    ];

    for (tie, expected_bdy_p) in [
        (StackTieConvention::LeftLimit, 20.0),
        (StackTieConvention::Midpoint, 35.0),
        (StackTieConvention::RightLimit, 50.0),
    ] {
        let res = BbwEstimator::new(BbwConfig {
            outage_mode: OutageMode::DeterministicFullCapacity,
            tie_convention: tie,
            default_price_cap: 1_000.0,
            ..BbwConfig::default()
        })
        .unwrap()
        .estimate(&fleet, &hours)
        .unwrap();

        approx_eq(res.hourly[0].competitive_price, expected_bdy_p, 1e-12);
        approx_eq(res.hourly[0].production_cost, 2_000.0, 1e-12);
        approx_eq(
            res.hourly[0].inframarginal_rent,
            expected_bdy_p * 100.0 - 2_000.0,
            1e-12,
        );
        approx_eq(
            res.hourly[0].oligopoly_rent,
            (60.0 - expected_bdy_p) * 100.0,
            1e-12,
        );

        // Interior Q=160 -> P_comp=50, PC=100*20 + 60*50 = 5000, IR=8000-5000=3000, DR=(80-50)*160=4800
        approx_eq(res.hourly[1].competitive_price, 50.0, 1e-12);
        approx_eq(res.hourly[1].production_cost, 5_000.0, 1e-12);
        approx_eq(res.hourly[1].inframarginal_rent, 3_000.0, 1e-12);
        approx_eq(res.hourly[1].oligopoly_rent, 4_800.0, 1e-12);

        // Scarcity Q=330 -> P_comp=1000, PC=100*(20+50+90)=16000, c_max=90, IR=90*330-16000=13700, SR=910*330=300300
        approx_eq(res.hourly[2].competitive_price, 1_000.0, 1e-12);
        approx_eq(res.hourly[2].production_cost, 16_000.0, 1e-12);
        approx_eq(res.hourly[2].inframarginal_rent, 13_700.0, 1e-12);
        approx_eq(res.hourly[2].scarcity_rent, 300_300.0, 1e-12);
        approx_eq(res.hourly[2].oligopoly_rent, -198_000.0, 1e-12);
        assert!(res.decomposition_residual < 1e-10);
    }
}

#[test]
fn exact_bbw_quadratic_marginal_cost_equal_lambda_dispatch() {
    // Three quadratic units:
    // u0: MC(q) = 20 + 0.2 q in [20, 40] (cap 100)
    // u1: MC(q) = 25 + 0.4 q in [25, 65] (cap 100)
    // u2: MC(q) = 30 + 0.2 q in [30, 50] (cap 100)
    // At lambda = 36: q0 = 80, q1 = 27.5, q2 = 30 => Q = 137.5 MW
    // Costs:
    // C0(80)   = 20*80 + 0.1*6400     = 2240.0
    // C1(27.5) = 25*27.5 + 0.2*756.25 = 838.75
    // C2(30)   = 30*30 + 0.1*900      = 990.0
    // Total PC = 4068.75; IR = 36*137.5 - 4068.75 = 881.25
    let fleet = Fleet {
        firms: vec![
            Firm {
                id: 0,
                name: "F0".to_string(),
                is_strategic: true,
                forward_contract_mw: 0.0,
            },
            Firm {
                id: 1,
                name: "F1".to_string(),
                is_strategic: true,
                forward_contract_mw: 0.0,
            },
        ],
        units: vec![
            make_unit("u0", 0, 0, 100.0, 20.0, 0.2, 0.0, false),
            make_unit("u1", 0, 0, 100.0, 25.0, 0.4, 0.0, false),
            make_unit("u2", 1, 0, 100.0, 30.0, 0.2, 0.0, false),
        ],
    };
    let hours = vec![MarketHour::new(0, 137.5, 0.0, 0.0, 60.0)];
    let est = BbwEstimator::new(BbwConfig {
        outage_mode: OutageMode::DeterministicFullCapacity,
        ..BbwConfig::default()
    })
    .unwrap();
    let res = est.estimate(&fleet, &hours).unwrap();

    approx_eq(res.hourly[0].competitive_price, 36.0, 1e-11);
    approx_eq(res.hourly[0].production_cost, 4_068.75, 1e-10);
    approx_eq(res.hourly[0].inframarginal_rent, 881.25, 1e-10);
    approx_eq(res.hourly[0].oligopoly_rent, 24.0 * 137.5, 1e-10);
    assert!(res.decomposition_residual < 1e-10);

    // Suboptimal observed dispatch: (50, 50, 37.5) => cost = 1250 + 1750 + 1265.625 = 4265.625
    let obs = vec![vec![50.0, 50.0, 37.5]];
    let ineff = est
        .estimate_productive_inefficiency(&fleet, &hours, &obs)
        .unwrap();
    approx_eq(ineff.total_actual_production_cost, 4_265.625, 1e-10);
    approx_eq(ineff.total_competitive_production_cost, 4_068.75, 1e-10);
    approx_eq(ineff.total_dispatch_inefficiency, 196.875, 1e-10);
}

#[test]
fn exact_bbw_elastic_demand_harberger_dwl() {
    let fleet = Fleet {
        firms: vec![Firm {
            id: 0,
            name: "Mono".to_string(),
            is_strategic: true,
            forward_contract_mw: 0.0,
        }],
        units: vec![
            make_unit("u1", 0, 0, 100.0, 20.0, 0.0, 0.0, false),
            make_unit("u2", 0, 0, 200.0, 40.0, 0.0, 0.0, false),
        ],
    };
    // Q_obs = 150, P_obs = 80, eps = -0.5 => Q_dem(40) = 150 * sqrt(2) = 212.132 in [100, 300]
    // So P* = 40, Q* = 150 * sqrt(2)
    // Gross utility = integral_{150}^{Q*} 80 * (q/150)^(-2) dq = 80 * 150 * (1 - 150/Q*)
    // Cost increase = 40 * (Q* - 150)
    let hours = vec![MarketHour::new(0, 150.0, 0.0, 0.0, 80.0)];
    let res = BbwEstimator::new(BbwConfig {
        outage_mode: OutageMode::DeterministicFullCapacity,
        demand_elasticity: Some(-0.5),
        ..BbwConfig::default()
    })
    .unwrap()
    .estimate(&fleet, &hours)
    .unwrap();

    let q_star = 150.0 * 2.0_f64.sqrt();
    let gross_u = 80.0 * 150.0 * (1.0 - 150.0 / q_star);
    let dwl = gross_u - 40.0 * (q_star - 150.0);
    approx_eq(
        res.hourly[0].elastic_competitive_price.unwrap(),
        40.0,
        1e-12,
    );
    approx_eq(
        res.hourly[0].elastic_competitive_quantity_mw.unwrap(),
        q_star,
        1e-11,
    );
    approx_eq(res.hourly[0].deadweight_loss.unwrap(), dwl, 1e-10);
}

#[test]
fn exact_pivotal_psi_rsi_tps_hhi_bms_lerner_closed_form() {
    // 4 strategic firms: 450, 250, 200, 100 MW (total = 1000 MW)
    // HHI = 10000*(0.2025 + 0.0625 + 0.04 + 0.01) = 3150 (HighlyConcentrated)
    // Firm 0 forward contract = 300 MW -> net cap = 150 MW
    let fleet = Fleet {
        firms: vec![
            Firm {
                id: 0,
                name: "F0".to_string(),
                is_strategic: true,
                forward_contract_mw: 300.0,
            },
            Firm {
                id: 1,
                name: "F1".to_string(),
                is_strategic: true,
                forward_contract_mw: 0.0,
            },
            Firm {
                id: 2,
                name: "F2".to_string(),
                is_strategic: true,
                forward_contract_mw: 0.0,
            },
            Firm {
                id: 3,
                name: "F3".to_string(),
                is_strategic: true,
                forward_contract_mw: 0.0,
            },
        ],
        units: vec![
            make_unit("u0", 0, 0, 450.0, 20.0, 0.0, 0.0, false),
            make_unit("u1", 1, 0, 250.0, 25.0, 0.0, 0.0, false),
            make_unit("u2", 2, 0, 200.0, 30.0, 0.0, 0.0, false),
            make_unit("u3", 3, 0, 100.0, 35.0, 0.0, 0.0, false),
        ],
    };
    let hours = vec![
        MarketHour::new(0, 600.0, 0.0, 0.0, 50.0), // F0 gross pivotal (550<600), net NOT pivotal (750>=600)
        MarketHour::new(1, 800.0, 0.0, 0.0, 90.0), // F0 & F1 gross pivotal; F1 net pivotal (750<800)
    ];

    let summary = PivotalAnalyzer::new(PivotalConfig {
        capacity_basis: CapacityBasis::FullCapacity,
        default_demand_elasticity: Some(-0.4),
        joint_pivotal_k: 3,
        ..PivotalConfig::default()
    })
    .unwrap()
    .analyze(&fleet, &hours)
    .unwrap();

    approx_eq(summary.capacity_hhi, 3_150.0, 1e-12);
    approx_eq(summary.hourly[0].market_rsi.unwrap(), 550.0 / 600.0, 1e-12);
    approx_eq(
        summary.hourly[0].market_rsi_net.unwrap(),
        750.0 / 600.0,
        1e-12,
    );
    approx_eq(summary.hourly[0].joint_k_rsi.unwrap(), 100.0 / 600.0, 1e-12);
    assert!(summary.hourly[0].is_any_firm_pivotal);
    assert!(!summary.hourly[0].is_any_firm_pivotal_net);
    assert!(summary.hourly[0].is_joint_k_pivotal);
    assert_eq!(summary.hourly[0].dominant_firm_id, Some(0));
    assert_eq!(
        summary.hourly[0].hhi_regime,
        ConcentrationRegime::HighlyConcentrated
    );

    // Theoretical Cournot Lerner = HHI_norm / |eps| = 0.315 / 0.4 = 0.7875
    approx_eq(
        summary.hourly[0].theoretical_cournot_lerner.unwrap(),
        0.7875,
        1e-12,
    );
    // BMS Lerner = (0.315 - 0.45 * (300/600)) / 0.4 = (0.315 - 0.225)/0.4 = 0.225
    approx_eq(
        summary.hourly[0].theoretical_bms_lerner.unwrap(),
        0.225,
        1e-12,
    );
    approx_eq(summary.share_hours_rsi_below_1, 1.0, 1e-12);
    approx_eq(summary.share_hours_net_rsi_below_1, 0.5, 1e-12);
}

#[test]
fn exact_sfe_linear_asymmetric_closed_form_and_rk45_parity() {
    let firms = vec![
        SfeFirmSpec {
            id: 0,
            name: "F1".to_string(),
            cost_intercept: 20.0,
            cost_slope: 0.02,
            capacity_mw: 100_000.0,
            forward_contract_mw: 0.0,
        },
        SfeFirmSpec {
            id: 1,
            name: "F2".to_string(),
            cost_intercept: 20.0,
            cost_slope: 0.05,
            capacity_mw: 100_000.0,
            forward_contract_mw: 0.0,
        },
        SfeFirmSpec {
            id: 2,
            name: "F3".to_string(),
            cost_intercept: 20.0,
            cost_slope: 0.10,
            capacity_mw: 100_000.0,
            forward_contract_mw: 0.0,
        },
    ];
    let demand = SfeDemandSpec {
        demand_intercept: 2_000.0,
        demand_slope: 8.0,
        fringe_slope: 0.0,
        fringe_intercept: 0.0,
        theta_min: 0.0,
        theta_max: 1_500.0,
    };

    let solver = SfeSolver::new(SfeConfig::default()).unwrap();
    let lin = solver
        .solve(
            &firms,
            &demand,
            &SfeBoundaryCondition::LinearAsymmetric {
                price_min: 30.0,
                price_max: 80.0,
                num_grid_points: 11,
            },
        )
        .unwrap();
    let betas = lin.linear_slopes.as_ref().unwrap();
    let sum_b: f64 = betas.iter().sum();
    for i in 0..3 {
        let rhs = (1.0 - firms[i].cost_slope * betas[i]) * (demand.demand_slope + sum_b - betas[i]);
        approx_eq(betas[i], rhs, 1e-13);
    }

    let q_init: Vec<f64> = betas.iter().map(|&b| b * 10.0).collect();
    let ode = solver
        .solve(
            &firms,
            &demand,
            &SfeBoundaryCondition::InitialValue {
                price_start: 30.0,
                price_end: 80.0,
                initial_quantities: q_init,
            },
        )
        .unwrap();
    assert_eq!(ode.termination, TrajectoryTermination::ReachedTargetPrice);
    assert!(ode.is_monotone);
    let last = ode.grid.last().unwrap();
    approx_eq(last.price, 80.0, 1e-12);
    for i in 0..3 {
        approx_eq(last.quantities[i], betas[i] * 60.0, 1e-10);
        approx_eq(last.slopes[i], betas[i], 1e-10);
    }

    // Market clearing at shock theta = 300
    let cleared = solver.clear_at_shock(&lin, &firms, &demand, 300.0).unwrap();
    let p_exact = (demand.demand_intercept + 300.0 + 20.0 * sum_b) / (demand.demand_slope + sum_b);
    approx_eq(cleared.clearing_price, p_exact, 1e-10);
    approx_eq(
        cleared.total_quantity_mw,
        demand.net_demand(p_exact, 300.0),
        1e-10,
    );
}

#[test]
fn exact_sfe_symmetric_green_newbery_cournot_max_trajectory() {
    let firms = vec![
        SfeFirmSpec {
            id: 0,
            name: "G1".to_string(),
            cost_intercept: 20.0,
            cost_slope: 0.02,
            capacity_mw: 1_000.0,
            forward_contract_mw: 50.0,
        },
        SfeFirmSpec {
            id: 1,
            name: "G2".to_string(),
            cost_intercept: 20.0,
            cost_slope: 0.02,
            capacity_mw: 1_000.0,
            forward_contract_mw: 50.0,
        },
    ];
    let demand = SfeDemandSpec {
        demand_intercept: 1_200.0,
        demand_slope: 10.0,
        fringe_slope: 2.0,
        fringe_intercept: 35.0,
        theta_min: 0.0,
        theta_max: 600.0,
    };
    let solver = SfeSolver::new(SfeConfig::default()).unwrap();
    let sol = solver
        .solve(
            &firms,
            &demand,
            &SfeBoundaryCondition::BackwardFromCournotMax { price_min: 30.0 },
        )
        .unwrap();
    assert!(sol.is_monotone);
    assert!(sol.max_foc_residual < 1e-9);
    // At the top Cournot peak, slopes must vanish to 0
    let top = sol.grid.last().unwrap();
    for &sl in &top.slopes {
        approx_eq(sl, 0.0, 1e-9);
    }
}

#[test]
fn exact_cournot_symmetric_oligopoly_and_bms_contracts() {
    // N = 3 symmetric constant-MC firms: a = 120, b = 0.5, c = 20, q_c = [20, 0, 0]
    // KKT: a - b*Q - b*(q_f - q_{c,f}) - c = 0
    // Sum: 3(a-c) - 4 b Q + b * sum(q_c) = 0 => Q* = (300 + 10) / 2 = 155 MW
    // P* = 120 - 0.5 * 155 = 42.5 $/MWh
    // q_0* = (P* - c)/b + q_c0 = 45 + 20 = 65 MW; q_1* = q_2* = 45 MW.
    let fleet = Fleet {
        firms: vec![
            Firm {
                id: 0,
                name: "F0".to_string(),
                is_strategic: true,
                forward_contract_mw: 20.0,
            },
            Firm {
                id: 1,
                name: "F1".to_string(),
                is_strategic: true,
                forward_contract_mw: 0.0,
            },
            Firm {
                id: 2,
                name: "F2".to_string(),
                is_strategic: true,
                forward_contract_mw: 0.0,
            },
        ],
        units: vec![
            make_unit("u0", 0, 0, 500.0, 20.0, 0.0, 0.0, false),
            make_unit("u1", 1, 0, 500.0, 20.0, 0.0, 0.0, false),
            make_unit("u2", 2, 0, 500.0, 20.0, 0.0, 0.0, false),
        ],
    };
    let net = TransmissionNetwork::single_node("Hub", 120.0, 0.5);

    for method in [
        CournotSolverMethod::LcpLemke,
        CournotSolverMethod::ProjectedGaussSeidel,
        CournotSolverMethod::IterativeBestResponse,
    ] {
        let sol = CournotSolver::new(CournotConfig {
            model: CournotModel::SingleNode,
            method,
            tolerance: 1e-11,
            max_iterations: 20_000,
            damping: 0.5,
            exogenous_fringe_mw: 0.0,
        })
        .unwrap()
        .solve(&fleet, &net)
        .unwrap();
        assert!(sol.converged);
        approx_eq(sol.hub_price, 42.5, 1e-10);
        approx_eq(sol.total_quantity_mw, 155.0, 1e-10);
        approx_eq(sol.unit_quantities_mw[0], 65.0, 1e-10);
        approx_eq(sol.unit_quantities_mw[1], 45.0, 1e-10);
        approx_eq(sol.unit_quantities_mw[2], 45.0, 1e-10);
    }
}

#[test]
fn exact_cournot_3bus_ptdf_poolco_bilateral_dcopf_theorems() {
    let net = TransmissionNetwork {
        nodes: vec![
            NetworkNode {
                id: 0,
                name: "West".to_string(),
                demand_intercept: 100.0,
                demand_slope: 0.5,
            },
            NetworkNode {
                id: 1,
                name: "East".to_string(),
                demand_intercept: 140.0,
                demand_slope: 0.5,
            },
            NetworkNode {
                id: 2,
                name: "North".to_string(),
                demand_intercept: 120.0,
                demand_slope: 0.5,
            },
        ],
        lines: vec![
            TransmissionLine {
                id: "L01".to_string(),
                from_node: 0,
                to_node: 1,
                reactance: 0.1,
                flow_limit_mw: 15.0,
            },
            TransmissionLine {
                id: "L12".to_string(),
                from_node: 1,
                to_node: 2,
                reactance: 0.1,
                flow_limit_mw: 50.0,
            },
            TransmissionLine {
                id: "L02".to_string(),
                from_node: 0,
                to_node: 2,
                reactance: 0.1,
                flow_limit_mw: 50.0,
            },
        ],
        slack_node: 0,
    };
    let ptdf = net.compute_ptdf().unwrap();
    approx_eq(ptdf.get(0, 1).unwrap(), -2.0 / 3.0, 1e-13);
    approx_eq(ptdf.get(1, 1).unwrap(), 1.0 / 3.0, 1e-13);
    approx_eq(ptdf.get(2, 1).unwrap(), -1.0 / 3.0, 1e-13);

    let fleet = Fleet {
        firms: vec![
            Firm {
                id: 0,
                name: "WestG".to_string(),
                is_strategic: true,
                forward_contract_mw: 0.0,
            },
            Firm {
                id: 1,
                name: "EastG".to_string(),
                is_strategic: true,
                forward_contract_mw: 0.0,
            },
        ],
        units: vec![
            make_unit("w1", 0, 0, 200.0, 15.0, 0.05, 0.0, false),
            make_unit("e1", 1, 1, 200.0, 35.0, 0.05, 0.0, false),
            make_unit("n1", 1, 2, 150.0, 30.0, 0.05, 0.0, false),
        ],
    };

    let poolco = CournotSolver::new(CournotConfig {
        model: CournotModel::PoolcoArbitrage,
        ..CournotConfig::default()
    })
    .unwrap()
    .solve(&fleet, &net)
    .unwrap();
    let dcopf = CournotSolver::new(CournotConfig {
        model: CournotModel::CompetitiveDcOpf,
        ..CournotConfig::default()
    })
    .unwrap()
    .solve(&fleet, &net)
    .unwrap();
    let bilateral = CournotSolver::new(CournotConfig {
        model: CournotModel::BilateralNoArbitrage,
        ..CournotConfig::default()
    })
    .unwrap()
    .solve(&fleet, &net)
    .unwrap();

    assert!(dcopf.total_welfare > poolco.total_welfare);
    assert!(dcopf.load_weighted_price < poolco.load_weighted_price);
    assert!(poolco.weighted_lerner_index > dcopf.weighted_lerner_index);
    for (i, u) in fleet.units.iter().enumerate() {
        let p_n = dcopf.nodes[u.node_id].price;
        let mc_i = u.marginal_cost_at(dcopf.unit_quantities_mw[i]);
        approx_eq(p_n - mc_i - dcopf.unit_capacity_duals[i], 0.0, 1e-10);
    }
    for sol in [&poolco, &dcopf, &bilateral] {
        assert!(sol.converged && sol.kkt_residual < 1e-10);
        let sum_inj: f64 = sol.nodes.iter().map(|n| n.net_injection_mw).sum();
        approx_eq(sum_inj, 0.0, 1e-10);
    }
}

#[test]
fn exact_linalg_factorizations_lp_lcp_ols_special_functions() {
    // 1. Linear algebra decompositions
    let a = DenseMatrix::from_row_major(3, 3, vec![5.0, 1.0, 0.5, 1.0, 4.0, 1.0, 0.5, 1.0, 3.0])
        .unwrap();
    let b = [6.5, 6.0, 4.5]; // exact x = [1, 1, 1]
    let lu = LuFactorization::factorize(&a).unwrap();
    let chol = CholeskyFactorization::factorize(&a).unwrap();
    let qr = QrFactorization::factorize(&a).unwrap();
    let eig = SymmetricEigen::compute(&a, 100, 1e-14).unwrap();
    let inv = chol.inverse().unwrap();
    let prod = a.mat_mul(&inv).unwrap();
    for i in 0..3 {
        approx_eq(lu.solve(&b).unwrap()[i], 1.0, 1e-13);
        approx_eq(chol.solve(&b).unwrap()[i], 1.0, 1e-13);
        approx_eq(qr.solve_least_squares(&b).unwrap()[i], 1.0, 1e-13);
        for j in 0..3 {
            let expected = if i == j { 1.0 } else { 0.0 };
            approx_eq(prod.get(i, j).unwrap(), expected, 1e-12);
        }
    }
    approx_eq(eig.eigenvalues.iter().sum(), 12.0, 1e-12);
    approx_eq(chol.log_determinant(), lu.determinant().ln(), 1e-12);

    // 2. CSR matvec, CompensatedSum & SIMD vector primitives
    let mut csum = CompensatedSum::new();
    csum.add(1.0);
    csum.add(1e100);
    csum.add(1.0);
    csum.add(-1e100);
    approx_eq(csum.total(), 2.0, 1e-14);

    let csr = CsrMatrix::from_triplets(2, 2, &[(0, 0, 2.0), (0, 1, 3.0), (1, 1, 4.0)]).unwrap();
    let out = csr.mat_vec(&[10.0, 5.0]).unwrap();
    approx_eq(out[0], 35.0, 1e-13);
    approx_eq(out[1], 20.0, 1e-13);
    approx_eq(
        dot_unrolled_4(&[1.0, 2.0, 3.0, 4.0, 5.0], &[2.0; 5]),
        30.0,
        1e-14,
    );
    approx_eq(sum_unrolled_4(&[1.0, 2.0, 3.0, 4.0, 5.0]), 15.0, 1e-14);
    approx_eq(sum_sq_unrolled_4(&[1.0, 2.0, 3.0, 4.0, 5.0]), 55.0, 1e-14);
    let mut y = [1.0, 2.0, 3.0, 4.0, 5.0];
    axpy_unrolled_4(&mut y, 2.0, &[1.0; 5]);
    approx_eq(y[4], 7.0, 1e-14);

    // 3. LP, LCP, Brent, RK45
    let lp = LpProblem {
        c: vec![-2.0, -5.0],
        a_ub: DenseMatrix::from_row_major(2, 2, vec![1.0, 2.0, 3.0, 1.0]).unwrap(),
        b_ub: vec![8.0, 9.0],
        a_eq: DenseMatrix::zeros(0, 2),
        b_eq: vec![],
        lower_bounds: vec![0.0, 0.0],
        upper_bounds: vec![f64::INFINITY, f64::INFINITY],
    };
    let lp_sol = solve_lp(&lp).unwrap();
    approx_eq(lp_sol.x[0], 0.0, 1e-12);
    approx_eq(lp_sol.x[1], 4.0, 1e-12);
    approx_eq(lp_sol.objective, -20.0, 1e-12);

    let lcp = LcpProblem {
        m: DenseMatrix::from_row_major(2, 2, vec![3.0, 1.0, 1.0, 2.0]).unwrap(),
        q: vec![-7.0, -5.0],
    };
    let lcp_sol = solve_lcp(&lcp, &LcpConfig::default()).unwrap();
    let lcp_pgs = solve_lcp(
        &lcp,
        &LcpConfig {
            method: LcpMethod::ProjectedGaussSeidel,
            tolerance: 1e-12,
            ..LcpConfig::default()
        },
    )
    .unwrap();
    approx_eq(lcp_sol.z[0], 1.8, 1e-12);
    approx_eq(lcp_sol.z[1], 1.6, 1e-12);
    approx_eq(lcp_pgs.z[0], 1.8, 1e-11);
    approx_eq(lcp_pgs.z[1], 1.6, 1e-11);

    let root = brent_root(|x| x * x - 2.0, 0.0, 2.0, 1e-14, 100).unwrap();
    approx_eq(root, 2.0_f64.sqrt(), 1e-13);

    let rk = rk45_integrate(
        |_t, v| Ok(vec![-v[0]]),
        0.0,
        1.0,
        &[1.0],
        &Rk45Config::default(),
    )
    .unwrap();
    approx_eq(rk.steps.last().unwrap().y[0], (-1.0_f64).exp(), 1e-10);

    // 4. Special functions & bivariate normal Sheppard identity
    approx_eq(erf(0.0), 0.0, 1e-14);
    approx_eq(ln_gamma(6.0).unwrap().exp(), 120.0, 1e-11);
    approx_eq(
        regularized_lower_gamma(1.0, 1.0).unwrap(),
        1.0 - (-1.0_f64).exp(),
        1e-12,
    );
    approx_eq(
        regularized_incomplete_beta(0.5, 2.0, 2.0).unwrap(),
        0.5,
        1e-12,
    );
    approx_eq(normal_inv_cdf(normal_cdf(1.5)).unwrap(), 1.5, 1e-12);
    approx_eq(two_sided_z_pvalue(1.959_963_984_540_054), 0.05, 1e-12);
    approx_eq(
        student_t_cdf(student_t_inv_cdf(0.975, 15.0).unwrap(), 15.0).unwrap(),
        0.975,
        1e-11,
    );
    approx_eq(
        two_sided_t_pvalue(student_t_inv_cdf(0.975, 15.0).unwrap(), 15.0).unwrap(),
        0.05,
        1e-11,
    );
    approx_eq(
        chi2_cdf(chi2_inv_cdf(0.95, 4.0).unwrap(), 4.0).unwrap(),
        0.95,
        1e-11,
    );
    approx_eq(
        f_cdf(f_inv_cdf(0.95, 3.0, 12.0).unwrap(), 3.0, 12.0).unwrap(),
        0.95,
        1e-11,
    );
    approx_eq(
        bivariate_normal_cdf(0.0, 0.0, 0.5).unwrap(),
        0.25 + 0.5_f64.asin() / std::f64::consts::TAU,
        1e-12,
    );
    approx_eq(
        empirical_quantile_sorted(&[10.0, 20.0, 30.0, 40.0, 50.0], 0.5).unwrap(),
        30.0,
        1e-14,
    );
}

// ============================================================================
// B. FINITE-DIFFERENCE VERIFICATION OF GRADIENTS / JACOBIANS / HESSIANS
// ============================================================================

#[test]
fn finite_diff_cournot_nash_profit_gradient_and_concavity_hessian() {
    // 2 firms: Firm 0 has two units (cap-constrained u0 at K=30, interior u1 at K=200);
    // Firm 1 has interior u2 (K=200) + forward contract q_c = 15.
    let fleet = Fleet {
        firms: vec![
            Firm {
                id: 0,
                name: "Firm0".to_string(),
                is_strategic: true,
                forward_contract_mw: 0.0,
            },
            Firm {
                id: 1,
                name: "Firm1".to_string(),
                is_strategic: true,
                forward_contract_mw: 15.0,
            },
        ],
        units: vec![
            make_unit("u0", 0, 0, 30.0, 10.0, 0.05, 0.0, false),
            make_unit("u1", 0, 0, 200.0, 25.0, 0.04, 0.0, false),
            make_unit("u2", 1, 0, 200.0, 20.0, 0.06, 0.0, false),
        ],
    };
    let a = 120.0;
    let b = 0.4;
    let net = TransmissionNetwork::single_node("Hub", a, b);

    let sol = CournotSolver::new(CournotConfig {
        model: CournotModel::SingleNode,
        method: CournotSolverMethod::LcpLemke,
        tolerance: 1e-12,
        ..CournotConfig::default()
    })
    .unwrap()
    .solve(&fleet, &net)
    .unwrap();
    assert!(sol.converged);

    // Firm f profit net of forward contract: Pi_f(q) = P(Q) * (Q_f - q_{c,f}) - sum_{i in U_f} C_i(q_i)
    let firm_profit = |q: &[f64], firm_id: usize| -> f64 {
        let q_tot: f64 = q.iter().sum();
        let p = a - b * q_tot;
        let q_f: f64 = fleet
            .units
            .iter()
            .enumerate()
            .filter(|(_, u)| u.firm_id == firm_id)
            .map(|(i, _)| q[i])
            .sum();
        let cost_f: f64 = fleet
            .units
            .iter()
            .enumerate()
            .filter(|(_, u)| u.firm_id == firm_id)
            .map(|(i, u)| u.total_cost(q[i]))
            .sum();
        p * (q_f - fleet.firms[firm_id].forward_contract_mw) - cost_f
    };

    let h_grad = 1e-4;
    let h_hess = 1e-2;
    let q_star = &sol.unit_quantities_mw;
    for (i, u) in fleet.units.iter().enumerate() {
        let mut qp = q_star.clone();
        let mut qm = q_star.clone();
        qp[i] += h_grad;
        qm[i] -= h_grad;
        let fd_grad = (firm_profit(&qp, u.firm_id) - firm_profit(&qm, u.firm_id)) / (2.0 * h_grad);
        // KKT condition: dPi_f / dq_i == lambda_i (0 for interior, >=0 for cap-bound)
        approx_eq(fd_grad, sol.unit_capacity_duals[i], 1e-8);

        let mut qhp = q_star.clone();
        let mut qhm = q_star.clone();
        qhp[i] += h_hess;
        qhm[i] -= h_hess;
        let f_p = firm_profit(&qhp, u.firm_id);
        let f_0 = firm_profit(q_star, u.firm_id);
        let f_m = firm_profit(&qhm, u.firm_id);
        // Second derivative d^2 Pi_f / dq_i^2 == -2*b - c_{2,i} < 0 (strictly concave)
        let fd_hess_diag = (f_p - 2.0 * f_0 + f_m) / (h_hess * h_hess);
        let exact_hess_diag = -2.0 * b - u.marginal_cost_slope;
        approx_eq(fd_hess_diag, exact_hess_diag, 1e-7);
    }
}

#[test]
fn finite_diff_cournot_poolco_nodal_welfare_and_congestion_kkt_gradient() {
    let net = TransmissionNetwork {
        nodes: vec![
            NetworkNode {
                id: 0,
                name: "N0".to_string(),
                demand_intercept: 100.0,
                demand_slope: 0.5,
            },
            NetworkNode {
                id: 1,
                name: "N1".to_string(),
                demand_intercept: 140.0,
                demand_slope: 0.5,
            },
        ],
        lines: vec![TransmissionLine {
            id: "L01".to_string(),
            from_node: 0,
            to_node: 1,
            reactance: 0.1,
            flow_limit_mw: 20.0,
        }],
        slack_node: 0,
    };
    let fleet = Fleet {
        firms: vec![
            Firm {
                id: 0,
                name: "F0".to_string(),
                is_strategic: true,
                forward_contract_mw: 0.0,
            },
            Firm {
                id: 1,
                name: "F1".to_string(),
                is_strategic: true,
                forward_contract_mw: 0.0,
            },
        ],
        units: vec![
            make_unit("u0", 0, 0, 150.0, 15.0, 0.05, 0.0, false),
            make_unit("u1", 1, 1, 150.0, 40.0, 0.05, 0.0, false),
        ],
    };

    let dcopf = CournotSolver::new(CournotConfig {
        model: CournotModel::CompetitiveDcOpf,
        ..CournotConfig::default()
    })
    .unwrap()
    .solve(&fleet, &net)
    .unwrap();
    assert!(dcopf.converged);

    // Check nodal inverse demand equals -d(CS_n)/d(D_n) via finite difference
    let h = 1e-4;
    for (n_idx, nr) in dcopf.nodes.iter().enumerate() {
        let a = net.nodes[n_idx].demand_intercept;
        let b = net.nodes[n_idx].demand_slope;
        let cs = |d: f64| 0.5 * b * d * d;
        // Gross utility U_n(D) = a*D - 0.5*b*D^2 => dU_n/dD = P_n
        let u_fn = |d: f64| a * d - cs(d);
        let fd_p = (u_fn(nr.demand_mw + h) - u_fn(nr.demand_mw - h)) / (2.0 * h);
        approx_eq(fd_p, nr.price, 1e-8);
    }

    // Check Competitive DC-OPF stationarity: P_{n(i)} - MC_i(q_i) - lambda_i == 0
    for (i, u) in fleet.units.iter().enumerate() {
        let p_node = dcopf.nodes[u.node_id].price;
        let mc = u.marginal_cost_at(dcopf.unit_quantities_mw[i]);
        let lam = dcopf.unit_capacity_duals[i];
        approx_eq(p_node - mc - lam, 0.0, 1e-10);
    }
}

#[test]
fn finite_diff_sfe_ode_slope_and_foc_derivative_verification() {
    let firms = vec![
        SfeFirmSpec {
            id: 0,
            name: "S1".to_string(),
            cost_intercept: 20.0,
            cost_slope: 0.02,
            capacity_mw: 100_000.0,
            forward_contract_mw: 0.0,
        },
        SfeFirmSpec {
            id: 1,
            name: "S2".to_string(),
            cost_intercept: 20.0,
            cost_slope: 0.06,
            capacity_mw: 100_000.0,
            forward_contract_mw: 0.0,
        },
    ];
    let demand = SfeDemandSpec {
        demand_intercept: 1_500.0,
        demand_slope: 10.0,
        fringe_slope: 0.0,
        fringe_intercept: 0.0,
        theta_min: 0.0,
        theta_max: 800.0,
    };
    let solver = SfeSolver::new(SfeConfig::default()).unwrap();

    // Start off the linear equilibrium (where both firms stay strictly positive across [35, 60])
    // to induce a genuinely nonlinear SFE trajectory under forward RK45(4) integration
    let init_q = vec![220.0, 125.0];
    let sol_center = solver
        .solve(
            &firms,
            &demand,
            &SfeBoundaryCondition::InitialValue {
                price_start: 35.0,
                price_end: 60.0,
                initial_quantities: init_q.clone(),
            },
        )
        .unwrap();
    assert_eq!(
        sol_center.termination,
        TrajectoryTermination::ReachedTargetPrice
    );

    // Evaluate finite difference dS_i / dp at interior p = 50.0 by integrating from p_start=35 to 50 +/- h
    let h = 1e-5;
    let s_50 = solver
        .solve(
            &firms,
            &demand,
            &SfeBoundaryCondition::InitialValue {
                price_start: 35.0,
                price_end: 50.0,
                initial_quantities: init_q.clone(),
            },
        )
        .unwrap();
    let s_plus = solver
        .solve(
            &firms,
            &demand,
            &SfeBoundaryCondition::InitialValue {
                price_start: 35.0,
                price_end: 50.0 + h,
                initial_quantities: init_q.clone(),
            },
        )
        .unwrap();
    let s_minus = solver
        .solve(
            &firms,
            &demand,
            &SfeBoundaryCondition::InitialValue {
                price_start: 35.0,
                price_end: 50.0 - h,
                initial_quantities: init_q,
            },
        )
        .unwrap();

    let gp_0 = s_50.grid.last().unwrap();
    let gp_p = s_plus.grid.last().unwrap();
    let gp_m = s_minus.grid.last().unwrap();
    approx_eq(gp_0.price, 50.0, 1e-12);

    let mut fd_slopes = [0.0; 2];
    for i in 0..2 {
        fd_slopes[i] = (gp_p.quantities[i] - gp_m.quantities[i]) / (2.0 * h);
        approx_eq(fd_slopes[i], gp_0.slopes[i], 1e-6);
    }

    // Verify Klemperer-Meyer FOC using finite-difference slopes
    for i in 0..2 {
        let rival = fd_slopes[1 - i];
        let lhs = gp_0.quantities[i];
        let rhs = (gp_0.price - firms[i].marginal_cost(gp_0.quantities[i]))
            * (demand.demand_slope + rival);
        approx_eq(lhs, rhs, 1e-6);
    }
}

#[test]
fn finite_diff_newton_raphson_and_bfgs_optimization_gradients() {
    // Logistic binary-choice MLE negative log-likelihood: f(beta) = sum_i [log(1 + exp(x_i^T beta)) - y_i (x_i^T beta)]
    let x_vals = [-2.0, -1.0, -0.5, 0.2, 0.8, 1.5, 2.0, 2.5];
    let y_vals = [0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0];

    let nll = |beta: &[f64]| -> f64 {
        let mut s = 0.0;
        for (&x, &y) in x_vals.iter().zip(&y_vals) {
            let eta = beta[0] + beta[1] * x;
            s += log_sum_exp(&[0.0, eta]).unwrap() - y * eta;
        }
        s
    };
    let grad = |beta: &[f64]| -> Vec<f64> {
        let mut g0 = 0.0;
        let mut g1 = 0.0;
        for (&x, &y) in x_vals.iter().zip(&y_vals) {
            let eta = beta[0] + beta[1] * x;
            let p = 1.0 / (1.0 + (-eta).exp());
            let r = p - y;
            g0 += r;
            g1 += r * x;
        }
        vec![g0, g1]
    };
    let hess = |beta: &[f64]| -> DenseMatrix {
        let mut h00 = 0.0;
        let mut h01 = 0.0;
        let mut h11 = 0.0;
        for &x in &x_vals {
            let eta = beta[0] + beta[1] * x;
            let p = 1.0 / (1.0 + (-eta).exp());
            let w = p * (1.0 - p);
            h00 += w;
            h01 += w * x;
            h11 += w * x * x;
        }
        DenseMatrix::from_row_major(2, 2, vec![h00, h01, h01, h11]).unwrap()
    };

    // 1. Check analytical gradient & Jacobian/Hessian against central finite differences at test point
    let pt = [0.3, 1.2];
    let g_ana = grad(&pt);
    let h_ana = hess(&pt);
    let eps = 1e-6;
    for j in 0..2 {
        let mut pp = pt;
        let mut pm = pt;
        pp[j] += eps;
        pm[j] -= eps;
        let fd_g = (nll(&pp) - nll(&pm)) / (2.0 * eps);
        approx_eq(g_ana[j], fd_g, 1e-8);

        let gp = grad(&pp);
        let gm = grad(&pm);
        for i in 0..2 {
            let fd_h = (gp[i] - gm[i]) / (2.0 * eps);
            approx_eq(h_ana.get(i, j).unwrap(), fd_h, 1e-8);
        }
    }

    // 2. BFGS solution matches Newton-Raphson score equation grad == 0 to 1e-10
    let bfgs_sol = bfgs_minimize(
        |b| Ok((nll(b), grad(b))),
        &[0.0, 0.0],
        &BfgsConfig {
            grad_tolerance: 1e-12,
            max_iterations: 200,
            armijo_c1: 1e-4,
        },
    )
    .unwrap();
    let nr_sol =
        newton_raphson_system(|b| Ok(grad(b)), |b| Ok(hess(b)), &[0.0, 0.0], 1e-12, 50).unwrap();

    assert!(bfgs_sol.converged);
    approx_eq(bfgs_sol.x[0], nr_sol[0], 1e-9);
    approx_eq(bfgs_sol.x[1], nr_sol[1], 1e-9);
}

#[test]
fn finite_diff_bbw_productive_cost_and_elastic_dwl_derivatives() {
    let u = make_unit("q1", 0, 0, 200.0, 22.5, 0.14, 0.0, false);
    let h = 1e-4;
    for &q in &[10.0, 75.0, 150.0] {
        let fd_mc = (u.total_cost(q + h) - u.total_cost(q - h)) / (2.0 * h);
        approx_eq(fd_mc, u.marginal_cost_at(q), 1e-8);
    }

    // Verify finite-difference derivative of elastic DWL w.r.t. observed price perturbation
    let fleet = Fleet {
        firms: vec![Firm {
            id: 0,
            name: "F0".to_string(),
            is_strategic: true,
            forward_contract_mw: 0.0,
        }],
        units: vec![make_unit("u0", 0, 0, 500.0, 30.0, 0.0, 0.0, false)],
    };
    let est = BbwEstimator::new(BbwConfig {
        outage_mode: OutageMode::DeterministicFullCapacity,
        demand_elasticity: Some(-0.5),
        ..BbwConfig::default()
    })
    .unwrap();
    let dwl_at = |p_obs: f64| -> f64 {
        est.estimate(&fleet, &[MarketHour::new(0, 100.0, 0.0, 0.0, p_obs)])
            .unwrap()
            .hourly[0]
            .deadweight_loss
            .unwrap()
    };
    // DWL(P_obs) = integral_{Q_obs}^{Q*(P_obs)} (P_inv(q) - c) dq, with Q* = 100*(30/P_obs)^(-0.5)
    // d(DWL)/d(P_obs): by envelope theorem at Q*(P_obs), P_inv(Q*) = c = 30 cancels Q* derivative,
    // leaving integral_{100}^{Q*} (q/100)^(1/eps) dq = 100*(1 - 100/Q*) = 100*(1 - sqrt(30/P_obs))!
    let p_obs = 60.0;
    let fd_dwl_deriv = (dwl_at(p_obs + h) - dwl_at(p_obs - h)) / (2.0 * h);
    let exact_deriv = 100.0 * (1.0 - (30.0 / p_obs).sqrt());
    approx_eq(fd_dwl_deriv, exact_deriv, 1e-7);
}

// ============================================================================
// C. MONTE CARLO UNBIASEDNESS & CONFIDENCE-INTERVAL COVERAGE
// ============================================================================

#[test]
fn monte_carlo_bbw_outage_expectation_unbiasedness_and_mc_se() {
    // 4-unit fleet, each 100 MW, EFOR = 0.20, costs [20, 40, 60, 80].
    // Residual demand Q = 250 MW, price cap = 1000.
    // Exact binomial outage distribution (n=4, p_avail=0.8):
    // - k = 4 avail (prob 0.8^4 = 0.4096): P_comp = 60
    // - k = 3 avail (prob 4*0.8^3*0.2 = 0.4096): 300 MW avail >= 250 -> conditional on which 1 unit out:
    //   each unit out w.p. 1/4: if u0/u1/u2 out -> 3rd unit is u3 ($80); if u3 out -> 3rd unit is u2 ($60).
    //   So E[P | k=3] = 0.75*80 + 0.25*60 = 75.0
    // - k <= 2 avail (prob 1 - 0.8192 = 0.1808): <= 200 MW < 250 -> shortage P_comp = 1000.
    // Exact E[P_comp] = 0.4096*60 + 0.4096*75 + 0.1808*1000 = 24.576 + 30.720 + 180.800 = 236.096 $/MWh!
    let fleet = Fleet {
        firms: vec![Firm {
            id: 0,
            name: "F0".to_string(),
            is_strategic: true,
            forward_contract_mw: 0.0,
        }],
        units: vec![
            make_unit("u0", 0, 0, 100.0, 20.0, 0.0, 0.2, false),
            make_unit("u1", 0, 0, 100.0, 40.0, 0.0, 0.2, false),
            make_unit("u2", 0, 0, 100.0, 60.0, 0.0, 0.2, false),
            make_unit("u3", 0, 0, 100.0, 80.0, 0.0, 0.2, false),
        ],
    };
    let hours = vec![MarketHour::new(0, 250.0, 0.0, 0.0, 300.0)];
    let exact_p = 236.096;

    let res_small = BbwEstimator::new(BbwConfig {
        outage_mode: OutageMode::MonteCarloOutages {
            num_draws: 400,
            seed: 42,
        },
        ..BbwConfig::default()
    })
    .unwrap()
    .estimate(&fleet, &hours)
    .unwrap();

    let res_large = BbwEstimator::new(BbwConfig {
        outage_mode: OutageMode::MonteCarloOutages {
            num_draws: 10_000,
            seed: 42,
        },
        ..BbwConfig::default()
    })
    .unwrap()
    .estimate(&fleet, &hours)
    .unwrap();

    let mc_se_large = res_large.hourly[0].competitive_price_mc_se;
    assert!((res_large.hourly[0].competitive_price - exact_p).abs() < 3.0 * mc_se_large);
    // MC standard error scales as ~1/sqrt(S): ratio for 10,000 vs 400 is ~0.2
    let se_ratio = mc_se_large / res_small.hourly[0].competitive_price_mc_se;
    assert!(se_ratio > 0.12 && se_ratio < 0.30, "se_ratio={se_ratio}");
}

#[test]
fn monte_carlo_bbw_block_bootstrap_ci_coverage_on_synthetic_dgp() {
    // DGP: 96 hours, constant Q = 150 MW, deterministic stack P_comp = 40.0.
    // Observed price P_t^obs = 60.0 + u_t where u_t is i.i.d. N(0, 8^2) => true hourly markup = 20*150 = 3000,
    // true total oligopoly rent = 96 * 3000 = 288,000.
    let fleet = Fleet {
        firms: vec![Firm {
            id: 0,
            name: "F0".to_string(),
            is_strategic: true,
            forward_contract_mw: 0.0,
        }],
        units: vec![
            make_unit("u0", 0, 0, 100.0, 20.0, 0.0, 0.0, false),
            make_unit("u1", 0, 0, 100.0, 40.0, 0.0, 0.0, false),
        ],
    };
    let true_total_rent = 96.0 * (60.0 - 40.0) * 150.0;

    let mut rng = Xoshiro256StarStar::from_seed(2026);
    let trials = 60usize;
    let mut covered = 0usize;
    let mut est_rents = Vec::with_capacity(trials);

    for t in 0..trials {
        let hours: Vec<MarketHour> = (0..96)
            .map(|h| {
                let p_obs = 60.0 + 8.0 * rng.standard_normal();
                MarketHour::new(h, 150.0, 0.0, 0.0, p_obs)
            })
            .collect();
        let res = BbwEstimator::new(BbwConfig {
            outage_mode: OutageMode::DeterministicFullCapacity,
            bootstrap_replications: 150,
            bootstrap_block_hours: 8,
            bootstrap_seed: 1000 + (t as u64),
            confidence_level: 0.95,
            num_threads: 2,
            ..BbwConfig::default()
        })
        .unwrap()
        .estimate(&fleet, &hours)
        .unwrap();

        est_rents.push(res.total_oligopoly_rent);
        let bs = res.bootstrap.as_ref().unwrap();
        if bs.oligopoly_rent_ci_low <= true_total_rent
            && true_total_rent <= bs.oligopoly_rent_ci_high
        {
            covered += 1;
        }
    }

    let mean_rent = est_rents.iter().sum::<f64>() / (trials as f64);
    let se_mean = {
        let mut ws = WelfordStats::new();
        for &r in &est_rents {
            ws.push(r);
        }
        ws.std_dev_sample().unwrap() / (trials as f64).sqrt()
    };
    // Unbiasedness within 3 Monte Carlo SEs
    assert!(
        (mean_rent - true_total_rent).abs() < 3.0 * se_mean,
        "mean={mean_rent}, true={true_total_rent}, se={se_mean}"
    );
    let coverage = (covered as f64) / (trials as f64);
    assert!(
        (0.82..=1.0).contains(&coverage),
        "bootstrap CI coverage {coverage:.3} out of expected range"
    );
}

#[test]
fn monte_carlo_ols_unbiasedness_and_hc1_ci_coverage() {
    // Heteroskedastic linear DGP: y_i = 1.5 + 2.5 x_i + sigma(x_i) * eps_i
    let mut rng = Xoshiro256StarStar::from_seed(98765);
    let n = 80usize;
    let trials = 250usize;
    let true_b0 = 1.5;
    let true_b1 = 2.5;
    let t_crit = student_t_inv_cdf(0.975, (n - 2) as f64).unwrap();

    let mut b1_stats = WelfordStats::new();
    let mut covered_hc1 = 0usize;

    for _ in 0..trials {
        let mut x_data = Vec::with_capacity(n * 2);
        let mut y_data = Vec::with_capacity(n);
        for _ in 0..n {
            let x = rng.uniform(-2.0, 2.0).unwrap();
            let sigma = 0.5 + 0.6 * x * x;
            let y = true_b0 + true_b1 * x + sigma * rng.standard_normal();
            x_data.push(1.0);
            x_data.push(x);
            y_data.push(y);
        }
        let x_mat = DenseMatrix::from_row_major(n, 2, x_data).unwrap();
        let fit = OlsFit::fit(&x_mat, &y_data, None, None).unwrap();
        let b1 = fit.coefficients[1];
        let se1 = fit.std_errors_hc1[1];
        b1_stats.push(b1);
        if (b1 - true_b1).abs() <= t_crit * se1 {
            covered_hc1 += 1;
        }
    }

    let mc_se = b1_stats.std_dev_sample().unwrap() / (trials as f64).sqrt();
    assert!((b1_stats.mean().unwrap() - true_b1).abs() < 3.5 * mc_se);
    let cov = (covered_hc1 as f64) / (trials as f64);
    assert!(
        (0.89..=0.99).contains(&cov),
        "HC1 95% CI empirical coverage {cov:.3} out of range"
    );
}

#[test]
fn monte_carlo_rng_distribution_moments_and_ks_goodness() {
    let mut rng = Xoshiro256StarStar::from_seed(777_888);
    let mut g_stats = WelfordStats::new();
    let mut b_stats = WelfordStats::new();
    let mut t_stats = WelfordStats::new();
    let n = 30_000;
    for _ in 0..n {
        g_stats.push(rng.gamma(3.0, 2.0).unwrap()); // mean=6, var=12
        b_stats.push(rng.beta(2.0, 5.0).unwrap()); // mean=2/7, var=10/(49*8)=10/392
        t_stats.push(rng.student_t(8.0).unwrap()); // mean=0, var=8/6=1.3333
    }
    approx_eq(g_stats.mean().unwrap(), 6.0, 0.08);
    approx_eq(g_stats.variance_sample().unwrap(), 12.0, 0.5);
    approx_eq(b_stats.mean().unwrap(), 2.0 / 7.0, 0.01);
    approx_eq(b_stats.variance_sample().unwrap(), 10.0 / 392.0, 0.004);
    approx_eq(t_stats.mean().unwrap(), 0.0, 0.03);
    approx_eq(t_stats.variance_sample().unwrap(), 8.0 / 6.0, 0.08);

    let dir = rng.dirichlet(&[1.5, 2.5, 6.0]).unwrap();
    approx_eq(dir.iter().sum(), 1.0, 1e-14);
}

// ============================================================================
// D. NUMERICAL INVARIANCE TESTS (SCALING, PERMUTATION, THREAD DETERMINISM)
// ============================================================================

#[test]
fn invariance_bbw_currency_and_capacity_homogeneity_scaling() {
    let base_fleet = Fleet {
        firms: vec![
            Firm {
                id: 0,
                name: "F0".to_string(),
                is_strategic: true,
                forward_contract_mw: 0.0,
            },
            Firm {
                id: 1,
                name: "F1".to_string(),
                is_strategic: true,
                forward_contract_mw: 0.0,
            },
        ],
        units: vec![
            make_unit("u0", 0, 0, 100.0, 20.0, 0.0, 0.05, false),
            make_unit("u1", 1, 0, 120.0, 45.0, 0.0, 0.05, false),
        ],
    };
    let base_hours: Vec<MarketHour> = (0..48)
        .map(|h| MarketHour::new(h, 140.0 + (h % 5) as f64 * 10.0, 0.0, 0.0, 75.0))
        .collect();

    let cfg = BbwConfig {
        outage_mode: OutageMode::DeterministicDerated,
        demand_elasticity: Some(-0.3),
        default_price_cap: 1_000.0,
        ..BbwConfig::default()
    };
    let base_res = BbwEstimator::new(cfg.clone())
        .unwrap()
        .estimate(&base_fleet, &base_hours)
        .unwrap();

    // 1. Scale all monetary prices/costs by alpha = 3.5 -> Lerner & shortage prob invariant, rents * 3.5
    let alpha = 3.5;
    let mut price_fleet = base_fleet.clone();
    for u in &mut price_fleet.units {
        u.fuel_price_per_mmbtu *= alpha;
    }
    let mut price_hours = base_hours.clone();
    for h in &mut price_hours {
        h.observed_price *= alpha;
    }
    let price_res = BbwEstimator::new(BbwConfig {
        default_price_cap: 1_000.0 * alpha,
        ..cfg.clone()
    })
    .unwrap()
    .estimate(&price_fleet, &price_hours)
    .unwrap();

    approx_eq(
        price_res.weighted_competitive_price,
        base_res.weighted_competitive_price * alpha,
        1e-11,
    );
    approx_eq(
        price_res.total_oligopoly_rent,
        base_res.total_oligopoly_rent * alpha,
        1e-9,
    );
    approx_eq(
        price_res.weighted_lerner_index,
        base_res.weighted_lerner_index,
        1e-12,
    );

    // 2. Scale all capacities & demands by beta = 2.5 -> P_comp & Lerner invariant, totals * 2.5
    let beta = 2.5;
    let mut cap_fleet = base_fleet;
    for u in &mut cap_fleet.units {
        u.capacity_mw *= beta;
    }
    let mut cap_hours = base_hours;
    for h in &mut cap_hours {
        h.gross_demand_mw *= beta;
    }
    let cap_res = BbwEstimator::new(cfg)
        .unwrap()
        .estimate(&cap_fleet, &cap_hours)
        .unwrap();

    approx_eq(
        cap_res.weighted_competitive_price,
        base_res.weighted_competitive_price,
        1e-12,
    );
    approx_eq(
        cap_res.total_oligopoly_rent,
        base_res.total_oligopoly_rent * beta,
        1e-9,
    );
    approx_eq(
        cap_res.weighted_lerner_index,
        base_res.weighted_lerner_index,
        1e-12,
    );
}

#[test]
fn invariance_bbw_and_pivotal_unit_and_hour_permutation() {
    let units = vec![
        make_unit("u0", 0, 0, 120.0, 22.0, 0.0, 0.05, false),
        make_unit("u1", 1, 0, 90.0, 35.0, 0.0, 0.06, false),
        make_unit("u2", 0, 0, 150.0, 48.0, 0.0, 0.04, false),
        make_unit("u3", 2, 0, 80.0, 62.0, 0.0, 0.08, false),
    ];
    let firms = vec![
        Firm {
            id: 0,
            name: "F0".to_string(),
            is_strategic: true,
            forward_contract_mw: 50.0,
        },
        Firm {
            id: 1,
            name: "F1".to_string(),
            is_strategic: true,
            forward_contract_mw: 0.0,
        },
        Firm {
            id: 2,
            name: "F2".to_string(),
            is_strategic: true,
            forward_contract_mw: 0.0,
        },
    ];
    let fleet1 = Fleet {
        firms: firms.clone(),
        units: units.clone(),
    };
    let fleet2 = Fleet {
        firms,
        units: vec![
            units[3].clone(),
            units[1].clone(),
            units[2].clone(),
            units[0].clone(),
        ],
    };

    let hours: Vec<MarketHour> = (0..48)
        .map(|h| MarketHour::new(h, 220.0 + 120.0 * ((h % 12) as f64 / 11.0), 0.0, 0.0, 70.0))
        .collect();
    let mut rev_hours = hours.clone();
    rev_hours.reverse();

    let bbw = BbwEstimator::new(BbwConfig {
        outage_mode: OutageMode::DeterministicDerated,
        ..BbwConfig::default()
    })
    .unwrap();
    let b1 = bbw.estimate(&fleet1, &hours).unwrap();
    let b2 = bbw.estimate(&fleet2, &hours).unwrap();
    approx_eq(b1.total_production_cost, b2.total_production_cost, 1e-11);
    approx_eq(b1.total_oligopoly_rent, b2.total_oligopoly_rent, 1e-11);
    approx_eq(b1.weighted_lerner_index, b2.weighted_lerner_index, 1e-13);

    let piv = PivotalAnalyzer::new(PivotalConfig::default()).unwrap();
    let p1 = piv.analyze(&fleet1, &hours).unwrap();
    let p2 = piv.analyze(&fleet2, &rev_hours).unwrap();
    approx_eq(p1.capacity_hhi, p2.capacity_hhi, 1e-12);
    approx_eq(
        p1.mean_market_rsi.unwrap(),
        p2.mean_market_rsi.unwrap(),
        1e-12,
    );
    approx_eq(
        p1.std_market_rsi.unwrap(),
        p2.std_market_rsi.unwrap(),
        1e-12,
    );
    approx_eq(
        p1.share_hours_rsi_below_1,
        p2.share_hours_rsi_below_1,
        1e-12,
    );
}

#[test]
fn invariance_cournot_unit_permutation_and_currency_scaling() {
    let firms = vec![
        Firm {
            id: 0,
            name: "F0".to_string(),
            is_strategic: true,
            forward_contract_mw: 10.0,
        },
        Firm {
            id: 1,
            name: "F1".to_string(),
            is_strategic: true,
            forward_contract_mw: 0.0,
        },
    ];
    let units = vec![
        make_unit("a", 0, 0, 60.0, 18.0, 0.05, 0.0, false),
        make_unit("b", 0, 0, 50.0, 26.0, 0.04, 0.0, false),
        make_unit("c", 1, 0, 90.0, 21.0, 0.03, 0.0, false),
    ];
    let f1 = Fleet {
        firms: firms.clone(),
        units: units.clone(),
    };
    let f2 = Fleet {
        firms,
        units: vec![units[2].clone(), units[0].clone(), units[1].clone()],
    };
    let net = TransmissionNetwork::single_node("Hub", 130.0, 0.4);
    let solver = CournotSolver::new(CournotConfig {
        model: CournotModel::SingleNode,
        method: CournotSolverMethod::LcpLemke,
        ..CournotConfig::default()
    })
    .unwrap();

    let s1 = solver.solve(&f1, &net).unwrap();
    let s2 = solver.solve(&f2, &net).unwrap();
    approx_eq(s1.hub_price, s2.hub_price, 1e-11);
    approx_eq(s1.total_quantity_mw, s2.total_quantity_mw, 1e-11);
    approx_eq(s1.output_hhi, s2.output_hhi, 1e-10);
    approx_eq(s1.weighted_lerner_index, s2.weighted_lerner_index, 1e-11);

    // Scale currency units by alpha = 2.0 (a, b, c1, c2 * 2) -> Q*, HHI, Lerner invariant; P*, welfare * 2
    let alpha = 2.0;
    let mut f_scaled = f1;
    for u in &mut f_scaled.units {
        u.fuel_price_per_mmbtu *= alpha;
        u.marginal_cost_slope *= alpha;
    }
    let net_scaled = TransmissionNetwork::single_node("Hub", 130.0 * alpha, 0.4 * alpha);
    let s_scaled = solver.solve(&f_scaled, &net_scaled).unwrap();
    approx_eq(s_scaled.hub_price, s1.hub_price * alpha, 1e-10);
    approx_eq(s_scaled.total_quantity_mw, s1.total_quantity_mw, 1e-10);
    approx_eq(
        s_scaled.weighted_lerner_index,
        s1.weighted_lerner_index,
        1e-11,
    );
    approx_eq(s_scaled.total_welfare, s1.total_welfare * alpha, 1e-9);
}

#[test]
fn invariance_ols_regressor_scaling_and_row_permutation() {
    let x_rows = [
        [1.0, 2.0, 0.5],
        [1.0, 4.0, 1.5],
        [1.0, 6.0, 1.0],
        [1.0, 8.0, 2.5],
        [1.0, 10.0, 2.0],
        [1.0, 12.0, 3.5],
    ];
    let y_rows = [5.2, 9.8, 12.1, 18.4, 20.9, 27.3];

    let x1 = DenseMatrix::from_row_major(
        6,
        3,
        x_rows.iter().flat_map(|r| r.iter().copied()).collect(),
    )
    .unwrap();
    let fit1 = OlsFit::fit(&x1, &y_rows, None, None).unwrap();

    // Scale column 1 by 10 and column 2 by 0.1 -> R^2, t-stats, F-stat invariant!
    let mut x2_data = Vec::new();
    for r in &x_rows {
        x2_data.push(r[0]);
        x2_data.push(r[1] * 10.0);
        x2_data.push(r[2] * 0.1);
    }
    let x2 = DenseMatrix::from_row_major(6, 3, x2_data).unwrap();
    let fit2 = OlsFit::fit(&x2, &y_rows, None, None).unwrap();

    approx_eq(fit2.coefficients[0], fit1.coefficients[0], 1e-11);
    approx_eq(fit2.coefficients[1] * 10.0, fit1.coefficients[1], 1e-11);
    approx_eq(fit2.coefficients[2] * 0.1, fit1.coefficients[2], 1e-11);
    approx_eq(fit2.r_squared, fit1.r_squared, 1e-12);
    approx_eq(fit2.t_stats_hc1[1], fit1.t_stats_hc1[1], 1e-11);
    approx_eq(fit2.f_statistic.unwrap(), fit1.f_statistic.unwrap(), 1e-10);

    // Permute rows -> beta, SE_ols, SE_hc1 invariant
    let perm = [3, 0, 5, 1, 4, 2];
    let x3 = DenseMatrix::from_row_major(
        6,
        3,
        perm.iter()
            .flat_map(|&idx| x_rows[idx].iter().copied())
            .collect(),
    )
    .unwrap();
    let y3: Vec<f64> = perm.iter().map(|&idx| y_rows[idx]).collect();
    let fit3 = OlsFit::fit(&x3, &y3, None, None).unwrap();
    for j in 0..3 {
        approx_eq(fit3.coefficients[j], fit1.coefficients[j], 1e-11);
        approx_eq(fit3.std_errors_ols[j], fit1.std_errors_ols[j], 1e-11);
        approx_eq(fit3.std_errors_hc1[j], fit1.std_errors_hc1[j], 1e-11);
    }
}

#[test]
fn invariance_multithread_vs_singlethread_bit_exact_determinism() {
    let fleet = Fleet {
        firms: (0..4)
            .map(|i| Firm {
                id: i,
                name: format!("F{i}"),
                is_strategic: true,
                forward_contract_mw: 25.0 * (i as f64),
            })
            .collect(),
        units: (0..16)
            .map(|i| {
                make_unit(
                    &format!("u{i}"),
                    i % 4,
                    0,
                    90.0 + 5.0 * (i as f64),
                    20.0 + 3.0 * (i as f64),
                    0.0,
                    0.06,
                    false,
                )
            })
            .collect(),
    };
    let disp = fleet.dispatchable_capacity_mw();
    let hours: Vec<MarketHour> = (0..144)
        .map(|h| {
            let f = 0.55 + 0.35 * ((h as f64) * std::f64::consts::TAU / 24.0).sin().abs();
            MarketHour::new(h, disp * f, 0.0, 0.0, 40.0 + 80.0 * f)
        })
        .collect();

    let b1 = BbwEstimator::new(BbwConfig {
        outage_mode: OutageMode::MonteCarloOutages {
            num_draws: 25,
            seed: 555,
        },
        bootstrap_replications: 80,
        bootstrap_block_hours: 12,
        bootstrap_seed: 666,
        num_threads: 1,
        ..BbwConfig::default()
    })
    .unwrap()
    .estimate(&fleet, &hours)
    .unwrap();
    let b4 = BbwEstimator::new(BbwConfig {
        outage_mode: OutageMode::MonteCarloOutages {
            num_draws: 25,
            seed: 555,
        },
        bootstrap_replications: 80,
        bootstrap_block_hours: 12,
        bootstrap_seed: 666,
        num_threads: 4,
        ..BbwConfig::default()
    })
    .unwrap()
    .estimate(&fleet, &hours)
    .unwrap();
    assert_eq!(b1.total_oligopoly_rent, b4.total_oligopoly_rent);
    assert_eq!(b1.bootstrap, b4.bootstrap);

    let p1 = PivotalAnalyzer::new(PivotalConfig {
        num_threads: 1,
        ..PivotalConfig::default()
    })
    .unwrap()
    .analyze(&fleet, &hours)
    .unwrap();
    let p4 = PivotalAnalyzer::new(PivotalConfig {
        num_threads: 4,
        ..PivotalConfig::default()
    })
    .unwrap()
    .analyze(&fleet, &hours)
    .unwrap();
    assert_eq!(p1.mean_market_rsi, p4.mean_market_rsi);
    assert_eq!(p1.diagnostics, p4.diagnostics);

    let sfe_firms = vec![
        SfeFirmSpec {
            id: 0,
            name: "A".to_string(),
            cost_intercept: 20.0,
            cost_slope: 0.02,
            capacity_mw: 10_000.0,
            forward_contract_mw: 0.0,
        },
        SfeFirmSpec {
            id: 1,
            name: "B".to_string(),
            cost_intercept: 20.0,
            cost_slope: 0.05,
            capacity_mw: 10_000.0,
            forward_contract_mw: 0.0,
        },
    ];
    let sfe_demand = SfeDemandSpec {
        demand_intercept: 1_500.0,
        demand_slope: 10.0,
        fringe_slope: 0.0,
        fringe_intercept: 0.0,
        theta_min: 0.0,
        theta_max: 1_000.0,
    };
    let sfe = SfeSolver::new(SfeConfig::default()).unwrap();
    let sol = sfe
        .solve(
            &sfe_firms,
            &sfe_demand,
            &SfeBoundaryCondition::LinearAsymmetric {
                price_min: 25.0,
                price_max: 95.0,
                num_grid_points: 10,
            },
        )
        .unwrap();
    let shocks: Vec<f64> = (0..32).map(|k| 100.0 + 10.0 * (k as f64)).collect();
    assert_eq!(
        sfe.clear_at_shocks(&sol, &sfe_firms, &sfe_demand, &shocks, 1)
            .unwrap(),
        sfe.clear_at_shocks(&sol, &sfe_firms, &sfe_demand, &shocks, 4)
            .unwrap()
    );

    let crn = CournotSolver::new(CournotConfig {
        model: CournotModel::SingleNode,
        method: CournotSolverMethod::IterativeBestResponse,
        tolerance: 1e-10,
        ..CournotConfig::default()
    })
    .unwrap();
    let net = TransmissionNetwork::single_node("Hub", 180.0, 200.0 / disp);
    let mults = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3];
    assert_eq!(
        crn.solve_demand_scenarios(&fleet, &net, &mults, 1).unwrap(),
        crn.solve_demand_scenarios(&fleet, &net, &mults, 4).unwrap()
    );
}

// ============================================================================
// E. EDGE-CASE & ROBUSTNESS TESTS (ZERO PANICS, CLEAN Err(...))
// ============================================================================

#[test]
fn robustness_nan_and_inf_rejection_across_all_modules() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        // Types
        let bad_firm = Firm {
            id: 0,
            name: "F".to_string(),
            is_strategic: true,
            forward_contract_mw: bad,
        };
        assert!(bad_firm.validate().is_err());

        let mut bad_unit = make_unit("u", 0, 0, 100.0, 20.0, 0.0, 0.0, false);
        bad_unit.capacity_mw = bad;
        assert!(bad_unit.validate(0).is_err());

        let bad_hour = MarketHour::new(0, bad, 0.0, 0.0, 50.0);
        assert!(bad_hour.validate(0).is_err());

        // Configs
        assert!(BbwEstimator::new(BbwConfig {
            default_price_cap: bad,
            ..BbwConfig::default()
        })
        .is_err());
        assert!(PivotalAnalyzer::new(PivotalConfig {
            rsi_warning_threshold: bad,
            ..PivotalConfig::default()
        })
        .is_err());
        assert!(SfeSolver::new(SfeConfig {
            rtol: bad,
            ..SfeConfig::default()
        })
        .is_err());
        assert!(CournotSolver::new(CournotConfig {
            tolerance: bad,
            ..CournotConfig::default()
        })
        .is_err());

        // SFE specs & network
        let bad_sfe_firm = SfeFirmSpec {
            id: 0,
            name: "S".to_string(),
            cost_intercept: bad,
            cost_slope: 0.02,
            capacity_mw: 100.0,
            forward_contract_mw: 0.0,
        };
        assert!(bad_sfe_firm.validate(0).is_err());

        let bad_node = NetworkNode {
            id: 0,
            name: "N".to_string(),
            demand_intercept: bad,
            demand_slope: 1.0,
        };
        assert!(bad_node.validate(0).is_err());

        // Linalg & RNG
        assert!(DenseMatrix::from_row_major(1, 2, vec![1.0, bad]).is_err());
        assert!(log_sum_exp(&[1.0, f64::NAN]).is_err());
        assert!(ln_gamma(bad).is_err());
        let mut rng = Xoshiro256StarStar::from_seed(1);
        assert!(rng.normal(bad, 1.0).is_err());
        assert!(rng.gamma(bad, 1.0).is_err());
        assert!(rng.bernoulli(bad).is_err());
    }
}

#[test]
fn robustness_collinear_and_rank_deficient_inputs() {
    // Collinear design matrix in OLS -> SingularMatrix
    let x_col =
        DenseMatrix::from_row_major(4, 2, vec![1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0]).unwrap();
    let err_ols = OlsFit::fit(&x_col, &[1.0, 2.0, 3.0, 4.0], None, None).unwrap_err();
    assert!(matches!(err_ols, PowermktError::SingularMatrix { .. }));

    // Singular matrix in LU
    let m_sing = DenseMatrix::from_row_major(2, 2, vec![1.0, 2.0, 2.0, 4.0]).unwrap();
    assert!(matches!(
        LuFactorization::factorize(&m_sing).unwrap_err(),
        PowermktError::SingularMatrix { .. }
    ));

    // Non-SPD matrix in Cholesky
    let m_indef = DenseMatrix::from_row_major(2, 2, vec![1.0, 3.0, 3.0, 1.0]).unwrap();
    assert!(matches!(
        CholeskyFactorization::factorize(&m_indef).unwrap_err(),
        PowermktError::SingularMatrix { .. }
    ));

    // Disconnected transmission network -> SingularMatrix
    let disconn = TransmissionNetwork {
        nodes: vec![
            NetworkNode {
                id: 0,
                name: "N0".to_string(),
                demand_intercept: 100.0,
                demand_slope: 1.0,
            },
            NetworkNode {
                id: 1,
                name: "N1".to_string(),
                demand_intercept: 100.0,
                demand_slope: 1.0,
            },
        ],
        lines: vec![],
        slack_node: 0,
    };
    assert!(matches!(
        disconn.compute_ptdf().unwrap_err(),
        PowermktError::SingularMatrix { .. }
    ));
}

#[test]
fn robustness_empty_inputs_and_dimension_mismatches() {
    let empty_firms = Fleet {
        firms: vec![],
        units: vec![],
    };
    assert!(matches!(
        empty_firms.validate().unwrap_err(),
        PowermktError::EmptyInput { .. }
    ));

    let fleet = Fleet {
        firms: vec![Firm {
            id: 0,
            name: "F0".to_string(),
            is_strategic: true,
            forward_contract_mw: 0.0,
        }],
        units: vec![make_unit("u0", 0, 0, 100.0, 20.0, 0.0, 0.0, false)],
    };
    let bbw = BbwEstimator::new(BbwConfig::default()).unwrap();
    assert!(matches!(
        bbw.estimate(&fleet, &[]).unwrap_err(),
        PowermktError::EmptyInput { .. }
    ));

    let piv = PivotalAnalyzer::new(PivotalConfig::default()).unwrap();
    assert!(matches!(
        piv.analyze(&fleet, &[]).unwrap_err(),
        PowermktError::EmptyInput { .. }
    ));

    // Mismatched hourly forward contracts length
    let mut bad_h = MarketHour::new(0, 50.0, 0.0, 0.0, 40.0);
    bad_h.firm_contracts_mw = Some(vec![10.0, 20.0]);
    assert!(matches!(
        piv.analyze(&fleet, &[bad_h]).unwrap_err(),
        PowermktError::DimensionMismatch { .. }
    ));

    // Duplicate generator ID & unknown firm reference
    let dup_fleet = Fleet {
        firms: fleet.firms.clone(),
        units: vec![
            make_unit("dup", 0, 0, 50.0, 20.0, 0.0, 0.0, false),
            make_unit("dup", 0, 0, 50.0, 25.0, 0.0, 0.0, false),
        ],
    };
    assert!(matches!(
        dup_fleet.validate().unwrap_err(),
        PowermktError::DuplicateId { .. }
    ));

    let bad_ref_fleet = Fleet {
        firms: fleet.firms.clone(),
        units: vec![make_unit("u0", 99, 0, 50.0, 20.0, 0.0, 0.0, false)],
    };
    assert!(matches!(
        bad_ref_fleet.validate().unwrap_err(),
        PowermktError::UnknownReference { .. }
    ));

    // Cournot unit pointing to nonexistent bus
    let crn = CournotSolver::new(CournotConfig::default()).unwrap();
    let bad_bus_fleet = Fleet {
        firms: fleet.firms,
        units: vec![make_unit("u0", 0, 5, 50.0, 20.0, 0.0, 0.0, false)],
    };
    let net1 = TransmissionNetwork::single_node("Hub", 100.0, 1.0);
    assert!(matches!(
        crn.solve(&bad_bus_fleet, &net1).unwrap_err(),
        PowermktError::UnknownReference { .. }
    ));
}

#[test]
fn robustness_tiny_n_and_zero_demand_and_negative_prices() {
    // N = 1 firm, N = 1 unit, N = 1 hour with zero/negative residual demand and negative observed LMP
    let fleet = Fleet {
        firms: vec![Firm {
            id: 0,
            name: "Mono".to_string(),
            is_strategic: true,
            forward_contract_mw: 0.0,
        }],
        units: vec![make_unit("u0", 0, 0, 100.0, 25.0, 0.0, 0.0, false)],
    };
    let hours = vec![
        MarketHour::new(0, 50.0, 60.0, 0.0, -15.0), // Q_res = -10 MW, P_obs = -15
        MarketHour::new(1, 40.0, 40.0, 0.0, 0.0),   // Q_res = 0 MW, P_obs = 0
    ];

    let bbw_res = BbwEstimator::new(BbwConfig {
        outage_mode: OutageMode::DeterministicFullCapacity,
        bootstrap_replications: 10,
        bootstrap_block_hours: 1,
        ..BbwConfig::default()
    })
    .unwrap()
    .estimate(&fleet, &hours)
    .unwrap();
    assert_eq!(bbw_res.num_hours, 2);
    assert_eq!(bbw_res.hourly[0].lerner_index, None);
    assert_eq!(bbw_res.hourly[1].lerner_index, None);
    assert!(bbw_res.total_residual_energy_mwh.is_finite());

    let piv_res = PivotalAnalyzer::new(PivotalConfig::default())
        .unwrap()
        .analyze(&fleet, &hours)
        .unwrap();
    assert_eq!(piv_res.positive_demand_hours, 0);
    assert_eq!(piv_res.non_positive_demand_hours, 2);
    assert_eq!(piv_res.mean_market_rsi, None);

    // OLS with n <= k returns clean Err
    let x_sq = DenseMatrix::from_row_major(2, 2, vec![1.0, 0.0, 1.0, 1.0]).unwrap();
    assert!(OlsFit::fit(&x_sq, &[1.0, 2.0], None, None).is_err());

    // OLS with single cluster returns std_errors_cluster == None
    let x3 = DenseMatrix::from_row_major(3, 2, vec![1.0, 0.0, 1.0, 1.0, 1.0, 2.0]).unwrap();
    let fit_one_cl = OlsFit::fit(&x3, &[1.0, 2.0, 3.0], None, Some(&[7, 7, 7])).unwrap();
    assert_eq!(fit_one_cl.num_clusters, Some(1));
    assert_eq!(fit_one_cl.std_errors_cluster, None);
}

#[test]
fn robustness_extreme_parameters_and_boundary_constraints() {
    // Extreme log_sum_exp stability
    let lse_mid = log_sum_exp(&[1_000.0, 1_000.0]).unwrap();
    approx_eq(lse_mid - 1_000.0, 2.0_f64.ln(), 1e-12);

    let lse_big = log_sum_exp(&[1e300, 1e300]).unwrap();
    assert!(lse_big.is_finite());

    let lse_neg = log_sum_exp(&[-1e300, -1e300]).unwrap();
    assert!(lse_neg.is_finite());
    approx_eq(log_sum_exp(&[1.0, f64::NEG_INFINITY]).unwrap(), 1.0, 1e-14);

    // Extreme normal CDF tails (no NaN/Inf)
    assert_eq!(normal_cdf(-40.0), 0.0);
    assert_eq!(normal_cdf(40.0), 1.0);
    assert!(normal_inv_cdf(0.0).is_err());
    assert!(normal_inv_cdf(1.0).is_err());

    // High EFOR (0.999), zero-capacity unit, min_load == capacity, zero price_cap, eps = 0.0
    let mut u_min_eq = make_unit("u_min", 0, 0, 50.0, 30.0, 0.0, 0.999, false);
    u_min_eq.min_load_mw = 50.0;
    let fleet = Fleet {
        firms: vec![Firm {
            id: 0,
            name: "F0".to_string(),
            is_strategic: true,
            forward_contract_mw: 0.0,
        }],
        units: vec![
            u_min_eq,
            make_unit("u_zero", 0, 0, 0.0, 10.0, 0.0, 0.0, false),
        ],
    };
    let res = BbwEstimator::new(BbwConfig {
        outage_mode: OutageMode::DeterministicDerated,
        default_price_cap: 0.0,
        demand_elasticity: Some(0.0),
        ..BbwConfig::default()
    })
    .unwrap()
    .estimate(&fleet, &[MarketHour::new(0, 10.0, 0.0, 0.0, 25.0)])
    .unwrap();
    assert!(res.hourly[0].competitive_price.is_finite());

    // Infeasible LP: x1 + x2 <= 2 and x1 + x2 = 5 -> Err(InfeasibleProblem)
    let lp_inf = LpProblem {
        c: vec![1.0, 1.0],
        a_ub: DenseMatrix::from_row_major(1, 2, vec![1.0, 1.0]).unwrap(),
        b_ub: vec![2.0],
        a_eq: DenseMatrix::from_row_major(1, 2, vec![1.0, 1.0]).unwrap(),
        b_eq: vec![5.0],
        lower_bounds: vec![0.0, 0.0],
        upper_bounds: vec![10.0, 10.0],
    };
    assert!(matches!(
        solve_lp(&lp_inf).unwrap_err(),
        PowermktError::InfeasibleProblem { .. }
    ));

    // SplitMix64 sanity
    let mut sm = SplitMix64::new(0);
    assert_ne!(sm.next_u64(), 0);
}

#[test]
fn robustness_sfe_edge_cases_and_boundary_terminations() {
    let solver = SfeSolver::new(SfeConfig::default()).unwrap();
    let demand = SfeDemandSpec {
        demand_intercept: 1_000.0,
        demand_slope: 8.0,
        fringe_slope: 0.0,
        fringe_intercept: 0.0,
        theta_min: 0.0,
        theta_max: 500.0,
    };

    // Fewer than 2 firms -> Err
    let one_firm = vec![SfeFirmSpec {
        id: 0,
        name: "Solo".to_string(),
        cost_intercept: 20.0,
        cost_slope: 0.02,
        capacity_mw: 1000.0,
        forward_contract_mw: 0.0,
    }];
    assert!(solver
        .solve(
            &one_firm,
            &demand,
            &SfeBoundaryCondition::BackwardFromCournotMax { price_min: 25.0 }
        )
        .is_err());

    // Zero cost slope in LinearAsymmetric -> Err
    let zero_c2 = vec![
        SfeFirmSpec {
            id: 0,
            name: "A".to_string(),
            cost_intercept: 20.0,
            cost_slope: 0.0,
            capacity_mw: 1000.0,
            forward_contract_mw: 0.0,
        },
        SfeFirmSpec {
            id: 1,
            name: "B".to_string(),
            cost_intercept: 20.0,
            cost_slope: 0.05,
            capacity_mw: 1000.0,
            forward_contract_mw: 0.0,
        },
    ];
    assert!(solver
        .solve(
            &zero_c2,
            &demand,
            &SfeBoundaryCondition::LinearAsymmetric {
                price_min: 25.0,
                price_max: 60.0,
                num_grid_points: 5
            }
        )
        .is_err());

    // Backward integration down to p_min = 10 (< c0 = 20) triggers zero-output or competitive boundary cleanly
    let two_firms = vec![
        SfeFirmSpec {
            id: 0,
            name: "A".to_string(),
            cost_intercept: 20.0,
            cost_slope: 0.02,
            capacity_mw: 500.0,
            forward_contract_mw: 0.0,
        },
        SfeFirmSpec {
            id: 1,
            name: "B".to_string(),
            cost_intercept: 20.0,
            cost_slope: 0.02,
            capacity_mw: 500.0,
            forward_contract_mw: 0.0,
        },
    ];
    let term_sol = solver
        .solve(
            &two_firms,
            &demand,
            &SfeBoundaryCondition::BackwardFromCournotMax { price_min: 10.0 },
        )
        .unwrap();
    assert!(matches!(
        term_sol.termination,
        TrajectoryTermination::AllFirmsZeroOutput
            | TrajectoryTermination::HitCompetitiveBoundary
            | TrajectoryTermination::ReducedToMonopolyRegime
    ));
}

#[test]
fn robustness_cournot_edge_cases_and_infeasible_network() {
    // Self-loop line -> Err
    let self_loop = TransmissionNetwork {
        nodes: vec![
            NetworkNode {
                id: 0,
                name: "N0".to_string(),
                demand_intercept: 100.0,
                demand_slope: 1.0,
            },
            NetworkNode {
                id: 1,
                name: "N1".to_string(),
                demand_intercept: 100.0,
                demand_slope: 1.0,
            },
        ],
        lines: vec![TransmissionLine {
            id: "Loop".to_string(),
            from_node: 0,
            to_node: 0,
            reactance: 0.1,
            flow_limit_mw: 10.0,
        }],
        slack_node: 0,
    };
    assert!(self_loop.validate().is_err());

    // Zero output equilibrium when demand intercept < min marginal cost
    let fleet = Fleet {
        firms: vec![Firm {
            id: 0,
            name: "F0".to_string(),
            is_strategic: true,
            forward_contract_mw: 0.0,
        }],
        units: vec![make_unit("u0", 0, 0, 100.0, 80.0, 0.0, 0.0, false)],
    };
    let low_net = TransmissionNetwork::single_node("Hub", 40.0, 0.5);
    let sol = CournotSolver::new(CournotConfig {
        model: CournotModel::SingleNode,
        method: CournotSolverMethod::LcpLemke,
        ..CournotConfig::default()
    })
    .unwrap()
    .solve(&fleet, &low_net)
    .unwrap();
    approx_eq(sol.total_quantity_mw, 0.0, 1e-12);
    approx_eq(sol.hub_price, 40.0, 1e-12);
    assert_eq!(sol.firms[0].lerner_index, None);

    // Tight max_iterations = 1 on multi-firm IBR reports non-convergence cleanly without panicking
    let multi_fleet = Fleet {
        firms: vec![
            Firm {
                id: 0,
                name: "F0".to_string(),
                is_strategic: true,
                forward_contract_mw: 0.0,
            },
            Firm {
                id: 1,
                name: "F1".to_string(),
                is_strategic: true,
                forward_contract_mw: 0.0,
            },
        ],
        units: vec![
            make_unit("u0", 0, 0, 200.0, 15.0, 0.02, 0.0, false),
            make_unit("u1", 1, 0, 200.0, 20.0, 0.02, 0.0, false),
        ],
    };
    let high_net = TransmissionNetwork::single_node("Hub", 150.0, 0.5);
    let nonconv_sol = CournotSolver::new(CournotConfig {
        model: CournotModel::SingleNode,
        method: CournotSolverMethod::IterativeBestResponse,
        max_iterations: 1,
        tolerance: 1e-12,
        damping: 0.2,
        exogenous_fringe_mw: 0.0,
    })
    .unwrap()
    .solve(&multi_fleet, &high_net)
    .unwrap();
    assert!(!nonconv_sol.converged);
    assert!(nonconv_sol.kkt_residual > 1.0);
    // While LcpConfig::max_iterations = 1 on PGS reports non-convergence cleanly
    let lcp_nonconv = solve_lcp(
        &LcpProblem {
            m: DenseMatrix::from_row_major(2, 2, vec![2.0, 1.0, 1.0, 2.0]).unwrap(),
            q: vec![-5.0, -4.0],
        },
        &LcpConfig {
            method: LcpMethod::ProjectedGaussSeidel,
            max_iterations: 1,
            tolerance: 1e-14,
            ..LcpConfig::default()
        },
    )
    .unwrap();
    assert!(!lcp_nonconv.converged);
    assert!(lcp_nonconv.residual > 0.1);

    // And Newton-Raphson with max_iterations = 1 returns NonConvergence error cleanly
    let nr_err = newton_raphson_system(
        |v| Ok(vec![v[0] * v[0] - 2.0]),
        |v| DenseMatrix::from_row_major(1, 1, vec![2.0 * v[0]]),
        &[10.0],
        1e-14,
        1,
    )
    .unwrap_err();
    assert!(matches!(nr_err, PowermktError::NonConvergence { .. }));
}

#[test]
fn robustness_csv_malformed_and_eia_loader_errors() {
    // Unterminated quote
    assert!(matches!(
        parse_csv("a,b\n\"unclosed,2\n", &CsvOptions::default()).unwrap_err(),
        PowermktError::ParseError { .. }
    ));

    // Escaped quotes & embedded newline round-trip
    let csv_s = format_csv(
        &[
            "id",
            "firm_id",
            "firm_name",
            "capacity_mw",
            "heat_rate",
            "fuel_price",
        ],
        &[vec![
            "g1".into(),
            "0".into(),
            "Alpha \"Power\", Inc.".into(),
            "100.0".into(),
            "7.0".into(),
            "3.0".into(),
        ]],
    );
    let tbl = parse_csv(&csv_s, &CsvOptions::default()).unwrap();
    assert_eq!(tbl.rows[0][2], "Alpha \"Power\", Inc.");

    // Missing file -> IoError
    let missing = temp_test_file("missing", "nope.csv");
    assert!(matches!(
        load_fleet_csv(&missing).unwrap_err(),
        PowermktError::IoError { .. }
    ));

    // Malformed numeric field in hours CSV -> ParseError
    let bad_h_path = temp_test_file("bad_hours", "hours.csv");
    std::fs::write(
        &bad_h_path,
        "hour,gross_demand_mw,observed_price\n0,not_a_num,50.0\n",
    )
    .unwrap();
    let err_h = load_market_hours_csv(&bad_h_path).unwrap_err();
    let _ = std::fs::remove_file(&bad_h_path);
    assert!(matches!(err_h, PowermktError::ParseError { .. }));

    // JSON escaping check
    let j = JsonValue::Object(vec![("msg".into(), JsonValue::String("a\"b\nc".into()))])
        .to_json_string(false);
    assert_eq!(j, "{\"msg\":\"a\\\"b\\nc\"}");
}

#[test]
fn empirical_real_eia_860_923_end_to_end_validation() {
    let p860 = Path::new("/tmp/rust-econ-fleet/real_data/eia_form860_generators_real.csv");
    let p923 = Path::new("/tmp/rust-econ-fleet/real_data/eia_form923_gen_fuel_real.csv");
    if !(p860.exists() && p923.exists()) {
        return;
    }
    let eia_fleet = build_fleet_from_eia_csvs(
        p860,
        p923,
        &EiaFleetBuildConfig {
            state_filter: Some("TX".to_string()),
            max_units: Some(150),
            ..EiaFleetBuildConfig::default()
        },
    )
    .unwrap();
    assert!(eia_fleet.units.len() > 20);
    let disp = eia_fleet.dispatchable_capacity_mw();
    let hours: Vec<MarketHour> = (0..48)
        .map(|h| MarketHour::new(h, disp * 0.7, 0.0, 0.0, 65.0))
        .collect();

    let bbw = BbwEstimator::new(BbwConfig {
        outage_mode: OutageMode::DeterministicDerated,
        ..BbwConfig::default()
    })
    .unwrap()
    .estimate(&eia_fleet, &hours)
    .unwrap();
    assert!(bbw.decomposition_residual < 1e-7);

    let piv = PivotalAnalyzer::new(PivotalConfig::default())
        .unwrap()
        .analyze(&eia_fleet, &hours)
        .unwrap();
    assert_eq!(piv.positive_demand_hours, 48);

    let crn = CournotSolver::new(CournotConfig {
        model: CournotModel::SingleNode,
        method: CournotSolverMethod::IterativeBestResponse,
        tolerance: 1e-9,
        max_iterations: 2_000,
        damping: 0.35,
        exogenous_fringe_mw: 0.0,
    })
    .unwrap()
    .solve(
        &eia_fleet,
        &TransmissionNetwork::single_node("ERCOT", 220.0, 180.0 / disp.max(1.0)),
    )
    .unwrap();
    assert!(crn.converged);
}

// ============================================================================
// F. STAGE 7 ADVERSARIAL REVIEWER 2 REGRESSION TESTS
// ============================================================================

#[test]
fn audit_large_df_gamma_and_beta_no_early_truncation() {
    // Verified against SciPy:
    //   scipy.stats.chi2.cdf(100000, 100000) == 0.5005947081047933
    //   scipy.stats.chi2.cdf(101000, 100000) == 0.9871311596227664
    //   2 * scipy.stats.t.sf(2.0, 100000)    == 0.04550296345750651
    // Previously, the hardcoded 400-term cap silently truncated the gamma series!
    approx_eq(
        chi2_cdf(100_000.0, 100_000.0).unwrap(),
        0.500_594_708_104_793_3,
        1e-9,
    );
    approx_eq(
        chi2_cdf(101_000.0, 100_000.0).unwrap(),
        0.987_131_159_622_766_4,
        1e-9,
    );
    approx_eq(
        two_sided_t_pvalue(2.0, 100_000.0).unwrap(),
        0.045_502_963_457_506_51,
        1e-9,
    );
}

#[test]
fn audit_ill_scaled_diagonal_lu_and_cholesky_not_falsely_singular() {
    // diag(1e10, 1e-6) is strictly SPD and well-conditioned after row/diagonal scaling
    let a = DenseMatrix::from_row_major(2, 2, vec![1e10, 0.0, 0.0, 1e-6]).unwrap();
    let rhs = [2e10, 3e-6]; // exact x = [2.0, 3.0]

    let lu = LuFactorization::factorize(&a).unwrap();
    let x_lu = lu.solve(&rhs).unwrap();
    approx_eq(x_lu[0], 2.0, 1e-12);
    approx_eq(x_lu[1], 3.0, 1e-12);

    let chol = CholeskyFactorization::factorize(&a).unwrap();
    let x_ch = chol.solve(&rhs).unwrap();
    approx_eq(x_ch[0], 2.0, 1e-12);
    approx_eq(x_ch[1], 3.0, 1e-12);
}

#[test]
fn audit_cournot_ibr_large_bn_guarantees_kkt_tolerance() {
    // 50 symmetric strategic firms with steep slope b = 1.0 (b * N = 50)
    // Exact symmetric equilibrium: q_f* = (a - c) / (b * (N + 1)) = (200 - 20) / 51
    let n_firms = 50usize;
    let firms: Vec<Firm> = (0..n_firms)
        .map(|i| Firm {
            id: i,
            name: format!("F{i}"),
            is_strategic: true,
            forward_contract_mw: 0.0,
        })
        .collect();
    let units: Vec<GeneratorUnit> = (0..n_firms)
        .map(|i| make_unit(&format!("u{i}"), i, 0, 50.0, 20.0, 0.0, 0.0, false))
        .collect();
    let fleet = Fleet { firms, units };
    let net = TransmissionNetwork::single_node("SteepHub", 200.0, 1.0);

    let sol = CournotSolver::new(CournotConfig {
        model: CournotModel::SingleNode,
        method: CournotSolverMethod::IterativeBestResponse,
        tolerance: 1e-11,
        max_iterations: 10_000,
        damping: 0.35,
        exogenous_fringe_mw: 0.0,
    })
    .unwrap()
    .solve(&fleet, &net)
    .unwrap();

    assert!(
        sol.converged && sol.kkt_residual <= 1e-11,
        "kkt={:.3e}",
        sol.kkt_residual
    );
    let q_expected = 180.0 / 51.0;
    approx_eq(sol.total_quantity_mw, (n_firms as f64) * q_expected, 1e-9);
    approx_eq(sol.hub_price, 200.0 - (n_firms as f64) * q_expected, 1e-9);
}

#[test]
fn audit_ols_no_intercept_uncentered_r_squared() {
    // y = 2*x + noise through the origin (no intercept column)
    let x = DenseMatrix::from_row_major(4, 1, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let y = [2.0, 4.0, 6.0, 8.0];
    let fit = OlsFit::fit(&x, &y, None, None).unwrap();
    approx_eq(fit.coefficients[0], 2.0, 1e-13);
    approx_eq(fit.r_squared, 1.0, 1e-13);
    approx_eq(fit.adj_r_squared, 1.0, 1e-13);
    assert_eq!(fit.f_statistic, None);
}

#[test]
fn audit_sfe_fringe_kink_with_forward_contracts() {
    // Two firms hitting competitive-fringe kink with forward contracts
    let firms = vec![
        SfeFirmSpec {
            id: 0,
            name: "K1".to_string(),
            cost_intercept: 20.0,
            cost_slope: 0.02,
            capacity_mw: 2_000.0,
            forward_contract_mw: 600.0,
        },
        SfeFirmSpec {
            id: 1,
            name: "K2".to_string(),
            cost_intercept: 20.0,
            cost_slope: 0.02,
            capacity_mw: 2_000.0,
            forward_contract_mw: 600.0,
        },
    ];
    let demand = SfeDemandSpec {
        demand_intercept: 1_500.0,
        demand_slope: 8.0,
        fringe_slope: 25.0,
        fringe_intercept: 40.0,
        theta_min: 0.0,
        theta_max: 200.0,
    };
    let solver = SfeSolver::new(SfeConfig::default()).unwrap();
    let sol = solver
        .solve(
            &firms,
            &demand,
            &SfeBoundaryCondition::BackwardFromCournotMax { price_min: 32.0 },
        )
        .unwrap();
    assert!(!sol.grid.is_empty());
    assert!(sol.max_foc_residual < 1e-8);
}
