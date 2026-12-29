//! Comprehensive mathematical rigor, analytical parity, and empirical EIA 860/923 tests
//! for `powermkt-core`.

use std::path::Path;

use powermkt_core::{
    bfgs_minimize, bivariate_normal_cdf, brent_root, build_fleet_from_eia_csvs, chi2_cdf,
    chi2_inv_cdf, empirical_quantile_sorted, f_cdf, f_inv_cdf, format_csv, ln_gamma,
    load_fleet_csv, load_market_hours_csv, log_sum_exp, newton_raphson_system, normal_cdf,
    normal_inv_cdf, parse_csv, rk45_integrate, solve_lcp, solve_lp, student_t_cdf,
    student_t_inv_cdf, two_sided_t_pvalue, two_sided_z_pvalue, BbwConfig, BbwEstimator, BfgsConfig,
    CapacityBasis, CholeskyFactorization, CompensatedSum, ConcentrationRegime, CournotConfig,
    CournotModel, CournotSolver, CournotSolverMethod, CsrMatrix, CsvOptions, DenseMatrix,
    EiaFleetBuildConfig, Firm, Fleet, FuelType, GeneratorUnit, JsonValue, LcpConfig, LcpMethod,
    LcpProblem, LpProblem, LuFactorization, MarketHour, NetworkNode, OlsFit, OutageMode,
    PivotalAnalyzer, PivotalConfig, PowermktError, PrimeMover, QrFactorization, Rk45Config,
    SfeBoundaryCondition, SfeConfig, SfeDemandSpec, SfeFirmSpec, SfeSolver, StackTieConvention,
    SymmetricEigen, TrajectoryTermination, TransmissionLine, TransmissionNetwork, WelfordStats,
    Xoshiro256StarStar,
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

#[test]
fn linalg_factorizations_eigen_sparse_and_special_functions() {
    // 1. Neumaier compensated sum vs naive catastrophic cancellation
    let mut cs = CompensatedSum::new();
    cs.add(1.0);
    cs.add(1e100);
    cs.add(1.0);
    cs.add(-1e100);
    approx_eq(cs.total(), 2.0, 1e-14);

    // 2. Welford parallel merge matches single-pass exact sample variance
    let data = [12.5, 14.2, 18.7, 9.1, 22.4, 15.0, 11.8, 19.3];
    let mut full = WelfordStats::new();
    let mut left = WelfordStats::new();
    let mut right = WelfordStats::new();
    for (i, &x) in data.iter().enumerate() {
        full.push(x);
        if i < 4 {
            left.push(x);
        } else {
            right.push(x);
        }
    }
    left.merge(right);
    approx_eq(full.mean().unwrap(), left.mean().unwrap(), 1e-14);
    approx_eq(
        full.variance_sample().unwrap(),
        left.variance_sample().unwrap(),
        1e-13,
    );

    // 3. Log-sum-exp numerical stability
    let lse = log_sum_exp(&[1000.0, 1000.0]).unwrap();
    approx_eq(lse, 1000.0 + 2.0_f64.ln(), 1e-12);

    // 4. LU, Cholesky, QR, Symmetric Eigen, and CSR matvec
    let a = DenseMatrix::from_row_major(3, 3, vec![4.0, 1.0, 1.0, 1.0, 3.0, 0.5, 1.0, 0.5, 2.0])
        .unwrap();
    let b = vec![6.0, 4.5, 3.5]; // exact x = [1, 1, 1]
    let lu = LuFactorization::factorize(&a).unwrap();
    let x_lu = lu.solve(&b).unwrap();
    let chol = CholeskyFactorization::factorize(&a).unwrap();
    let x_ch = chol.solve(&b).unwrap();
    let qr = QrFactorization::factorize(&a).unwrap();
    let x_qr = qr.solve_least_squares(&b).unwrap();
    for i in 0..3 {
        approx_eq(x_lu[i], 1.0, 1e-13);
        approx_eq(x_ch[i], 1.0, 1e-13);
        approx_eq(x_qr[i], 1.0, 1e-13);
    }

    let eig = SymmetricEigen::compute(&a, 100, 1e-14).unwrap();
    // Trace = 4 + 3 + 2 = 9
    let trace: f64 = eig.eigenvalues.iter().sum();
    approx_eq(trace, 9.0, 1e-12);
    // Determinant = product of eigenvalues == LU determinant
    let prod: f64 = eig.eigenvalues.iter().product();
    approx_eq(prod, lu.determinant(), 1e-12);

    let csr = CsrMatrix::from_triplets(
        3,
        3,
        &[
            (0, 0, 4.0),
            (0, 1, 1.0),
            (0, 2, 1.0),
            (1, 0, 1.0),
            (1, 1, 3.0),
            (1, 2, 0.5),
            (2, 0, 1.0),
            (2, 1, 0.5),
            (2, 2, 2.0),
        ],
    )
    .unwrap();
    let y_csr = csr.mat_vec(&[1.0, 1.0, 1.0]).unwrap();
    for i in 0..3 {
        approx_eq(y_csr[i], b[i], 1e-14);
    }

    // 5. Special functions accuracy (1e-12)
    approx_eq(ln_gamma(5.0).unwrap().exp(), 24.0, 1e-12); // Gamma(5) = 4! = 24
    approx_eq(normal_cdf(0.0), 0.5, 1e-14);
    approx_eq(normal_cdf(1.959_963_984_540_054), 0.975, 1e-12);
    approx_eq(normal_inv_cdf(0.975).unwrap(), 1.959_963_984_540_054, 1e-12);
    approx_eq(two_sided_z_pvalue(1.959_963_984_540_054), 0.05, 1e-12);
    approx_eq(chi2_cdf(3.841_458_820_694_124, 1.0).unwrap(), 0.95, 1e-11);
    approx_eq(student_t_cdf(0.0, 10.0).unwrap(), 0.5, 1e-14);
    approx_eq(
        two_sided_t_pvalue(2.228_138_851_964_938_5, 10.0).unwrap(),
        0.05,
        1e-11,
    );
    approx_eq(f_cdf(1.0, 5.0, 5.0).unwrap(), 0.5, 1e-12);
    approx_eq(
        empirical_quantile_sorted(&[10.0, 20.0, 30.0, 40.0], 0.25).unwrap(),
        17.5,
        1e-14,
    );
}

#[test]
fn rng_samplers_moments_and_determinism() {
    let mut r1 = Xoshiro256StarStar::from_seed_and_stream(42, 7);
    let mut r2 = Xoshiro256StarStar::from_seed_and_stream(42, 7);
    for _ in 0..100 {
        assert_eq!(r1.next_u64(), r2.next_u64());
    }

    let mut rng = Xoshiro256StarStar::from_seed(12345);
    let mut g_stats = WelfordStats::new();
    let mut b_stats = WelfordStats::new();
    let n = 40_000;
    for _ in 0..n {
        g_stats.push(rng.gamma(2.5, 2.0).unwrap()); // mean = 5.0, var = 10.0
        b_stats.push(rng.beta(2.0, 3.0).unwrap()); // mean = 0.4
    }
    approx_eq(g_stats.mean().unwrap(), 5.0, 0.08);
    approx_eq(b_stats.mean().unwrap(), 0.4, 0.01);

    let dir = rng.dirichlet(&[2.0, 3.0, 5.0]).unwrap();
    approx_eq(dir.iter().sum(), 1.0, 1e-14);
    assert!(dir.iter().all(|&x| x > 0.0 && x < 1.0));
    assert!(rng.student_t(5.0).unwrap().is_finite());
}

#[test]
fn lcp_lemke_and_pgs_parity_on_spd_and_saddle_point() {
    // 1. SPD LCP
    let m = DenseMatrix::from_row_major(2, 2, vec![2.0, 1.0, 1.0, 2.0]).unwrap();
    let q = vec![-5.0, -4.0]; // exact z = [2, 1]
    let prob = LcpProblem { m, q };

    let s_lemke = solve_lcp(&prob, &LcpConfig::default()).unwrap();
    assert!(s_lemke.converged);
    approx_eq(s_lemke.z[0], 2.0, 1e-12);
    approx_eq(s_lemke.z[1], 1.0, 1e-12);
    assert!(s_lemke.residual < 1e-13);

    let s_pgs = solve_lcp(
        &prob,
        &LcpConfig {
            method: LcpMethod::ProjectedGaussSeidel,
            tolerance: 1e-12,
            ..LcpConfig::default()
        },
    )
    .unwrap();
    assert!(s_pgs.converged);
    approx_eq(s_pgs.z[0], 2.0, 1e-11);
    approx_eq(s_pgs.z[1], 1.0, 1e-11);

    // 2. Saddle-point monotone LCP with capacity binding (zero diagonal block)
    // Cournot duopoly: a=100, b=1, c1=[10, 20], K=[20, 50]
    // Unconstrained: q1=33.33, q2=23.33 -> firm 1 hits K1=20, then firm 2 BR = (100-20-20)/2 = 30.
    // Price = 100 - 50 = 50; lam1 = 100 - 2*20 - 30 - 10 = 20; lam2 = 0.
    let m2 = DenseMatrix::from_row_major(
        4,
        4,
        vec![
            2.0, 1.0, 1.0, 0.0, // q1
            1.0, 2.0, 0.0, 1.0, // q2
            -1.0, 0.0, 0.0, 0.0, // lam1
            0.0, -1.0, 0.0, 0.0, // lam2
        ],
    )
    .unwrap();
    let prob2 = LcpProblem {
        m: m2,
        q: vec![-90.0, -80.0, 20.0, 50.0],
    };
    let sol2_lemke = solve_lcp(&prob2, &LcpConfig::default()).unwrap();
    assert!(sol2_lemke.converged);
    approx_eq(sol2_lemke.z[0], 20.0, 1e-12);
    approx_eq(sol2_lemke.z[1], 30.0, 1e-12);
    approx_eq(sol2_lemke.z[2], 20.0, 1e-12);
    approx_eq(sol2_lemke.z[3], 0.0, 1e-12);

    let sol2_pgs = solve_lcp(
        &prob2,
        &LcpConfig {
            method: LcpMethod::ProjectedGaussSeidel,
            max_iterations: 20_000,
            tolerance: 1e-11,
            ..LcpConfig::default()
        },
    )
    .unwrap();
    assert!(sol2_pgs.converged);
    approx_eq(sol2_pgs.z[0], 20.0, 1e-10);
    approx_eq(sol2_pgs.z[1], 30.0, 1e-10);
    approx_eq(sol2_pgs.z[2], 20.0, 1e-10);
    approx_eq(sol2_pgs.z[3], 0.0, 1e-10);
}

#[test]
fn bbw_exact_accounting_identity_jensen_outages_elastic_dwl_and_parallel_determinism() {
    // 3-unit thermal stack: 100 MW @ $20, 100 MW @ $40, 100 MW @ $80
    let fleet = Fleet {
        firms: vec![
            Firm {
                id: 0,
                name: "GenA".to_string(),
                is_strategic: true,
                forward_contract_mw: 0.0,
            },
            Firm {
                id: 1,
                name: "GenB".to_string(),
                is_strategic: true,
                forward_contract_mw: 0.0,
            },
        ],
        units: vec![
            make_unit("u1", 0, 0, 100.0, 20.0, 0.0, 0.10, false),
            make_unit("u2", 0, 0, 100.0, 40.0, 0.0, 0.10, false),
            make_unit("u3", 1, 0, 100.0, 80.0, 0.0, 0.10, false),
        ],
    };

    // Hours: interior (150 MW @ obs $60), boundary (200 MW @ obs $100), scarcity (320 MW @ obs $500)
    let hours = vec![
        MarketHour::new(0, 150.0, 0.0, 0.0, 60.0),
        MarketHour::new(1, 200.0, 0.0, 0.0, 100.0),
        MarketHour::new(2, 320.0, 0.0, 0.0, 500.0),
    ];

    // 1. Deterministic full capacity exact check
    let cfg_det = BbwConfig {
        outage_mode: OutageMode::DeterministicFullCapacity,
        tie_convention: StackTieConvention::LeftLimit,
        default_price_cap: 1_000.0,
        demand_elasticity: Some(-0.5),
        bootstrap_replications: 0,
        ..BbwConfig::default()
    };
    let res = BbwEstimator::new(cfg_det)
        .unwrap()
        .estimate(&fleet, &hours)
        .unwrap();

    // Hour 0: Q=150 -> u1 (100@20) + u2 (50@40) => P_comp=40, PC=4000, IR=40*150-4000=2000, SR=0, DR=(60-40)*150=3000
    approx_eq(res.hourly[0].competitive_price, 40.0, 1e-12);
    approx_eq(res.hourly[0].production_cost, 4_000.0, 1e-12);
    approx_eq(res.hourly[0].inframarginal_rent, 2_000.0, 1e-12);
    approx_eq(res.hourly[0].scarcity_rent, 0.0, 1e-12);
    approx_eq(res.hourly[0].oligopoly_rent, 3_000.0, 1e-12);
    approx_eq(res.hourly[0].lerner_index.unwrap(), 20.0 / 60.0, 1e-12);

    // Hour 0 elastic check: eps = -0.5, P_obs = 60, Q_obs = 150.
    // At P = 40: Q_dem(40) = 150 * (40/60)^(-0.5) = 150 * sqrt(1.5) = 183.71173070873837 in [100, 200]!
    // So P* = 40, Q* = 150 * sqrt(1.5).
    // Gross utility = integral_{150}^{Q*} 60 * (q/150)^(-2) dq = 60 * 150 * (1 - 150/Q*) = 9000 * (1 - 1/sqrt(1.5))
    // Delta cost = 40 * (Q* - 150)
    let q_star_exact = 150.0 * 1.5_f64.sqrt();
    let gross_u_exact = 60.0 * 150.0 * (1.0 - 150.0 / q_star_exact);
    let dwl_exact = gross_u_exact - 40.0 * (q_star_exact - 150.0);
    approx_eq(
        res.hourly[0].elastic_competitive_price.unwrap(),
        40.0,
        1e-12,
    );
    approx_eq(
        res.hourly[0].elastic_competitive_quantity_mw.unwrap(),
        q_star_exact,
        1e-11,
    );
    approx_eq(res.hourly[0].deadweight_loss.unwrap(), dwl_exact, 1e-10);

    // Hour 2 scarcity: Q=320 > 300 => P_comp=1000, PC=100*(20+40+80)=14000, c_max=80
    // IR = 80*320 - 14000 = 11600, SR = (1000-80)*320 = 294400, DR = (500-1000)*320 = -160000
    approx_eq(res.hourly[2].competitive_price, 1_000.0, 1e-12);
    approx_eq(res.hourly[2].production_cost, 14_000.0, 1e-12);
    approx_eq(res.hourly[2].inframarginal_rent, 11_600.0, 1e-12);
    approx_eq(res.hourly[2].scarcity_rent, 294_400.0, 1e-12);
    approx_eq(res.hourly[2].oligopoly_rent, -160_000.0, 1e-12);
    assert!(res.decomposition_residual < 1e-10);

    // 2. Jensen's inequality check: near peak (250 MW), E[P_comp(Q, a)] > P_comp(Q, E[a])!
    // Derated capacity = 270 MW (90, 90, 90) -> Q=250 clears at $80 deterministically.
    // Under Bernoulli outages (10% EFOR), with prob 1 - 0.9^3 = 0.271 at least one unit is out
    // (total avail <= 200 < 250) -> price cap $1000! So E[P_comp] >> $80!
    let peak_hours: Vec<MarketHour> = (0..64)
        .map(|h| MarketHour::new(h, 250.0, 0.0, 0.0, 150.0))
        .collect();
    let det_derated = BbwEstimator::new(BbwConfig {
        outage_mode: OutageMode::DeterministicDerated,
        ..BbwConfig::default()
    })
    .unwrap()
    .estimate(&fleet, &peak_hours)
    .unwrap();
    let mc_1t = BbwEstimator::new(BbwConfig {
        outage_mode: OutageMode::MonteCarloOutages {
            num_draws: 200,
            seed: 99,
        },
        bootstrap_replications: 100,
        bootstrap_block_hours: 8,
        num_threads: 1,
        ..BbwConfig::default()
    })
    .unwrap()
    .estimate(&fleet, &peak_hours)
    .unwrap();
    let mc_4t = BbwEstimator::new(BbwConfig {
        outage_mode: OutageMode::MonteCarloOutages {
            num_draws: 200,
            seed: 99,
        },
        bootstrap_replications: 100,
        bootstrap_block_hours: 8,
        num_threads: 4,
        ..BbwConfig::default()
    })
    .unwrap()
    .estimate(&fleet, &peak_hours)
    .unwrap();

    approx_eq(det_derated.weighted_competitive_price, 80.0, 1e-12);
    assert!(mc_1t.weighted_competitive_price > 250.0); // Jensen's inequality strongly holds
                                                       // Bit-for-bit determinism across 1 vs 4 threads!
    assert_eq!(mc_1t.total_oligopoly_rent, mc_4t.total_oligopoly_rent);
    assert_eq!(
        mc_1t.bootstrap.as_ref().unwrap().oligopoly_rent_se,
        mc_4t.bootstrap.as_ref().unwrap().oligopoly_rent_se
    );
    assert!(mc_1t.decomposition_residual < 1e-8);
}

#[test]
fn pivotal_psi_rsi_tps_hhi_and_bms_lerner_exact() {
    // 4 strategic firms: capacities 400, 300, 200, 100 (total = 1000 MW).
    // HHI = 10000 * (0.16 + 0.09 + 0.04 + 0.01) = 3000 (HighlyConcentrated).
    // Firm 0 holds 250 MW forward contract -> net capacity = 150 MW.
    let fleet = Fleet {
        firms: vec![
            Firm {
                id: 0,
                name: "Big".to_string(),
                is_strategic: true,
                forward_contract_mw: 250.0,
            },
            Firm {
                id: 1,
                name: "Med".to_string(),
                is_strategic: true,
                forward_contract_mw: 0.0,
            },
            Firm {
                id: 2,
                name: "Small".to_string(),
                is_strategic: true,
                forward_contract_mw: 0.0,
            },
            Firm {
                id: 3,
                name: "Tiny".to_string(),
                is_strategic: true,
                forward_contract_mw: 0.0,
            },
        ],
        units: vec![
            make_unit("f0", 0, 0, 400.0, 25.0, 0.0, 0.0, false),
            make_unit("f1", 1, 0, 300.0, 30.0, 0.0, 0.0, false),
            make_unit("f2", 2, 0, 200.0, 35.0, 0.0, 0.0, false),
            make_unit("f3", 3, 0, 100.0, 40.0, 0.0, 0.0, false),
        ],
    };

    let hours = vec![
        MarketHour::new(0, 650.0, 0.0, 0.0, 55.0), // Firm 0 gross pivotal (600 < 650), NOT net pivotal (850 >= 650)!
        MarketHour::new(1, 750.0, 0.0, 0.0, 80.0), // Firm 0 & 1 gross pivotal; Firm 1 net pivotal (700 < 750)
        MarketHour::new(2, 0.0, 0.0, 0.0, 10.0),   // Non-positive residual demand edge case
    ];

    let cfg = PivotalConfig {
        capacity_basis: CapacityBasis::FullCapacity,
        default_demand_elasticity: Some(-0.5),
        ..PivotalConfig::default()
    };
    let summary = PivotalAnalyzer::new(cfg)
        .unwrap()
        .analyze(&fleet, &hours)
        .unwrap();

    approx_eq(summary.capacity_hhi, 3_000.0, 1e-12);
    assert_eq!(summary.positive_demand_hours, 2);
    assert_eq!(summary.non_positive_demand_hours, 1);

    // Hour 0: Q=650
    let h0 = &summary.hourly[0];
    approx_eq(h0.market_rsi.unwrap(), 600.0 / 650.0, 1e-12);
    approx_eq(h0.market_rsi_net.unwrap(), 700.0 / 650.0, 1e-12); // Firm 1 has largest net cap (300)
    approx_eq(h0.joint_k_rsi.unwrap(), 100.0 / 650.0, 1e-12); // Top 3 sum = 900, rest = 100
    assert!(h0.is_any_firm_pivotal);
    assert!(!h0.is_any_firm_pivotal_net); // Forward contract neutralized pivotality!
    assert!(h0.is_joint_k_pivotal);
    assert_eq!(h0.dominant_firm_id, Some(0));
    assert_eq!(h0.hhi_regime, ConcentrationRegime::HighlyConcentrated);
    // Cournot Lerner = HHI_norm / |eps| = 0.3 / 0.5 = 0.6
    approx_eq(h0.theoretical_cournot_lerner.unwrap(), 0.6, 1e-12);
    // BMS Lerner = (0.3 - 0.4 * (250/650)) / 0.5
    let expected_bms = (0.3 - 0.4 * (250.0 / 650.0)) / 0.5;
    approx_eq(h0.theoretical_bms_lerner.unwrap(), expected_bms, 1e-12);

    // Hour 2: non-positive demand
    assert_eq!(summary.hourly[2].market_rsi, None);
    assert!(!summary.hourly[2].is_any_firm_pivotal);
}

#[test]
fn sfe_exact_linear_benchmark_matches_rk45_ode_to_1e_9() {
    // 3 asymmetric firms: c0 = 20, c2 = [0.02, 0.05, 0.10], gamma = 8.0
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
    let linear_sol = solver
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

    assert_eq!(
        linear_sol.termination,
        TrajectoryTermination::ExactLinearBenchmark
    );
    assert!(linear_sol.max_foc_residual < 1e-12);
    assert!(linear_sol.is_monotone);

    let betas = linear_sol.linear_slopes.as_ref().unwrap();
    // Verify analytical fixed-point identity beta_i = (1 - c2_i * beta_i) * (gamma + sum_{j!=i} beta_j)
    let sum_b: f64 = betas.iter().sum();
    for i in 0..3 {
        let lhs = betas[i];
        let rhs = (1.0 - firms[i].cost_slope * betas[i]) * (demand.demand_slope + sum_b - betas[i]);
        approx_eq(lhs, rhs, 1e-13);
    }

    // 1. Integrate the nonlinear RK45(4) ODE FORWARD from p=30 -> p=80 on the strongly asymmetric
    // 3-firm linear SFE (where asymmetric modes are strongly attracting forward).
    let q_at_30: Vec<f64> = betas.iter().map(|&b| b * (30.0 - 20.0)).collect();
    let ode_fwd = solver
        .solve(
            &firms,
            &demand,
            &SfeBoundaryCondition::InitialValue {
                price_start: 30.0,
                price_end: 80.0,
                initial_quantities: q_at_30,
            },
        )
        .unwrap();

    assert_eq!(
        ode_fwd.termination,
        TrajectoryTermination::ReachedTargetPrice
    );
    assert!(ode_fwd.is_monotone);
    assert!(ode_fwd.max_foc_residual < 1e-10);

    let last = ode_fwd.grid.last().unwrap();
    approx_eq(last.price, 80.0, 1e-12);
    for i in 0..3 {
        let exact_q = betas[i] * (80.0 - 20.0);
        approx_eq(last.quantities[i], exact_q, 1e-9);
        approx_eq(last.slopes[i], betas[i], 1e-9);
    }

    // 2. Integrate BACKWARD from p=80 -> p=30 on a mildly asymmetric duopoly (bounded backward Lyapunov exponent).
    let duo_firms = vec![
        SfeFirmSpec {
            id: 0,
            name: "D1".to_string(),
            cost_intercept: 20.0,
            cost_slope: 0.02,
            capacity_mw: 100_000.0,
            forward_contract_mw: 0.0,
        },
        SfeFirmSpec {
            id: 1,
            name: "D2".to_string(),
            cost_intercept: 20.0,
            cost_slope: 0.03,
            capacity_mw: 100_000.0,
            forward_contract_mw: 0.0,
        },
    ];
    let duo_betas = solver
        .solve_linear_slopes(&[0.02, 0.03], demand.demand_slope)
        .unwrap();
    let q_duo_80: Vec<f64> = duo_betas.iter().map(|&b| b * (80.0 - 20.0)).collect();
    let ode_bwd = solver
        .solve(
            &duo_firms,
            &demand,
            &SfeBoundaryCondition::InitialValue {
                price_start: 80.0,
                price_end: 30.0,
                initial_quantities: q_duo_80,
            },
        )
        .unwrap();
    assert_eq!(
        ode_bwd.termination,
        TrajectoryTermination::ReachedTargetPrice
    );
    assert!(ode_bwd.is_monotone);
    let first = &ode_bwd.grid[0];
    approx_eq(first.price, 30.0, 1e-12);
    for i in 0..2 {
        let exact_q = duo_betas[i] * (30.0 - 20.0);
        approx_eq(first.quantities[i], exact_q, 1e-9);
        approx_eq(first.slopes[i], duo_betas[i], 1e-9);
    }

    // 3. Test Green-Newbery (1992) BackwardFromCournotMax trajectory on symmetric duopoly
    // (provably globally monotone S'(p) >= 0 all the way down from Cournot price to c_0)
    let sym_firms = vec![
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
            cost_slope: 0.02,
            capacity_mw: 100_000.0,
            forward_contract_mw: 0.0,
        },
    ];
    let gn_sol = solver
        .solve(
            &sym_firms,
            &demand,
            &SfeBoundaryCondition::BackwardFromCournotMax { price_min: 35.0 },
        )
        .unwrap();
    assert!(gn_sol.grid.len() >= 5);
    assert!(gn_sol.is_monotone);
    assert!(gn_sol.max_foc_residual < 1e-9);
    // At the top Cournot point, slopes are identically 0
    let top = gn_sol.grid.last().unwrap();
    for &sl in &top.slopes {
        approx_eq(sl, 0.0, 1e-9);
    }

    // 4. Test BackwardFromCapacityCap trajectory
    let cap_firms = vec![
        SfeFirmSpec {
            id: 0,
            name: "C1".to_string(),
            cost_intercept: 20.0,
            cost_slope: 0.02,
            capacity_mw: 300.0,
            forward_contract_mw: 0.0,
        },
        SfeFirmSpec {
            id: 1,
            name: "C2".to_string(),
            cost_intercept: 20.0,
            cost_slope: 0.02,
            capacity_mw: 300.0,
            forward_contract_mw: 0.0,
        },
    ];
    let cap_sol = solver
        .solve(
            &cap_firms,
            &demand,
            &SfeBoundaryCondition::BackwardFromCapacityCap {
                price_cap: 55.0,
                price_min: 30.0,
            },
        )
        .unwrap();
    assert!(cap_sol.grid.len() >= 5);
    assert!(cap_sol.is_monotone);
    assert!(cap_sol.max_foc_residual < 1e-9);
}

#[test]
fn cournot_ptdf_poolco_bilateral_dcopf_and_ibr_parity() {
    // 1. Classic 3-bus symmetric triangle network (equal reactances x = 0.1 on all 3 lines)
    // Exact DC power flow: injecting +1 MW at bus 1 and withdrawing -1 MW at slack bus 0 splits
    // 2/3 along direct path (1->0, i.e., -2/3 on line 0->1) and 1/3 along 2-hop path (1->2->0).
    let net_tri = TransmissionNetwork {
        nodes: vec![
            NetworkNode {
                id: 0,
                name: "Bus0".to_string(),
                demand_intercept: 100.0,
                demand_slope: 0.5,
            },
            NetworkNode {
                id: 1,
                name: "Bus1".to_string(),
                demand_intercept: 140.0,
                demand_slope: 0.5,
            },
            NetworkNode {
                id: 2,
                name: "Bus2".to_string(),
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

    let ptdf = net_tri.compute_ptdf().unwrap();
    approx_eq(ptdf.get(0, 0).unwrap(), 0.0, 1e-14);
    approx_eq(ptdf.get(0, 1).unwrap(), -2.0 / 3.0, 1e-13);
    approx_eq(ptdf.get(1, 1).unwrap(), 1.0 / 3.0, 1e-13);
    approx_eq(ptdf.get(2, 1).unwrap(), -1.0 / 3.0, 1e-13);

    // 2. Single-node Cournot parity across Lemke, PGS, and IterativeBestResponse
    let fleet_single = Fleet {
        firms: vec![
            Firm {
                id: 0,
                name: "FirmA".to_string(),
                is_strategic: true,
                forward_contract_mw: 10.0,
            },
            Firm {
                id: 1,
                name: "FirmB".to_string(),
                is_strategic: true,
                forward_contract_mw: 0.0,
            },
            Firm {
                id: 2,
                name: "FirmC".to_string(),
                is_strategic: true,
                forward_contract_mw: 5.0,
            },
        ],
        units: vec![
            make_unit("a1", 0, 0, 40.0, 15.0, 0.1, 0.0, false),
            make_unit("a2", 0, 0, 50.0, 28.0, 0.05, 0.0, false),
            make_unit("b1", 1, 0, 60.0, 20.0, 0.08, 0.0, false),
            make_unit("c1", 2, 0, 80.0, 22.0, 0.04, 0.0, false),
        ],
    };
    let net_single = TransmissionNetwork::single_node("Hub", 120.0, 0.4);

    let s_lemke = CournotSolver::new(CournotConfig {
        model: CournotModel::SingleNode,
        method: CournotSolverMethod::LcpLemke,
        ..CournotConfig::default()
    })
    .unwrap()
    .solve(&fleet_single, &net_single)
    .unwrap();

    let s_ibr = CournotSolver::new(CournotConfig {
        model: CournotModel::SingleNode,
        method: CournotSolverMethod::IterativeBestResponse,
        damping: 0.5,
        ..CournotConfig::default()
    })
    .unwrap()
    .solve(&fleet_single, &net_single)
    .unwrap();

    assert!(s_lemke.converged);
    assert!(s_ibr.converged);
    approx_eq(s_lemke.hub_price, s_ibr.hub_price, 1e-9);
    approx_eq(s_lemke.total_quantity_mw, s_ibr.total_quantity_mw, 1e-9);
    for i in 0..fleet_single.units.len() {
        approx_eq(
            s_lemke.unit_quantities_mw[i],
            s_ibr.unit_quantities_mw[i],
            1e-9,
        );
    }

    // 3. Multi-node POOLCO vs Competitive DC-OPF vs Bilateral on congested 3-bus triangle
    let fleet_tri = Fleet {
        firms: vec![
            Firm {
                id: 0,
                name: "CheapWest".to_string(),
                is_strategic: true,
                forward_contract_mw: 0.0,
            },
            Firm {
                id: 1,
                name: "EastGen".to_string(),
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
        method: CournotSolverMethod::LcpLemke,
        ..CournotConfig::default()
    })
    .unwrap()
    .solve(&fleet_tri, &net_tri)
    .unwrap();

    let comp_dcopf = CournotSolver::new(CournotConfig {
        model: CournotModel::CompetitiveDcOpf,
        method: CournotSolverMethod::LcpLemke,
        ..CournotConfig::default()
    })
    .unwrap()
    .solve(&fleet_tri, &net_tri)
    .unwrap();

    let bilateral = CournotSolver::new(CournotConfig {
        model: CournotModel::BilateralNoArbitrage,
        method: CournotSolverMethod::LcpLemke,
        ..CournotConfig::default()
    })
    .unwrap()
    .solve(&fleet_tri, &net_tri)
    .unwrap();

    assert!(poolco.converged && poolco.kkt_residual < 1e-11);
    assert!(comp_dcopf.converged && comp_dcopf.kkt_residual < 1e-11);
    assert!(bilateral.converged && bilateral.kkt_residual < 1e-11);

    // Line L01 (limit 15 MW) must be congested in DC-OPF, with positive congestion rent
    assert!(comp_dcopf.lines[0].is_congested);
    approx_eq(comp_dcopf.lines[0].flow_mw, 15.0, 1e-9);
    assert!(comp_dcopf.total_congestion_rent > 0.0);

    // Economic efficiency theorem: Competitive DC-OPF achieves strictly higher social welfare
    // and lower load-weighted price than Cournot POOLCO!
    assert!(comp_dcopf.total_welfare > poolco.total_welfare);
    assert!(comp_dcopf.load_weighted_price < poolco.load_weighted_price);
    assert!(poolco.weighted_lerner_index > 0.0);

    // Verify exact nodal balance sum_n y_n = 0 for all 3 models
    for sol in [&poolco, &comp_dcopf, &bilateral] {
        let sum_y: f64 = sol.nodes.iter().map(|n| n.net_injection_mw).sum();
        approx_eq(sum_y, 0.0, 1e-10);
    }
}

#[test]
fn csv_json_roundtrip_and_real_eia_860_923_empirical_pipeline() {
    // 1. Canonical CSV round-trip
    let csv_str = format_csv(
        &[
            "id",
            "firm_id",
            "firm_name",
            "capacity_mw",
            "heat_rate",
            "fuel_price",
            "efor",
        ],
        &[
            vec![
                "g1".into(),
                "10".into(),
                "Alpha Power, LLC".into(),
                "250.0".into(),
                "7.5".into(),
                "3.5".into(),
                "0.05".into(),
            ],
            vec![
                "g2".into(),
                "20".into(),
                "Beta Gen".into(),
                "150.0".into(),
                "10.0".into(),
                "3.5".into(),
                "0.08".into(),
            ],
        ],
    );
    let parsed = parse_csv(&csv_str, &CsvOptions::default()).unwrap();
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed.rows[0][2], "Alpha Power, LLC");

    let tmp_dir = std::env::temp_dir();
    let f_path = tmp_dir.join("powermkt_test_fleet.csv");
    let h_path = tmp_dir.join("powermkt_test_hours.csv");
    std::fs::write(&f_path, &csv_str).unwrap();
    let hours_csv = "hour,gross_demand_mw,must_take_mw,net_imports_mw,observed_price\n0,300,50,0,45.0\n1,350,50,0,65.0\n";
    std::fs::write(&h_path, hours_csv).unwrap();

    let fleet = load_fleet_csv(&f_path).unwrap();
    let hours = load_market_hours_csv(&h_path).unwrap();
    assert_eq!(fleet.firms.len(), 2);
    assert_eq!(fleet.units.len(), 2);
    assert_eq!(hours.len(), 2);
    let _ = std::fs::remove_file(&f_path);
    let _ = std::fs::remove_file(&h_path);

    let j = JsonValue::Object(vec![("ok".into(), JsonValue::Bool(true))]).to_json_string(false);
    assert_eq!(j, "{\"ok\":true}");

    // 2. Real US EIA Form 860 + Form 923 empirical test (if $REAL_DATA_DIR is present)
    let p860 = Path::new("/tmp/rust-econ-fleet/real_data/eia_form860_generators_real.csv");
    let p923 = Path::new("/tmp/rust-econ-fleet/real_data/eia_form923_gen_fuel_real.csv");
    if p860.exists() && p923.exists() {
        let eia_cfg = EiaFleetBuildConfig {
            state_filter: Some("TX".to_string()),
            max_units: Some(300),
            ..EiaFleetBuildConfig::default()
        };
        let eia_fleet = build_fleet_from_eia_csvs(p860, p923, &eia_cfg).unwrap();
        assert!(eia_fleet.units.len() > 50);
        assert!(eia_fleet.firms.len() > 5);
        assert!(eia_fleet.dispatchable_capacity_mw() > 0.0);

        // Run BBW + Pivotal + IBR Cournot on real EIA TX slice across 168 hours
        let disp_cap = eia_fleet.dispatchable_capacity_mw();
        let eia_hours: Vec<MarketHour> = (0..168)
            .map(|h| {
                let diurnal = 0.65 + 0.25 * ((h as f64) * std::f64::consts::TAU / 24.0).sin();
                let load = disp_cap * diurnal;
                MarketHour::new(h, load, 0.0, 0.0, 55.0 + 35.0 * diurnal)
            })
            .collect();

        let bbw_summary = BbwEstimator::new(BbwConfig {
            outage_mode: OutageMode::MonteCarloOutages {
                num_draws: 20,
                seed: 2026,
            },
            bootstrap_replications: 50,
            bootstrap_block_hours: 24,
            ..BbwConfig::default()
        })
        .unwrap()
        .estimate(&eia_fleet, &eia_hours)
        .unwrap();
        assert!(bbw_summary.decomposition_residual < 1e-6);
        assert!(bbw_summary.weighted_competitive_price > 0.0);

        let piv_summary = PivotalAnalyzer::new(PivotalConfig::default())
            .unwrap()
            .analyze(&eia_fleet, &eia_hours)
            .unwrap();
        assert_eq!(piv_summary.positive_demand_hours, 168);
        assert!(piv_summary.capacity_hhi > 0.0 && piv_summary.capacity_hhi <= 10_000.0);

        let cournot_sol = CournotSolver::new(CournotConfig {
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
            &TransmissionNetwork::single_node("ERCOT", 250.0, 200.0 / disp_cap.max(1.0)),
        )
        .unwrap();
        assert!(
            cournot_sol.converged,
            "kkt_res={}",
            cournot_sol.kkt_residual
        );
        assert!(cournot_sol.total_quantity_mw > 0.0);
    }
}

#[test]
fn linalg_inverse_cdfs_bivariate_normal_solvers_lp_and_ols_rigor() {
    // 1. Inverse CDF round-trips (t, chi2, F) to 1e-11
    for &(p, df) in &[(0.025, 10.0), (0.5, 5.0), (0.975, 10.0), (0.995, 30.0)] {
        let q = student_t_inv_cdf(p, df).unwrap();
        approx_eq(student_t_cdf(q, df).unwrap(), p, 1e-11);
    }
    for &(p, df) in &[(0.05, 1.0), (0.5, 4.0), (0.95, 1.0), (0.99, 12.0)] {
        let q = chi2_inv_cdf(p, df).unwrap();
        approx_eq(chi2_cdf(q, df).unwrap(), p, 1e-11);
    }
    for &(p, d1, d2) in &[(0.05, 3.0, 20.0), (0.5, 5.0, 5.0), (0.95, 4.0, 15.0)] {
        let q = f_inv_cdf(p, d1, d2).unwrap();
        approx_eq(f_cdf(q, d1, d2).unwrap(), p, 1e-11);
    }

    // 2. Bivariate normal CDF exact Sheppard identity: Phi_2(0, 0; rho) = 0.25 + asin(rho)/(2*pi)
    for &rho in &[
        -1.0_f64, -0.98, -0.95, -0.5, 0.0, 0.5, 0.90, 0.95, 0.99, 1.0,
    ] {
        let expected = 0.25 + rho.asin() / std::f64::consts::TAU;
        let actual = bivariate_normal_cdf(0.0, 0.0, rho).unwrap();
        approx_eq(actual, expected, 1e-12);
    }
    // Symmetry Phi_2(x, y; rho) == Phi_2(y, x; rho) and marginals
    for &rho in &[-0.8, 0.4, 0.96] {
        let a = bivariate_normal_cdf(0.7, -0.3, rho).unwrap();
        let b = bivariate_normal_cdf(-0.3, 0.7, rho).unwrap();
        approx_eq(a, b, 1e-13);
        let compl = bivariate_normal_cdf(0.7, 0.3, -rho).unwrap();
        approx_eq(a + compl, normal_cdf(0.7), 1e-12);
    }

    // 3. Brent 1D root finder: cos(x) - x = 0 (Dottie number)
    let root = brent_root(|x| x.cos() - x, 0.0, 1.0, 1e-13, 100).unwrap();
    approx_eq(root.cos() - root, 0.0, 1e-13);
    approx_eq(root, 0.739_085_133_215_160_7, 1e-12);

    // 4. Damped Newton-Raphson nonlinear system: x^2 + y^2 - 5 = 0, x*y - 2 = 0 -> (2, 1)
    let nr_sol = newton_raphson_system(
        |v| Ok(vec![v[0] * v[0] + v[1] * v[1] - 5.0, v[0] * v[1] - 2.0]),
        |v| DenseMatrix::from_row_major(2, 2, vec![2.0 * v[0], 2.0 * v[1], v[1], v[0]]),
        &[3.0, 0.5],
        1e-13,
        50,
    )
    .unwrap();
    approx_eq(nr_sol[0], 2.0, 1e-12);
    approx_eq(nr_sol[1], 1.0, 1e-12);

    // 5. BFGS quasi-Newton on Rosenbrock function -> (1, 1)
    let bfgs_sol = bfgs_minimize(
        |v| {
            let x = v[0];
            let y = v[1];
            let f = (1.0 - x).powi(2) + 100.0 * (y - x * x).powi(2);
            let gx = -2.0 * (1.0 - x) - 400.0 * x * (y - x * x);
            let gy = 200.0 * (y - x * x);
            Ok((f, vec![gx, gy]))
        },
        &[-1.2, 1.0],
        &BfgsConfig {
            grad_tolerance: 1e-11,
            max_iterations: 500,
            armijo_c1: 1e-4,
        },
    )
    .unwrap();
    assert!(bfgs_sol.converged);
    approx_eq(bfgs_sol.x[0], 1.0, 1e-10);
    approx_eq(bfgs_sol.x[1], 1.0, 1e-10);
    approx_eq(bfgs_sol.objective, 0.0, 1e-18);

    // 6. Generic Dormand-Prince RK45(4) on harmonic oscillator y'' = -y over full period 2*pi
    let ode_sol = rk45_integrate(
        |_t, y| Ok(vec![y[1], -y[0]]),
        0.0,
        std::f64::consts::TAU,
        &[1.0, 0.0],
        &Rk45Config::default(),
    )
    .unwrap();
    let y_end = &ode_sol.steps.last().unwrap().y;
    approx_eq(y_end[0], 1.0, 1e-10);
    approx_eq(y_end[1], 0.0, 1e-10);

    // 7. Two-Phase Simplex LP with inequalities, equalities, and bounds:
    // min -3 x1 - 2 x2 s.t. x1 + x2 <= 4, 2 x1 + x2 <= 5, x1 >= 0, x2 >= 0 -> x=(1, 3), obj=-9
    let lp = LpProblem {
        c: vec![-3.0, -2.0],
        a_ub: DenseMatrix::from_row_major(2, 2, vec![1.0, 1.0, 2.0, 1.0]).unwrap(),
        b_ub: vec![4.0, 5.0],
        a_eq: DenseMatrix::zeros(0, 2),
        b_eq: vec![],
        lower_bounds: vec![0.0, 0.0],
        upper_bounds: vec![f64::INFINITY, f64::INFINITY],
    };
    let lp_sol = solve_lp(&lp).unwrap();
    approx_eq(lp_sol.x[0], 1.0, 1e-12);
    approx_eq(lp_sol.x[1], 3.0, 1e-12);
    approx_eq(lp_sol.objective, -9.0, 1e-12);
    assert!(lp_sol.max_violation < 1e-12);

    // LP with equality constraint requiring Phase I:
    // min 20 x1 + 40 x2 s.t. x1 + x2 = 150, 0 <= x1 <= 100, 0 <= x2 <= 100 -> x=(100, 50), obj=4000
    let lp_eq = LpProblem {
        c: vec![20.0, 40.0],
        a_ub: DenseMatrix::zeros(0, 2),
        b_ub: vec![],
        a_eq: DenseMatrix::from_row_major(1, 2, vec![1.0, 1.0]).unwrap(),
        b_eq: vec![150.0],
        lower_bounds: vec![0.0, 0.0],
        upper_bounds: vec![100.0, 100.0],
    };
    let lp_eq_sol = solve_lp(&lp_eq).unwrap();
    approx_eq(lp_eq_sol.x[0], 100.0, 1e-12);
    approx_eq(lp_eq_sol.x[1], 50.0, 1e-12);
    approx_eq(lp_eq_sol.objective, 4_000.0, 1e-12);

    // 8. OlsFit exact point estimates + HC1/HAC/CR1 inference
    // y_i = 2.0 + 3.0 * x_i + e_i with symmetric residuals summing to 0 and orthogonal to x
    let xs = [-2.0, -1.0, 0.0, 1.0, 2.0, -2.0, -1.0, 0.0, 1.0, 2.0];
    let errs = [1.0, -2.0, 2.0, -2.0, 1.0, -1.0, 2.0, -2.0, 2.0, -1.0];
    let ys: Vec<f64> = xs
        .iter()
        .zip(&errs)
        .map(|(&x, &e)| 2.0 + 3.0 * x + e)
        .collect();
    let mut x_data = Vec::with_capacity(20);
    for &x in &xs {
        x_data.push(1.0);
        x_data.push(x);
    }
    let x_mat = DenseMatrix::from_row_major(10, 2, x_data).unwrap();
    let clusters = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4];
    let fit = OlsFit::fit(&x_mat, &ys, Some(2), Some(&clusters)).unwrap();
    approx_eq(fit.coefficients[0], 2.0, 1e-12);
    approx_eq(fit.coefficients[1], 3.0, 1e-12);
    assert_eq!(fit.df_resid, 8);
    assert_eq!(fit.num_clusters, Some(5));
    // Exact s^2 = sum(errs^2) / 8 = 28 / 8 = 3.5; sum(x^2) = 20 -> SE_ols(b1) = sqrt(3.5 / 20)
    approx_eq(fit.std_errors_ols[1], (3.5_f64 / 20.0).sqrt(), 1e-12);
    assert!(fit.std_errors_hc1[1] > 0.0);
    assert!(fit.std_errors_hac[1] > 0.0);
    assert!(fit.std_errors_cluster.as_ref().unwrap()[1] > 0.0);
    assert!(fit.f_statistic.unwrap() > 10.0);
    assert!(fit.f_p_value.unwrap() < 0.05);
}

#[test]
fn bbw_quadratic_stack_inference_productive_inefficiency_and_sfe_shock_clearing() {
    // 1. Piecewise-linear quadratic cost stack (c2 > 0) + productive inefficiency + inference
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
            make_unit("u0", 0, 0, 100.0, 20.0, 0.2, 0.0, false), // MC(q) = 20 + 0.2 q in [20, 40]
            make_unit("u1", 1, 0, 100.0, 30.0, 0.2, 0.0, false), // MC(q) = 30 + 0.2 q in [30, 50]
        ],
    };
    // At Q = 100 MW: equal marginal cost 20 + 0.2 q0 = 30 + 0.2 q1 with q0 + q1 = 100
    // => q0 = 75, q1 = 25, P_comp = 35.0, PC = (20*75 + 0.1*75^2) + (30*25 + 0.1*25^2) = 2062.5 + 812.5 = 2875.0
    let hours: Vec<MarketHour> = (0..48)
        .map(|h| {
            MarketHour::new(
                h,
                100.0,
                0.0,
                0.0,
                55.0 + (h % 4) as f64 + 0.5 * (h / 12) as f64,
            )
        })
        .collect();
    let est = BbwEstimator::new(BbwConfig {
        outage_mode: OutageMode::DeterministicFullCapacity,
        bootstrap_replications: 0,
        bootstrap_block_hours: 6,
        demand_elasticity: Some(-0.2),
        ..BbwConfig::default()
    })
    .unwrap();
    let res = est.estimate(&fleet, &hours).unwrap();
    approx_eq(res.hourly[0].competitive_price, 35.0, 1e-12);
    approx_eq(res.hourly[0].production_cost, 2_875.0, 1e-12);
    assert!(res.decomposition_residual < 1e-10);
    assert!(res.inference.hac_se_total_rent > 0.0);
    assert!(res.inference.cluster_se_total_rent > 0.0);
    assert!(res.inference.hac_p_value < 1e-6);
    assert!(res.inference.sign_permutation_p_value < 0.1);

    // Productive inefficiency when actual dispatch is suboptimal (q0 = 25, q1 = 75 instead of 75, 25)
    // Actual cost = (20*25 + 0.1*625) + (30*75 + 0.1*5625) = 562.5 + 2812.5 = 3375.0 => Delta PC = +500/hr
    let obs_dispatch = vec![vec![25.0, 75.0]; hours.len()];
    let ineff = est
        .estimate_productive_inefficiency(&fleet, &hours, &obs_dispatch)
        .unwrap();
    approx_eq(ineff.hourly_inefficiency[0], 500.0, 1e-11);
    approx_eq(ineff.total_dispatch_inefficiency, 500.0 * 48.0, 1e-9);

    // 2. Pivotal diagnostics (Sheffrin RSI slope + Welch + permutation + markup regression)
    let piv_hours: Vec<MarketHour> = (0..72)
        .map(|h| {
            let load = if h % 3 == 0 { 160.0 } else { 80.0 };
            let price = if h % 3 == 0 {
                120.0 + (h % 5) as f64
            } else {
                35.0 + (h % 5) as f64
            };
            MarketHour::new(h, load, 0.0, 0.0, price)
        })
        .collect();
    let piv = PivotalAnalyzer::new(PivotalConfig::default()).unwrap();
    let ps = piv.analyze(&fleet, &piv_hours).unwrap();
    assert!(ps.diagnostics.sheffrin_rsi_slope.unwrap() < 0.0); // higher RSI => lower price
    assert!(ps.diagnostics.tight_price_premium.unwrap() > 50.0);
    assert!(ps.diagnostics.welch_p_value.unwrap() < 1e-10);
    assert!(ps.diagnostics.permutation_p_value.unwrap() < 0.01);
    let mk_vec: Vec<f64> = piv_hours.iter().map(|h| h.observed_price - 30.0).collect();
    let ols_mk = piv.regress_markups_on_rsi(&ps, &mk_vec).unwrap();
    assert!(ols_mk.coefficients[1] < 0.0);

    // 3. SFE clear_at_shock exact market clearing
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
            cost_slope: 0.04,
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
    let sfe_solver = SfeSolver::new(SfeConfig::default()).unwrap();
    let sfe_sol = sfe_solver
        .solve(
            &sfe_firms,
            &sfe_demand,
            &SfeBoundaryCondition::LinearAsymmetric {
                price_min: 25.0,
                price_max: 120.0,
                num_grid_points: 20,
            },
        )
        .unwrap();
    let cleared = sfe_solver
        .clear_at_shock(&sfe_sol, &sfe_firms, &sfe_demand, 400.0)
        .unwrap();
    // Exact linear clearing: sum_i beta_i * (p - 20) = 1500 - 10*p + 400 => p* = (1900 + 20*B)/(10 + B)
    let sum_beta: f64 = sfe_sol.linear_slopes.as_ref().unwrap().iter().sum();
    let p_exact = (1_900.0 + 20.0 * sum_beta) / (10.0 + sum_beta);
    approx_eq(cleared.clearing_price, p_exact, 1e-10);
    approx_eq(
        cleared.total_quantity_mw,
        sfe_demand.net_demand(p_exact, 400.0),
        1e-9,
    );
    assert!(cleared.weighted_lerner_index > 0.0);

    // 4. Disconnected transmission network fails cleanly with SingularMatrix
    let disconnected = TransmissionNetwork {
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
    let ptdf_err = disconnected.compute_ptdf().unwrap_err();
    assert!(matches!(ptdf_err, PowermktError::SingularMatrix { .. }));
}

#[test]
fn stage3_compact_qr_8760_and_multithreaded_determinism() {
    // 1. Compact Householder QR + OlsFit on full 8,760-hour panel matches closed-form OLS to 1e-12
    let n = 8_760usize;
    let mut x_data = Vec::with_capacity(n * 2);
    let mut y_vals = Vec::with_capacity(n);
    let mut sum_x = 0.0_f64;
    let mut sum_y = 0.0_f64;
    for t in 0..n {
        let xt = 0.8
            + 0.6 * ((t as f64) * std::f64::consts::TAU / 24.0).sin()
            + 0.1 * ((t as f64) * std::f64::consts::TAU / 8_760.0).cos();
        let noise = ((t % 17) as f64 - 8.0) * 0.25;
        let yt = 110.0 - 42.5 * xt + noise;
        x_data.push(1.0);
        x_data.push(xt);
        y_vals.push(yt);
        sum_x += xt;
        sum_y += yt;
    }
    let x_bar = sum_x / (n as f64);
    let y_bar = sum_y / (n as f64);
    let mut sxx = 0.0_f64;
    let mut sxy = 0.0_f64;
    for t in 0..n {
        let dx = x_data[2 * t + 1] - x_bar;
        let dy = y_vals[t] - y_bar;
        sxx += dx * dx;
        sxy += dx * dy;
    }
    let exact_b1 = sxy / sxx;
    let exact_b0 = y_bar - exact_b1 * x_bar;

    let x_mat = DenseMatrix::from_row_major(n, 2, x_data).unwrap();
    let fit = OlsFit::fit(&x_mat, &y_vals, Some(12), None).unwrap();
    approx_eq(fit.coefficients[0], exact_b0, 1e-11);
    approx_eq(fit.coefficients[1], exact_b1, 1e-11);
    assert!(fit.std_errors_hc1[1] > 0.0);
    assert!(fit.std_errors_hac[1] > 0.0);

    // 2. Bit-for-bit determinism across 1 vs 4 threads for BBW (MC + bootstrap + inference),
    //    Pivotal (including permutation test), SFE clear_at_shocks, and Cournot scenarios.
    let fleet = Fleet {
        firms: (0..4)
            .map(|i| Firm {
                id: i,
                name: format!("F{i}"),
                is_strategic: true,
                forward_contract_mw: 40.0 * (i as f64),
            })
            .collect(),
        units: (0..20)
            .map(|i| {
                make_unit(
                    &format!("u{i}"),
                    i % 4,
                    0,
                    80.0 + 10.0 * ((i % 5) as f64),
                    18.0 + 3.5 * (i as f64),
                    0.0,
                    0.05 + 0.005 * ((i % 4) as f64),
                    false,
                )
            })
            .collect(),
    };
    let disp_cap = fleet.dispatchable_capacity_mw();
    let hours: Vec<MarketHour> = (0..192)
        .map(|h| {
            let frac = 0.50 + 0.42 * ((h as f64) * std::f64::consts::TAU / 24.0).sin().abs();
            MarketHour::new(h, disp_cap * frac, 0.0, 0.0, 35.0 + 95.0 * frac * frac)
        })
        .collect();

    let bbw_1 = BbwEstimator::new(BbwConfig {
        outage_mode: OutageMode::MonteCarloOutages {
            num_draws: 30,
            seed: 777,
        },
        bootstrap_replications: 120,
        bootstrap_block_hours: 24,
        bootstrap_seed: 888,
        num_threads: 1,
        ..BbwConfig::default()
    })
    .unwrap()
    .estimate(&fleet, &hours)
    .unwrap();
    let bbw_4 = BbwEstimator::new(BbwConfig {
        outage_mode: OutageMode::MonteCarloOutages {
            num_draws: 30,
            seed: 777,
        },
        bootstrap_replications: 120,
        bootstrap_block_hours: 24,
        bootstrap_seed: 888,
        num_threads: 4,
        ..BbwConfig::default()
    })
    .unwrap()
    .estimate(&fleet, &hours)
    .unwrap();
    assert_eq!(bbw_1.total_oligopoly_rent, bbw_4.total_oligopoly_rent);
    assert_eq!(
        bbw_1.inference.sign_permutation_p_value,
        bbw_4.inference.sign_permutation_p_value
    );
    assert_eq!(
        bbw_1.bootstrap.as_ref().unwrap().oligopoly_rent_se,
        bbw_4.bootstrap.as_ref().unwrap().oligopoly_rent_se
    );

    let piv_1 = PivotalAnalyzer::new(PivotalConfig {
        num_threads: 1,
        ..PivotalConfig::default()
    })
    .unwrap()
    .analyze(&fleet, &hours)
    .unwrap();
    let piv_4 = PivotalAnalyzer::new(PivotalConfig {
        num_threads: 4,
        ..PivotalConfig::default()
    })
    .unwrap()
    .analyze(&fleet, &hours)
    .unwrap();
    assert_eq!(piv_1.mean_market_rsi, piv_4.mean_market_rsi);
    assert_eq!(
        piv_1.diagnostics.permutation_p_value,
        piv_4.diagnostics.permutation_p_value
    );

    // 3. Verify DeterministicStepPrefix fast path matches custom-multiplier fallback to 1e-12
    //    across LeftLimit, Midpoint, RightLimit and elastic DWL.
    for tie in [
        StackTieConvention::LeftLimit,
        StackTieConvention::Midpoint,
        StackTieConvention::RightLimit,
    ] {
        let mut h_custom = hours.clone();
        // Setting carbon_price_override = Some(0.0) bypasses `det_prefix` while keeping exact same c1.
        for h in &mut h_custom {
            h.carbon_price_override = Some(0.0);
        }
        let est = BbwEstimator::new(BbwConfig {
            outage_mode: OutageMode::DeterministicDerated,
            tie_convention: tie,
            demand_elasticity: Some(-0.25),
            bootstrap_replications: 0,
            num_threads: 2,
            ..BbwConfig::default()
        })
        .unwrap();
        let fast = est.estimate(&fleet, &hours).unwrap();
        let slow = est.estimate(&fleet, &h_custom).unwrap();
        approx_eq(
            fast.total_production_cost,
            slow.total_production_cost,
            1e-10,
        );
        approx_eq(fast.total_oligopoly_rent, slow.total_oligopoly_rent, 1e-10);
        approx_eq(
            fast.total_deadweight_loss.unwrap(),
            slow.total_deadweight_loss.unwrap(),
            1e-8,
        );
    }

    // 4. Parallel SFE shock clearing & parallel Cournot demand scenarios determinism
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
    let sfe_solver = SfeSolver::new(SfeConfig::default()).unwrap();
    let sfe_sol = sfe_solver
        .solve(
            &sfe_firms,
            &sfe_demand,
            &SfeBoundaryCondition::LinearAsymmetric {
                price_min: 25.0,
                price_max: 120.0,
                num_grid_points: 20,
            },
        )
        .unwrap();
    let thetas: Vec<f64> = (0..64).map(|k| 50.0 + 10.0 * (k as f64)).collect();
    let s1 = sfe_solver
        .clear_at_shocks(&sfe_sol, &sfe_firms, &sfe_demand, &thetas, 1)
        .unwrap();
    let s4 = sfe_solver
        .clear_at_shocks(&sfe_sol, &sfe_firms, &sfe_demand, &thetas, 4)
        .unwrap();
    assert_eq!(s1, s4);

    let crn_solver = CournotSolver::new(CournotConfig {
        model: CournotModel::SingleNode,
        method: CournotSolverMethod::IterativeBestResponse,
        tolerance: 1e-10,
        ..CournotConfig::default()
    })
    .unwrap();
    let net = TransmissionNetwork::single_node("Hub", 220.0, 200.0 / disp_cap);
    let mults = [0.85, 0.95, 1.0, 1.05, 1.15, 1.25, 1.35, 1.45];
    let c1 = crn_solver
        .solve_demand_scenarios(&fleet, &net, &mults, 1)
        .unwrap();
    let c4 = crn_solver
        .solve_demand_scenarios(&fleet, &net, &mults, 4)
        .unwrap();
    assert_eq!(c1, c4);
}
