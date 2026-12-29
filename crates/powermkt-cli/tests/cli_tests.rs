//! Stage 6 CLI integration tests verifying `demo`, `estimate`, `parity`, `bench`,
//! domain subcommands (`bbw`, `pivotal`, `sfe`, `cournot`, `info`, `version`),
//! and invalid-argument error exit codes.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_powermkt")
}

fn temp_path(tag: &str, name: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "powermkt_cli6_{}_{}_{name}",
        std::process::id(),
        tag
    ))
}

fn write_sample_inputs(tag: &str) -> (PathBuf, PathBuf, PathBuf) {
    let fleet_csv = temp_path(tag, "fleet.csv");
    let hours_csv = temp_path(tag, "hours.csv");
    let unified_csv = temp_path(tag, "unified.csv");

    let mut f_buf = String::from(
        "id,firm_id,firm_name,is_strategic,forward_contract_mw,capacity_mw,heat_rate,fuel_price,variable_om,efor,is_must_take\n",
    );
    for i in 0..16 {
        let fid = i % 4;
        let fc = if fid == 0 { 120.0 } else { 0.0 };
        let cap = 100.0 + 10.0 * ((i % 4) as f64);
        let hr = 7.0 + 0.45 * (i as f64);
        f_buf.push_str(&format!(
            "U{i:02},{fid},Firm{fid},true,{fc},{cap},{hr},3.5,2.5,0.05,false\n"
        ));
    }
    fs::write(&fleet_csv, &f_buf).expect("write fleet csv");

    let mut h_buf =
        String::from("hour,gross_demand_mw,must_take_mw,net_imports_mw,observed_price\n");
    for h in 0..48 {
        let load = 1_050.0 + 500.0 * ((h as f64) * std::f64::consts::TAU / 24.0).sin().abs();
        let price = 38.0 + 0.03 * (load - 1_000.0);
        h_buf.push_str(&format!("{h},{load:.2},0.0,0.0,{price:.4}\n"));
    }
    fs::write(&hours_csv, &h_buf).expect("write hours csv");

    let mut u_buf = String::from(
        "record_type,id,firm_id,firm_name,forward_contract_mw,capacity_mw,heat_rate,fuel_price,variable_om,efor,hour,gross_demand_mw,observed_price\n",
    );
    for i in 0..8 {
        let fid = i % 3;
        u_buf.push_str(&format!(
            "unit,G{i},{fid},Gen{fid},0.0,120.0,{:.2},3.5,2.0,0.04,,,\n",
            7.2 + 0.6 * (i as f64)
        ));
    }
    for h in 0..24 {
        let load = 520.0 + 250.0 * ((h as f64) * std::f64::consts::TAU / 24.0).sin().abs();
        let price = 42.0 + 0.04 * (load - 500.0);
        u_buf.push_str(&format!("hour,,,,,,,,,,{h},{load:.2},{price:.4}\n"));
    }
    fs::write(&unified_csv, &u_buf).expect("write unified csv");

    (fleet_csv, hours_csv, unified_csv)
}

#[test]
fn cli_demo_command_succeeds_and_reports_all_models() {
    let out = Command::new(bin_path())
        .args(["demo", "--threads", "2"])
        .output()
        .expect("launch powermkt demo");
    assert!(
        out.status.success(),
        "demo failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("BBW (2002)"));
    assert!(stdout.contains("Pivotal Supplier"));
    assert!(stdout.contains("Asymmetric SFE ODE"));
    assert!(stdout.contains("Cournot-Nash"));
    assert!(stdout.contains("Threads: 2"));
}

#[test]
fn cli_estimate_parity_and_bench_commands_end_to_end() {
    let (fleet_csv, hours_csv, unified_csv) = write_sample_inputs("epb");
    let est_out = temp_path("epb", "estimate.json");
    let par_out = temp_path("epb", "parity.json");
    let bench_out = temp_path("epb", "bench.json");

    // 1. estimate
    let est = Command::new(bin_path())
        .args([
            "estimate",
            "--input",
            fleet_csv.to_str().unwrap(),
            "--hours",
            hours_csv.to_str().unwrap(),
            "--threads",
            "2",
            "--draws",
            "15",
            "--bootstrap",
            "30",
            "--output",
            est_out.to_str().unwrap(),
        ])
        .output()
        .expect("run estimate");
    assert!(
        est.status.success(),
        "estimate failed: {}",
        String::from_utf8_lossy(&est.stderr)
    );
    let est_json = fs::read_to_string(&est_out).expect("read estimate json");
    assert!(est_json.contains("\"command\": \"estimate\""));
    assert!(est_json.contains("\"elapsed_ms\""));
    assert!(est_json.contains("\"weighted_competitive_price\""));
    assert!(est_json.contains("\"mean_market_rsi\""));
    assert!(est_json.contains("\"hub_price\""));

    // 2. parity
    let par = Command::new(bin_path())
        .args([
            "parity",
            "--input",
            unified_csv.to_str().unwrap(),
            "--output",
            par_out.to_str().unwrap(),
        ])
        .output()
        .expect("run parity");
    assert!(
        par.status.success(),
        "parity failed: {}",
        String::from_utf8_lossy(&par.stderr)
    );
    let par_json = fs::read_to_string(&par_out).expect("read parity json");
    assert!(par_json.contains("\"command\": \"parity\""));
    assert!(par_json.contains("\"bbw_full_capacity\""));
    assert!(par_json.contains("\"pivotal_full_capacity\""));
    assert!(par_json.contains("\"cournot_lemke_ibr_price_diff\""));
    assert!(par_json.contains("\"network_3bus_parity\""));
    assert!(par_json.contains("\"sfe_parity\""));

    // 3. bench
    let bench = Command::new(bin_path())
        .args([
            "bench",
            "--input",
            fleet_csv.to_str().unwrap(),
            "--hours",
            hours_csv.to_str().unwrap(),
            "--runs",
            "2",
            "--threads",
            "2",
            "--draws",
            "15",
            "--bootstrap",
            "30",
            "--output",
            bench_out.to_str().unwrap(),
        ])
        .output()
        .expect("run bench");
    assert!(
        bench.status.success(),
        "bench failed: {}",
        String::from_utf8_lossy(&bench.stderr)
    );
    let bench_json = fs::read_to_string(&bench_out).expect("read bench json");
    assert!(bench_json.contains("\"command\": \"bench\""));
    assert!(bench_json.contains("\"cold_ms\""));
    assert!(bench_json.contains("\"median_ms\""));
    assert!(bench_json.contains("\"scale_ms_median\""));
    assert!(bench_json.contains("\"threads_scaling\""));
    assert!(bench_json.contains("\"warm_runs_ms\""));

    let _ = fs::remove_file(&fleet_csv);
    let _ = fs::remove_file(&hours_csv);
    let _ = fs::remove_file(&unified_csv);
    let _ = fs::remove_file(&est_out);
    let _ = fs::remove_file(&par_out);
    let _ = fs::remove_file(&bench_out);
}

#[test]
fn cli_domain_subcommands_and_metadata_commands() {
    let (fleet_csv, hours_csv, unified_csv) = write_sample_inputs("dom");

    let info = Command::new(bin_path())
        .arg("info")
        .output()
        .expect("run info");
    assert!(info.status.success());
    assert!(String::from_utf8_lossy(&info.stdout).contains("\"name\": \"powermkt\""));

    let ver = Command::new(bin_path())
        .arg("--version")
        .output()
        .expect("run version");
    assert!(ver.status.success());
    assert!(String::from_utf8_lossy(&ver.stdout).contains("powermkt"));

    let bbw = Command::new(bin_path())
        .args([
            "bbw",
            "--fleet",
            fleet_csv.to_str().unwrap(),
            "--hours",
            hours_csv.to_str().unwrap(),
            "--draws",
            "0",
        ])
        .output()
        .expect("run bbw");
    assert!(
        bbw.status.success(),
        "{}",
        String::from_utf8_lossy(&bbw.stderr)
    );
    assert!(String::from_utf8_lossy(&bbw.stdout).contains("\"command\": \"bbw\""));

    let piv = Command::new(bin_path())
        .args([
            "pivotal",
            "--fleet",
            fleet_csv.to_str().unwrap(),
            "--hours",
            hours_csv.to_str().unwrap(),
            "--basis",
            "full",
        ])
        .output()
        .expect("run pivotal");
    assert!(
        piv.status.success(),
        "{}",
        String::from_utf8_lossy(&piv.stderr)
    );
    assert!(String::from_utf8_lossy(&piv.stdout).contains("\"command\": \"pivotal\""));

    let sfe = Command::new(bin_path())
        .args([
            "sfe",
            "--cost-slopes",
            "0.02,0.05,0.10",
            "--demand-slope",
            "8.0",
        ])
        .output()
        .expect("run sfe");
    assert!(
        sfe.status.success(),
        "{}",
        String::from_utf8_lossy(&sfe.stderr)
    );
    assert!(String::from_utf8_lossy(&sfe.stdout).contains("\"linear_slopes\""));

    let crn = Command::new(bin_path())
        .args([
            "cournot",
            "--fleet",
            fleet_csv.to_str().unwrap(),
            "--model",
            "single",
            "--method",
            "lemke",
        ])
        .output()
        .expect("run cournot");
    assert!(
        crn.status.success(),
        "{}",
        String::from_utf8_lossy(&crn.stderr)
    );
    assert!(String::from_utf8_lossy(&crn.stdout).contains("\"command\": \"cournot\""));

    let _ = fs::remove_file(&fleet_csv);
    let _ = fs::remove_file(&hours_csv);
    let _ = fs::remove_file(&unified_csv);
}

#[test]
fn cli_invalid_arguments_return_nonzero_exit_codes() {
    let (fleet_csv, hours_csv, unified_csv) = write_sample_inputs("err");

    let cases: Vec<Vec<&str>> = vec![
        vec!["unknown_subcommand"],
        vec!["estimate"],
        vec![
            "estimate",
            "--input",
            "/tmp/definitely_missing_powermkt_input_xyz.csv",
        ],
        vec![
            "estimate",
            "--input",
            fleet_csv.to_str().unwrap(),
            "--hours",
            hours_csv.to_str().unwrap(),
            "--threads",
            "not_an_int",
        ],
        vec![
            "estimate",
            "--input",
            fleet_csv.to_str().unwrap(),
            "--hours",
            hours_csv.to_str().unwrap(),
            "--elasticity",
            "0.5",
        ],
        vec!["parity"],
        vec!["bench", "--runs", "bad_runs"],
        vec!["bbw", "--fleet", fleet_csv.to_str().unwrap()],
        vec![
            "pivotal",
            "--fleet",
            fleet_csv.to_str().unwrap(),
            "--hours",
            hours_csv.to_str().unwrap(),
            "--basis",
            "invalid_basis",
        ],
        vec!["sfe", "--cost-slopes", "0.02,not_a_float"],
        vec![
            "cournot",
            "--fleet",
            fleet_csv.to_str().unwrap(),
            "--model",
            "invalid_model",
        ],
        vec![
            "cournot",
            "--fleet",
            fleet_csv.to_str().unwrap(),
            "--method",
            "invalid_method",
        ],
    ];

    for args in cases {
        let out = Command::new(bin_path())
            .args(&args)
            .output()
            .expect("launch powermkt invalid case");
        assert!(
            !out.status.success(),
            "expected failure for args {:?}, but exited with 0",
            args
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("error:"),
            "expected `error:` on stderr for args {:?}, got: `{stderr}`",
            args
        );
    }

    let _ = fs::remove_file(&fleet_csv);
    let _ = fs::remove_file(&hours_csv);
    let _ = fs::remove_file(&unified_csv);
}
