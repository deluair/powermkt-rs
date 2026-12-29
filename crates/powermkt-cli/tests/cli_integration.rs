//! End-to-end integration tests for the `powermkt` zero-dependency production CLI.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_powermkt")
}

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("powermkt_cli_test_{}_{name}", std::process::id()))
}

#[test]
fn cli_demo_runs_and_prints_all_four_methods() {
    let out = Command::new(bin_path())
        .arg("demo")
        .output()
        .expect("failed to launch powermkt demo");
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
}

#[test]
fn cli_estimate_parity_and_bench_on_canonical_and_unified_csvs() {
    let fleet_csv = temp_path("fleet.csv");
    let hours_csv = temp_path("hours.csv");
    let unified_csv = temp_path("unified.csv");
    let est_out = temp_path("estimate.json");
    let par_out = temp_path("parity.json");
    let bench_out = temp_path("bench.json");

    let mut f_buf = String::from(
        "id,firm_id,firm_name,is_strategic,forward_contract_mw,capacity_mw,heat_rate,fuel_price,variable_om,efor,is_must_take\n",
    );
    for i in 0..20 {
        let fid = i % 4;
        let fc = if fid == 0 { 150.0 } else { 0.0 };
        let cap = 100.0 + 10.0 * ((i % 5) as f64);
        let hr = 7.0 + 0.4 * (i as f64);
        f_buf.push_str(&format!(
            "U{i:02},{fid},Firm{fid},true,{fc},{cap}, {hr},3.5,2.5,0.05,false\n"
        ));
    }
    fs::write(&fleet_csv, &f_buf).expect("write fleet csv");

    let mut h_buf =
        String::from("hour,gross_demand_mw,must_take_mw,net_imports_mw,observed_price\n");
    for h in 0..48 {
        let load = 1_300.0 + 700.0 * ((h as f64) * std::f64::consts::TAU / 24.0).sin().abs();
        let price = 35.0 + 0.03 * (load - 1_200.0);
        h_buf.push_str(&format!("{h},{load:.2},0.0,0.0,{price:.4}\n"));
    }
    fs::write(&hours_csv, &h_buf).expect("write hours csv");

    let mut u_buf = String::from(
        "record_type,id,firm_id,firm_name,forward_contract_mw,capacity_mw,heat_rate,fuel_price,variable_om,efor,hour,gross_demand_mw,observed_price\n",
    );
    for i in 0..10 {
        let fid = i % 3;
        u_buf.push_str(&format!(
            "unit,G{i},{fid},Gen{fid},0.0,120.0,{:.2},3.5,2.0,0.04,,,\n",
            7.2 + 0.5 * (i as f64)
        ));
    }
    for h in 0..24 {
        let load = 650.0 + 300.0 * ((h as f64) * std::f64::consts::TAU / 24.0).sin().abs();
        let price = 42.0 + 0.04 * (load - 600.0);
        u_buf.push_str(&format!("hour,,,,,,,,,,{h},{load:.2},{price:.4}\n"));
    }
    fs::write(&unified_csv, &u_buf).expect("write unified csv");

    // 1. estimate --input fleet.csv --hours hours.csv --output estimate.json --threads 2
    let est = Command::new(bin_path())
        .args([
            "estimate",
            "--input",
            fleet_csv.to_str().unwrap(),
            "--hours",
            hours_csv.to_str().unwrap(),
            "--output",
            est_out.to_str().unwrap(),
            "--threads",
            "2",
            "--draws",
            "20",
            "--bootstrap",
            "40",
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
    assert!(est_json.contains("\"linear_slopes\""));

    // 2. parity --input unified.csv --output parity.json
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
    assert!(par_json.contains("\"cournot_single_node\""));
    assert!(par_json.contains("\"cournot_lemke_ibr_price_diff\""));
    assert!(par_json.contains("\"network_3bus_parity\""));
    assert!(par_json.contains("\"sfe_parity\""));

    // 3. bench --input fleet.csv --runs 3 --threads 2 --output bench.json
    let bench = Command::new(bin_path())
        .args([
            "bench",
            "--input",
            fleet_csv.to_str().unwrap(),
            "--hours",
            hours_csv.to_str().unwrap(),
            "--runs",
            "3",
            "--threads",
            "2",
            "--draws",
            "20",
            "--bootstrap",
            "40",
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
    assert!(bench_json.contains("\"key_estimates\""));

    let _ = fs::remove_file(&fleet_csv);
    let _ = fs::remove_file(&hours_csv);
    let _ = fs::remove_file(&unified_csv);
    let _ = fs::remove_file(&est_out);
    let _ = fs::remove_file(&par_out);
    let _ = fs::remove_file(&bench_out);
}
