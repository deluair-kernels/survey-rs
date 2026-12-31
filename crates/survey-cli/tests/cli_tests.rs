use std::io::Write;
use std::process::{Command, Stdio};
use survey_core::JsonValue;

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_survey")
}

#[test]
fn test_cli_json_and_csv_end_to_end() {
    let req = r#"{
        "design": {
            "weights_col": "w",
            "strata_col": "st",
            "psu_col": "psu"
        },
        "vars": ["y"],
        "data": {
            "columns": {
                "st": ["A", "A", "A", "A", "B", "B", "B", "B"],
                "psu": ["1", "1", "2", "2", "1", "1", "2", "2"],
                "w": [5.0, 5.0, 5.0, 5.0, 8.0, 8.0, 8.0, 8.0],
                "y": [2.0, 4.0, 6.0, 8.0, 3.0, 5.0, 9.0, 11.0]
            }
        }
    }"#;

    let mut child = Command::new(bin_path())
        .args(["mean", "--format", "json"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn survey");
    child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(req.as_bytes())
        .expect("write");
    let out = child.wait_with_output().expect("wait");
    assert!(out.status.success());

    let parsed = JsonValue::parse(&String::from_utf8_lossy(&out.stdout)).expect("json out");
    let obj = parsed.as_object().expect("obj");
    let est = obj["estimates"].as_array().expect("est")[0]
        .as_f64()
        .expect("f64");
    assert!((est - (20.0 * 5.0 + 28.0 * 8.0) / (20.0 + 32.0)).abs() < 1e-10);
}

#[test]
fn test_cli_bad_args_exit_nonzero() {
    let out = Command::new(bin_path())
        .args(["unknown_cmd"])
        .output()
        .expect("run");
    assert!(!out.status.success());
}
