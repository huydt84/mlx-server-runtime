use std::env;
use std::ffi::OsString;
use std::fs;
use std::net::{TcpListener, TcpStream};
use std::ops::{Deref, DerefMut};
use std::os::unix::fs::PermissionsExt as _;
use std::os::unix::process::ExitStatusExt as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

struct StagedCli {
    base: PathBuf,
    root: PathBuf,
    home: PathBuf,
    fake_bin: PathBuf,
    executable: PathBuf,
}

impl StagedCli {
    fn new(label: &str) -> Self {
        let base = temp_path(label);
        let root = base.join("distribution");
        let home = base.join("home");
        let fake_bin = base.join("fake-bin");
        let executable = root.join("bin/mlx-air");

        fs::create_dir_all(root.join("bin")).unwrap();
        fs::create_dir_all(root.join("config")).unwrap();
        fs::create_dir_all(root.join("licenses")).unwrap();
        fs::create_dir_all(root.join("metadata")).unwrap();
        fs::create_dir_all(root.join("python/mlx_worker")).unwrap();
        fs::create_dir_all(root.join("python/mlx_benchmark")).unwrap();
        fs::create_dir_all(&home).unwrap();
        fs::create_dir_all(&fake_bin).unwrap();

        fs::copy(env!("CARGO_BIN_EXE_mlx-air"), &executable).unwrap();
        fs::write(
            root.join("bin/mlx_runtime_gateway"),
            include_str!("fixtures/fake_benchmark_gateway.py"),
        )
        .unwrap();
        fs::set_permissions(
            root.join("bin/mlx_runtime_gateway"),
            fs::Permissions::from_mode(0o755),
        )
        .unwrap();
        fs::write(root.join("config/runtime.toml"), "[worker]\n").unwrap();
        fs::write(
            root.join("config/benchmark.toml"),
            include_str!("fixtures/load_modes.toml"),
        )
        .unwrap();
        fs::write(root.join("licenses/LICENSE"), "license").unwrap();
        fs::write(
            root.join("metadata/version.txt"),
            concat!(env!("CARGO_PKG_VERSION"), "\n"),
        )
        .unwrap();
        fs::write(
            root.join("metadata/layout.json"),
            format!(
                concat!(
                    "{{\n",
                    "  \"distribution\": \"mlx-air\",\n",
                    "  \"paths\": {{\n",
                    "    \"benchmark_config\": \"config/benchmark.toml\",\n",
                    "    \"cli\": \"bin/mlx-air\",\n",
                    "    \"gateway\": \"bin/mlx_runtime_gateway\",\n",
                    "    \"licenses\": \"licenses\",\n",
                    "    \"python_project\": \"python\",\n",
                    "    \"runtime_config\": \"config/runtime.toml\"\n",
                    "  }},\n",
                    "  \"platform\": \"darwin-arm64\",\n",
                    "  \"schema_version\": 1,\n",
                    "  \"version\": \"{}\"\n",
                    "}}\n"
                ),
                env!("CARGO_PKG_VERSION")
            ),
        )
        .unwrap();
        fs::write(
            root.join("python/pyproject.toml"),
            "[project]\nname = \"mlx-worker\"\nversion = \"0.1.0\"\nrequires-python = \">=3.10\"\n[project.optional-dependencies]\nbench = []\n",
        )
        .unwrap();
        fs::write(root.join("python/uv.lock"), "lock").unwrap();
        fs::write(root.join("python/mlx_worker/__init__.py"), "").unwrap();
        fs::write(root.join("python/mlx_benchmark/__init__.py"), "").unwrap();
        fs::write(
            root.join("python/mlx_benchmark/__main__.py"),
            include_str!("../../../../python/mlx_benchmark/__main__.py"),
        )
        .unwrap();
        fs::write(
            root.join("python/mlx_benchmark/runner.py"),
            include_str!("../../../../python/mlx_benchmark/runner.py"),
        )
        .unwrap();
        fs::write(
            root.join("python/mlx_benchmark/configuration.py"),
            include_str!("../../../../python/mlx_benchmark/configuration.py"),
        )
        .unwrap();
        fs::write(
            root.join("python/mlx_benchmark/host_guard.py"),
            include_str!("../../../../python/mlx_benchmark/host_guard.py"),
        )
        .unwrap();
        fs::write(
            root.join("python/mlx_benchmark/loadgen.py"),
            include_str!("../../../../python/mlx_benchmark/loadgen.py"),
        )
        .unwrap();
        fs::write(
            root.join("python/mlx_benchmark/prompts.py"),
            include_str!("../../../../python/mlx_benchmark/prompts.py"),
        )
        .unwrap();
        fs::write(
            root.join("python/mlx_benchmark/mail_assistant.py"),
            include_str!("../../../../python/mlx_benchmark/mail_assistant.py"),
        )
        .unwrap();
        fs::write(
            root.join("python/mlx_benchmark/images.py"),
            include_str!("../../../../python/mlx_benchmark/images.py"),
        )
        .unwrap();
        fs::write(
            root.join("python/mlx_benchmark/world_model.py"),
            include_str!("../../../../python/mlx_benchmark/world_model.py"),
        )
        .unwrap();
        fs::write(
            root.join("python/mlx_benchmark/retrieval.py"),
            include_str!("../../../../python/mlx_benchmark/retrieval.py"),
        )
        .unwrap();
        fs::write(
            root.join("python/mlx_benchmark/speech.py"),
            include_str!("../../../../python/mlx_benchmark/speech.py"),
        )
        .unwrap();
        fs::write(
            root.join("python/mlx_benchmark/vlm.py"),
            include_str!("../../../../python/mlx_benchmark/vlm.py"),
        )
        .unwrap();
        fs::write(
            root.join("python/mlx_benchmark/report.py"),
            include_str!("../../../../python/mlx_benchmark/report.py"),
        )
        .unwrap();
        fs::write(
            root.join("python/mlx_benchmark/resume.py"),
            include_str!("../../../../python/mlx_benchmark/resume.py"),
        )
        .unwrap();
        fs::write(
            root.join("python/mlx_benchmark/statistics.py"),
            include_str!("../../../../python/mlx_benchmark/statistics.py"),
        )
        .unwrap();

        let fake_uv = fake_bin.join("uv");
        fs::write(&fake_uv, fake_uv_script()).unwrap();
        fs::set_permissions(&fake_uv, fs::Permissions::from_mode(0o755)).unwrap();

        Self {
            base,
            root,
            home,
            fake_bin,
            executable,
        }
    }

    fn command(&self) -> Command {
        let mut command = Command::new(&self.executable);
        command
            .env("HOME", &self.home)
            .env("PATH", self.path())
            .env("MLX_AIR_BENCH_HOST_GUARD", "0");
        command
    }

    fn output(&self, args: &[&str]) -> Output {
        self.command().args(args).output().unwrap()
    }

    fn path(&self) -> OsString {
        let mut paths = vec![self.fake_bin.clone()];
        if let Some(current) = env::var_os("PATH") {
            paths.extend(env::split_paths(&current));
        }
        env::join_paths(paths).unwrap()
    }
}

impl Drop for StagedCli {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.base);
    }
}

/// Sends SIGTERM to a spawned process that a failing test did not reap.
struct ReapOnDrop(Child);

impl Deref for ReapOnDrop {
    type Target = Child;

    fn deref(&self) -> &Child {
        &self.0
    }
}

impl DerefMut for ReapOnDrop {
    fn deref_mut(&mut self) -> &mut Child {
        &mut self.0
    }
}

impl Drop for ReapOnDrop {
    fn drop(&mut self) {
        if matches!(self.0.try_wait(), Ok(None)) {
            unsafe { libc::kill(self.0.id() as i32, libc::SIGTERM) };
            let _ = self.0.wait();
        }
    }
}

#[test]
fn rust_delegation_reaches_python_leaf_help() {
    let staged = StagedCli::new("leaf-help");

    let output = staged.output(&["bench", "run", "--help"]);

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    assert!(stdout(&output).contains("--suite"));
}

#[test]
fn external_server_mode_requires_base_url() {
    let staged = StagedCli::new("external-requires-url");

    let output = staged.output(&[
        "bench",
        "run",
        "--suite",
        "smoke",
        "--server-mode",
        "external",
    ]);

    assert_eq!(output.status.code(), Some(2));
    assert!(stderr(&output).contains("--base-url is required with --server-mode external"));
}

#[test]
fn self_launched_server_mode_rejects_base_url() {
    let staged = StagedCli::new("self-launched-rejects-url");

    let output = staged.output(&[
        "bench",
        "run",
        "--suite",
        "smoke",
        "--base-url",
        "http://127.0.0.1:9000",
    ]);

    assert_eq!(output.status.code(), Some(2));
    assert!(stderr(&output).contains("--base-url is not valid with --server-mode self-launched"));
}

#[test]
fn delegated_uv_exit_status_becomes_cli_exit_status() {
    let staged = StagedCli::new("exit-status");

    let output = staged
        .command()
        .env("FAKE_UV_RUN_MODE", "exit-37")
        .args(["bench", "run", "--suite", "smoke"])
        .output()
        .unwrap();

    assert_eq!(output.status.code(), Some(37));
}

#[test]
fn delegated_process_receives_the_cli_signal() {
    let staged = StagedCli::new("signal");
    let ready = staged.base.join("uv-ready");
    let mut child = ReapOnDrop(
        staged
            .command()
            .env("FAKE_UV_RUN_MODE", "sleep")
            .env("FAKE_UV_READY_FILE", &ready)
            .args(["bench", "run", "--suite", "smoke"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    wait_for_file(&ready);

    let result = unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
    assert_eq!(result, 0);
    let status = child.wait().unwrap();

    assert_eq!(status.signal(), Some(libc::SIGTERM));
}

#[test]
fn missing_sibling_gateway_fails_before_uv_delegation() {
    let staged = StagedCli::new("missing-gateway");
    fs::remove_file(staged.root.join("bin/mlx_runtime_gateway")).unwrap();

    let output = staged.output(&["bench", "run", "--suite", "smoke"]);

    assert_eq!(output.status.code(), Some(10));
    assert!(stderr(&output).contains("missing sibling mlx_runtime_gateway"));
}

#[test]
fn missing_bundled_python_project_fails_before_uv_delegation() {
    let staged = StagedCli::new("missing-python-project");
    fs::remove_dir_all(staged.root.join("python")).unwrap();

    let output = staged.output(&["bench", "run", "--suite", "smoke"]);

    assert_eq!(output.status.code(), Some(10));
    assert!(stderr(&output).contains("missing bundled Python project"));
}

#[test]
fn missing_bundled_benchmark_config_fails_before_uv_delegation() {
    let staged = StagedCli::new("missing-benchmark-config");
    fs::remove_file(staged.root.join("config/benchmark.toml")).unwrap();

    let output = staged.output(&["bench", "run", "--suite", "smoke"]);

    assert_eq!(output.status.code(), Some(10));
    assert!(stderr(&output).contains("missing bundled default benchmark configuration"));
}

#[test]
fn invalid_configuration_values_report_exact_fields_before_server_startup() {
    let staged = StagedCli::new("invalid-config");
    let pid_file = staged.base.join("invalid-pids");
    let cases = [
        (
            "cache_state = \"cold\"",
            "cache_state = \"missing\"",
            "workloads.sequential_stream.cache_state",
        ),
        (
            "primary_metric = \"ttft\"",
            "primary_metric = \"furlongs\"",
            "workloads.sequential_stream.primary_metric",
        ),
        (
            "requests_per_trial = 2",
            "requests_per_trial = 0",
            "workloads.sequential_stream.requests_per_trial",
        ),
        (
            "load_mode = \"sequential\"",
            "load_mode = \"ramp\"",
            "workloads.sequential_stream.load_mode",
        ),
        (
            "output_tokens = 4\nstreaming = true",
            "streaming = true",
            "workloads.sequential_stream.output_tokens",
        ),
        (
            "profilers = [\"pipeline\"]",
            "profilers = [\"unsupported\"]",
            "diagnostics.smoke.profilers",
        ),
    ];

    for (index, (original, replacement, field)) in cases.into_iter().enumerate() {
        let invalid = staged.base.join(format!("invalid-{index}.toml"));
        fs::write(
            &invalid,
            include_str!("fixtures/load_modes.toml").replacen(original, replacement, 1),
        )
        .unwrap();
        let output = staged
            .command()
            .env("FAKE_GATEWAY_PID_FILE", &pid_file)
            .args([
                "bench",
                "run",
                "--suite",
                "smoke",
                "--benchmark-config",
                invalid.to_str().unwrap(),
            ])
            .output()
            .unwrap();

        assert_eq!(
            output.status.code(),
            Some(50),
            "stderr: {}",
            stderr(&output)
        );
        assert!(
            stderr(&output).contains(field),
            "stderr: {}",
            stderr(&output)
        );
    }
    assert!(!pid_file.exists());
}

#[test]
fn external_mode_rejects_a_multi_execution_selection() {
    let staged = StagedCli::new("external-multi-execution");
    let config = staged.base.join("external-multi-execution.toml");
    let configuration = include_str!("fixtures/load_modes.toml")
        .replacen(
            "[runtime_configurations.serial]",
            "[runtime_configurations.overlap]\nbackend = \"v1\"\nenvironment = {}\n\n[runtime_configurations.serial]",
            1,
        )
        .replace(
            "runtime_configurations = [\"serial\"]",
            "runtime_configurations = [\"serial\", \"overlap\"]",
        );
    fs::write(&config, configuration).unwrap();

    let output = staged.output(&[
        "bench",
        "run",
        "--suite",
        "smoke",
        "--server-mode",
        "external",
        "--base-url",
        "http://127.0.0.1:9",
        "--benchmark-config",
        config.to_str().unwrap(),
    ]);

    assert_eq!(output.status.code(), Some(50));
    assert!(
        stderr(&output).contains("external server mode requires exactly one declared execution"),
        "stderr: {}",
        stderr(&output)
    );
}

#[test]
fn self_launched_run_writes_exact_trials_and_reaps_process_group() {
    let staged = StagedCli::new("successful-run");
    let output_directory = staged.base.join("successful-artifacts");
    let pid_file = staged.base.join("successful-pids");

    let output = staged
        .command()
        .env("FAKE_GATEWAY_PID_FILE", &pid_file)
        .args([
            "bench",
            "run",
            "--suite",
            "smoke",
            "--output-dir",
            output_directory.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let results = read_results(&output_directory);
    assert_eq!(results["status"], "succeeded");
    assert_eq!(results["configuration"]["suite"], "smoke");
    assert_eq!(
        results["configuration"]["benchmark_config"],
        staged
            .root
            .join("config/benchmark.toml")
            .canonicalize()
            .unwrap()
            .to_str()
            .unwrap()
    );
    assert_eq!(results["configuration"]["sampling"]["seed"], 7);
    assert_eq!(
        results["configuration"]["workloads"][2]["load_mode"],
        "closed-loop"
    );
    assert_eq!(results["trials"].as_array().unwrap().len(), 3);
    assert_eq!(results["trials"][0]["request_count"], 2);
    assert_eq!(results["trials"][1]["request_count"], 3);
    assert_eq!(results["trials"][2]["request_count"], 6);
    assert_eq!(results["trials"][0]["maximum_observed_in_flight"], 1);
    assert_eq!(results["trials"][1]["maximum_observed_in_flight"], 3);
    assert_eq!(results["trials"][2]["maximum_observed_in_flight"], 2);
    let limits = &results["server"]["runtime_configuration"]["limits"];
    assert_eq!(limits["max_active_requests"], 3);
    assert_eq!(limits["max_prompt_tokens"], 288);
    assert_eq!(limits["max_completion_tokens"], 4);
    assert_eq!(
        results["trials"][0]["submission_policy"],
        "submit-one-after-previous-completes"
    );
    assert_eq!(
        results["trials"][1]["submission_policy"],
        "submit-declared-count-at-once"
    );
    assert_eq!(
        results["trials"][2]["submission_policy"],
        "replace-each-completed-request"
    );
    assert_eq!(all_requests(&results).len(), 11);
    assert!(all_requests(&results).iter().all(|request| {
        request["first_byte_monotonic_ns"].is_number()
            && request["first_token_monotonic_ns"].is_number()
            && request["final_token_monotonic_ns"].is_number()
            && request["completed_monotonic_ns"].is_number()
            && request["prompt_tokens"] == 5
            && request["completion_tokens"] == 2
            && request["total_tokens"] == 7
            && request["output_sha256"].as_str().is_some()
    }));
    assert!(results["trials"][0]["requests"]
        .as_array()
        .unwrap()
        .iter()
        .all(|request| request["streaming"] == true));
    assert!(results["trials"][1]["requests"]
        .as_array()
        .unwrap()
        .iter()
        .all(|request| request["streaming"] == false));
    assert!(output_directory.join("report.md").is_file());
    assert!(output_directory.join("logs/gateway.log").is_file());
    assert!(output_directory.join("logs/worker.log").is_file());
    assert!(!output_directory.join("diagnostics").exists());
    assert_eq!(results["diagnostics"]["status"], "not_requested");
    assert_eq!(results["processes"].as_array().unwrap().len(), 1);
    assert_eq!(results["processes"][0]["purpose"], "measurement");
    assert_eq!(
        results["processes"][0]["profiling_environment"]["MLX_RUNTIME_NATIVE_PIPELINE_PROFILE"],
        "0"
    );
    assert_eq!(
        results["processes"][0]["profiling_environment"]["MLX_RUNTIME_NATIVE_GRAPH_PROFILE"],
        "0"
    );
    assert_eq!(
        results["processes"][0]["profiling_environment"]["MLX_RUNTIME_NATIVE_METAL_CAPTURE"],
        "0"
    );
    assert_processes_reaped(&pid_file);
}

#[test]
fn cache_states_alternate_runtimes_and_record_metric_deltas() {
    let staged = StagedCli::new("cache-states");
    let output_directory = staged.base.join("cache-states-artifacts");
    let config = staged.base.join("cache-states.toml");
    fs::write(&config, include_str!("fixtures/cache_states.toml")).unwrap();

    let output = staged
        .command()
        .args([
            "bench",
            "run",
            "--suite",
            "cache_states",
            "--benchmark-config",
            config.to_str().unwrap(),
            "--output-dir",
            output_directory.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let results = read_results(&output_directory);
    assert_eq!(results["applied_order"].as_array().unwrap().len(), 2);
    assert_eq!(
        results["applied_order"][0]["runtime_configuration"],
        "serial"
    );
    assert_eq!(
        results["applied_order"][1]["runtime_configuration"],
        "overlap"
    );
    let warmups = results["warmups"].as_array().unwrap();
    assert_eq!(warmups.len(), 6);
    assert!(warmups
        .iter()
        .all(|warmup| warmup["requests"]
            .as_array()
            .unwrap()
            .iter()
            .all(|request| {
                request["prompt_name"]
                    .as_str()
                    .unwrap()
                    .starts_with("warmup-")
            })));
    assert_eq!(results["trials"].as_array().unwrap().len(), 6);
    for trial in results["trials"].as_array().unwrap() {
        assert_eq!(trial["round"], 1);
        assert!(trial["runtime_metrics"]
            .as_object()
            .unwrap()
            .contains_key("mlx_requests_total"));
        if trial["workload_name"] == "cold" {
            assert!(trial["requests"]
                .as_array()
                .unwrap()
                .iter()
                .all(|request| request["cached_tokens"] == 0));
        } else if trial["workload_name"] == "shared" {
            assert!(trial["requests"]
                .as_array()
                .unwrap()
                .iter()
                .all(|request| request["cached_tokens"] == 3));
            assert_eq!(metric_delta(trial, "mlx_prefix_cache_hits_by_backend"), 2.0);
        } else if trial["workload_name"] == "pressure" {
            assert_eq!(
                metric_delta(trial, "mlx_prefix_cache_evictions_by_backend"),
                2.0
            );
        }
    }
}

#[test]
fn statistics_summarize_trial_means_under_controlled_delays() {
    let staged = StagedCli::new("statistics");
    let output_directory = staged.base.join("statistics-artifacts");
    let config = staged.base.join("statistics.toml");
    fs::write(&config, include_str!("fixtures/statistics.toml")).unwrap();

    let output = staged
        .command()
        .args([
            "bench",
            "run",
            "--suite",
            "statistics",
            "--benchmark-config",
            config.to_str().unwrap(),
            "--output-dir",
            output_directory.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let results = read_results(&output_directory);
    let primary: Vec<_> = results["analysis"]["metrics"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|summary| summary["primary"] == true)
        .collect();
    assert_eq!(primary.len(), 3);
    assert!(primary.iter().all(|summary| {
        summary["trial_count"] == 2
            && summary["request_count"] == 4
            && summary["trial_values"].as_array().unwrap().len() == 2
    }));
    let gateway = primary
        .iter()
        .find(|summary| summary["workload"] == "gateway_latency")
        .unwrap();
    assert_eq!(gateway["better_direction"], "lower");
    assert!(gateway["mean"].as_f64().unwrap() >= 70.0);
    let prefill = primary
        .iter()
        .find(|summary| summary["workload"] == "prefill_ttft")
        .unwrap();
    assert!(prefill["mean"].as_f64().unwrap() >= 40.0);
    let decode = primary
        .iter()
        .find(|summary| summary["workload"] == "decode_tpot")
        .unwrap();
    assert!(decode["mean"].as_f64().unwrap() >= 35.0);
    assert!(prefill["request_p95"].as_f64().unwrap() >= 40.0);
    let report = fs::read_to_string(output_directory.join("report.md")).unwrap();
    assert!(report.contains("Lower ms is better"));
    assert!(report.contains("**ttft (ms)**"));
}

#[test]
fn calibration_repeats_unchanged_configuration_and_reports_variation() {
    let staged = StagedCli::new("calibration");
    let config = staged.base.join("statistics.toml");
    let pid_file = staged.base.join("calibration-pids");
    fs::write(&config, include_str!("fixtures/statistics.toml")).unwrap();

    let output = staged
        .command()
        .current_dir(&staged.base)
        .env("FAKE_GATEWAY_PID_FILE", &pid_file)
        .args([
            "bench",
            "calibrate",
            "--suite",
            "statistics",
            "--benchmark-config",
            config.to_str().unwrap(),
            "--repetitions",
            "2",
        ])
        .output()
        .unwrap();

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let result_path = PathBuf::from(stdout(&output).trim());
    let calibration_directory = result_path.parent().unwrap();
    let results = read_results(calibration_directory);
    assert_eq!(results["command"], "calibrate");
    assert_eq!(results["status"], "succeeded");
    assert_eq!(results["repetitions"]["requested"], 2);
    assert_eq!(results["repetitions"]["completed"], 2);
    assert_eq!(results["configuration"]["suite"], "statistics");
    assert_eq!(results["configuration"]["workloads"][0]["trials"], 2);
    assert_eq!(results["runs"].as_array().unwrap().len(), 2);
    assert_eq!(results["host_observations"].as_array().unwrap().len(), 4);
    assert!(results["host_observations"]
        .as_array()
        .unwrap()
        .iter()
        .all(|observation| {
            observation["thermal_state"].is_string()
                && observation["power_state"].is_string()
                && observation["memory_pressure"].is_string()
        }));
    let repeated = results["repeated_measurements"].as_array().unwrap();
    assert_eq!(repeated.len(), 3);
    assert!(repeated.iter().all(|summary| {
        summary["run_values"].as_array().unwrap().len() == 2
            && summary["max_cv_percent"] == 0.0
            && summary["unit"].is_string()
    }));
    assert!(!results["unstable_workloads"].as_array().unwrap().is_empty());
    assert!(calibration_directory.join("report.md").is_file());
    assert_processes_reaped(&pid_file);
}

#[test]
fn representative_profile_runs_after_measurement_in_separate_processes() {
    let staged = StagedCli::new("representative-profile");
    let output_directory = staged.base.join("representative-profile-artifacts");
    let config = staged.base.join("statistics.toml");
    let pid_file = staged.base.join("representative-profile-pids");
    fs::write(&config, include_str!("fixtures/statistics.toml")).unwrap();

    let output = staged
        .command()
        .env("FAKE_GATEWAY_PID_FILE", &pid_file)
        .args([
            "bench",
            "run",
            "--suite",
            "statistics",
            "--benchmark-config",
            config.to_str().unwrap(),
            "--profile",
            "representative",
            "--output-dir",
            output_directory.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let results = read_results(&output_directory);
    assert_eq!(results["status"], "succeeded");
    assert_eq!(results["diagnostics"]["status"], "succeeded");
    let attempts = results["diagnostics"]["attempts"].as_array().unwrap();
    assert_eq!(attempts.len(), 2);
    assert_eq!(attempts[0]["family"], "gateway");
    assert_eq!(attempts[1]["family"], "decode");
    assert!(attempts.iter().all(|attempt| attempt["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .all(|artifact| artifact["status"] == "succeeded")));
    let processes = results["processes"].as_array().unwrap();
    assert_eq!(processes.len(), 3);
    assert_ne!(processes[0]["pid"], processes[1]["pid"]);
    assert!(
        processes[0]["stopped_monotonic_ns"].as_u64().unwrap()
            <= processes[1]["started_monotonic_ns"].as_u64().unwrap()
    );
    assert_eq!(
        processes[0]["profiling_environment"]["MLX_RUNTIME_NATIVE_PIPELINE_PROFILE"],
        "0"
    );
    assert_eq!(
        processes[0]["profiling_environment"]["MLX_RUNTIME_NATIVE_GRAPH_PROFILE"],
        "0"
    );
    assert_eq!(
        processes[0]["profiling_environment"]["MLX_RUNTIME_NATIVE_METAL_CAPTURE"],
        "0"
    );
    assert_eq!(
        processes[1]["profiling_environment"]["MLX_RUNTIME_NATIVE_PIPELINE_PROFILE"],
        "1"
    );
    let report = fs::read_to_string(output_directory.join("report.md")).unwrap();
    assert!(report.contains("Diagnostic artifacts"));
    assert!(report.contains("pipeline-report.md"));
    assert_processes_reaped(&pid_file);
}

#[test]
fn diagnose_runs_only_the_requested_family() {
    let staged = StagedCli::new("diagnose-family");
    let output_directory = staged.base.join("diagnose-family-artifacts");
    let config = staged.base.join("statistics.toml");
    fs::write(&config, include_str!("fixtures/statistics.toml")).unwrap();
    let run = staged.output(&[
        "bench",
        "run",
        "--suite",
        "statistics",
        "--benchmark-config",
        config.to_str().unwrap(),
        "--output-dir",
        output_directory.to_str().unwrap(),
    ]);
    assert!(run.status.success(), "stderr: {}", stderr(&run));

    let result_path = output_directory.join("results.json");
    let diagnose = staged.output(&[
        "bench",
        "diagnose",
        "--result",
        result_path.to_str().unwrap(),
        "--workload-family",
        "decode",
    ]);

    assert!(diagnose.status.success(), "stderr: {}", stderr(&diagnose));
    let results = read_results(&output_directory);
    assert_eq!(results["status"], "succeeded");
    assert_eq!(results["diagnostics"]["status"], "succeeded");
    let attempts = results["diagnostics"]["attempts"].as_array().unwrap();
    assert_eq!(attempts.len(), 1);
    assert_eq!(attempts[0]["family"], "decode");
    assert_eq!(attempts[0]["profilers"], serde_json::json!(["graph"]));
    assert!(attempts[0]["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .any(|artifact| {
            artifact["kind"] == "graph-profile" && artifact["status"] == "succeeded"
        }));
}

#[test]
fn diagnose_all_runs_every_configured_family() {
    let staged = StagedCli::new("diagnose-all");
    let output_directory = staged.base.join("diagnose-all-artifacts");
    let config = staged.base.join("statistics.toml");
    fs::write(&config, include_str!("fixtures/statistics.toml")).unwrap();
    let run = staged.output(&[
        "bench",
        "run",
        "--suite",
        "statistics",
        "--benchmark-config",
        config.to_str().unwrap(),
        "--output-dir",
        output_directory.to_str().unwrap(),
    ]);
    assert!(run.status.success(), "stderr: {}", stderr(&run));

    let result_path = output_directory.join("results.json");
    let diagnose = staged.output(&[
        "bench",
        "diagnose",
        "--result",
        result_path.to_str().unwrap(),
        "--all",
    ]);

    assert!(diagnose.status.success(), "stderr: {}", stderr(&diagnose));
    let results = read_results(&output_directory);
    let attempts = results["diagnostics"]["attempts"].as_array().unwrap();
    assert_eq!(attempts.len(), 2);
    assert_eq!(attempts[0]["family"], "gateway");
    assert_eq!(attempts[1]["family"], "decode");
    assert!(attempts
        .iter()
        .all(|attempt| attempt["status"] == "succeeded"));
}

#[test]
fn diagnostic_failure_preserves_successful_measurements() {
    let staged = StagedCli::new("diagnostic-failure");
    let output_directory = staged.base.join("diagnostic-failure-artifacts");
    let config = staged.base.join("statistics.toml");
    let pid_file = staged.base.join("diagnostic-failure-pids");
    fs::write(&config, include_str!("fixtures/statistics.toml")).unwrap();

    let output = staged
        .command()
        .env("FAKE_GATEWAY_PID_FILE", &pid_file)
        .env("FAKE_GATEWAY_DIAGNOSTIC_FAILURE", "1")
        .args([
            "bench",
            "run",
            "--suite",
            "statistics",
            "--benchmark-config",
            config.to_str().unwrap(),
            "--profile",
            "representative",
            "--output-dir",
            output_directory.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert_eq!(output.status.code(), Some(50));
    let results = read_results(&output_directory);
    assert_eq!(results["status"], "succeeded");
    assert!(results["analysis"].is_object());
    assert!(!results["trials"].as_array().unwrap().is_empty());
    assert_eq!(results["diagnostics"]["status"], "failed");
    assert_eq!(results["diagnostics"]["attempts"][0]["status"], "failed");
    assert_processes_reaped(&pid_file);
}

#[test]
fn interrupted_diagnostic_preserves_measurements_and_reaps_processes() {
    let staged = StagedCli::new("diagnostic-interrupt");
    let output_directory = staged.base.join("diagnostic-interrupt-artifacts");
    let config = staged.base.join("statistics.toml");
    let pid_file = staged.base.join("diagnostic-interrupt-pids");
    let diagnostic_ready = staged.base.join("diagnostic-ready");
    fs::write(&config, include_str!("fixtures/statistics.toml")).unwrap();
    let mut child = ReapOnDrop(
        staged
            .command()
            .env("FAKE_GATEWAY_PID_FILE", &pid_file)
            .env("FAKE_GATEWAY_DIAGNOSTIC_READY_FILE", &diagnostic_ready)
            .env("FAKE_GATEWAY_DIAGNOSTIC_DELAY_SECONDS", "60")
            .args([
                "bench",
                "run",
                "--suite",
                "statistics",
                "--benchmark-config",
                config.to_str().unwrap(),
                "--profile",
                "representative",
                "--output-dir",
                output_directory.to_str().unwrap(),
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    wait_for_file(&diagnostic_ready);

    let result = unsafe { libc::kill(child.id() as i32, libc::SIGINT) };
    assert_eq!(result, 0);
    let status = child.wait().unwrap();

    assert_eq!(status.code(), Some(130));
    let results = read_results(&output_directory);
    assert_eq!(results["status"], "succeeded");
    assert_eq!(results["diagnostics"]["status"], "interrupted");
    assert_eq!(
        results["diagnostics"]["attempts"][0]["status"],
        "interrupted"
    );
    assert!(results["processes"]
        .as_array()
        .unwrap()
        .iter()
        .all(|process| process["stopped_monotonic_ns"].is_number()));
    assert_processes_reaped(&pid_file);
}

#[test]
fn repeated_runs_preserve_workload_prompt_trial_and_request_order() {
    let staged = StagedCli::new("deterministic-order");
    let first_directory = staged.base.join("first");
    let second_directory = staged.base.join("second");

    for directory in [&first_directory, &second_directory] {
        let output = staged
            .command()
            .args([
                "bench",
                "run",
                "--suite",
                "smoke",
                "--output-dir",
                directory.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(output.status.success(), "stderr: {}", stderr(&output));
    }

    let first = request_identity(&read_results(&first_directory));
    let second = request_identity(&read_results(&second_directory));
    assert_eq!(first, second);
}

#[test]
fn request_failure_preserves_measurements_and_reaps_process_group() {
    let staged = StagedCli::new("request-failure");
    let output_directory = staged.base.join("failure-artifacts");
    let pid_file = staged.base.join("failure-pids");

    let output = staged
        .command()
        .env("FAKE_GATEWAY_PID_FILE", &pid_file)
        .env("FAKE_GATEWAY_RUN_MODE", "request-failure")
        .args([
            "bench",
            "run",
            "--suite",
            "smoke",
            "--output-dir",
            output_directory.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert_eq!(output.status.code(), Some(50));
    let results = read_results(&output_directory);
    assert_eq!(results["status"], "failed");
    assert_eq!(results["failure_stage"], "measurement");
    assert_eq!(all_requests(&results).len(), 2);
    assert!(all_requests(&results)
        .iter()
        .all(|request| request["status"] == "failed"));
    assert_processes_reaped(&pid_file);
}

#[test]
fn resumed_run_measures_only_the_missing_trials() {
    let staged = StagedCli::new("resume");
    let output_directory = staged.base.join("resume-artifacts");
    let run = |extra: &[&str], fail_after: Option<&str>| {
        let mut command = staged.command();
        command.args([
            "bench",
            "run",
            "--suite",
            "smoke",
            "--output-dir",
            output_directory.to_str().unwrap(),
        ]);
        command.args(extra);
        if let Some(count) = fail_after {
            command.env("FAKE_GATEWAY_FAIL_AFTER_MEASURED_REQUESTS", count);
        }
        command.output().unwrap()
    };

    assert_eq!(run(&[], Some("2")).status.code(), Some(50));
    let failed = read_results(&output_directory);
    assert_eq!(failed["status"], "failed");
    assert_eq!(failed["trials"].as_array().unwrap().len(), 2);

    let edited = staged.base.join("edited.toml");
    fs::write(
        &edited,
        include_str!("fixtures/load_modes.toml").replace("seed = 7", "seed = 8"),
    )
    .unwrap();
    let mismatch = run(
        &["--resume", "--benchmark-config", edited.to_str().unwrap()],
        None,
    );
    assert_eq!(mismatch.status.code(), Some(50));
    assert!(stderr(&mismatch).contains("another suite or configuration"));
    assert_eq!(read_results(&output_directory), failed);

    let resumed = run(&["--resume"], None);
    assert!(resumed.status.success(), "stderr: {}", stderr(&resumed));
    let results = read_results(&output_directory);
    assert_eq!(results["status"], "succeeded");
    assert_eq!(results["trials"].as_array().unwrap().len(), 3);
    assert_eq!(results["trials"][0], failed["trials"][0]);
    assert_eq!(results["resumptions"][0]["kept_trials"], 1);
    assert_eq!(results["resumptions"][0]["dropped_trials"], 1);
    assert_eq!(results["applied_order"].as_array().unwrap().len(), 1);
    assert!(!stderr(&resumed).contains("sequential_stream trial"));

    let finished = run(&["--resume"], None);
    assert_eq!(finished.status.code(), Some(50));
    assert!(stderr(&finished).contains("already succeeded"));
}

#[test]
fn host_contention_stops_immediately_and_resumes_once_clear() {
    let staged = StagedCli::new("host-contention");
    let output_directory = staged.base.join("host-contention-artifacts");
    let pid_file = staged.base.join("host-contention-pids");

    let blocked = staged
        .command()
        .env("FAKE_GATEWAY_PID_FILE", &pid_file)
        .env("MLX_AIR_BENCH_HOST_GUARD", "1")
        .env("MLX_AIR_BENCH_MAX_LOAD_RATIO", "0.00001")
        .env("MLX_AIR_BENCH_HOST_PREFLIGHT_SECONDS", "0")
        .args([
            "bench",
            "run",
            "--suite",
            "smoke",
            "--output-dir",
            output_directory.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert_eq!(blocked.status.code(), Some(50));
    assert!(stderr(&blocked).contains("host contention detected"));
    assert!(stderr(&blocked).contains("--resume"));
    assert!(!pid_file.exists());
    let failed = read_results(&output_directory);
    assert_eq!(failed["status"], "failed");
    assert_eq!(failed["failure_stage"], "host_contention");
    assert_eq!(failed["error"]["kind"], "host_contention");
    assert_eq!(failed["processes"].as_array().unwrap().len(), 0);
    assert_eq!(
        failed["host_contention_events"].as_array().unwrap().len(),
        1
    );

    let resumed = staged
        .command()
        .env("FAKE_GATEWAY_PID_FILE", &pid_file)
        .env("MLX_AIR_BENCH_HOST_GUARD", "1")
        .env("MLX_AIR_BENCH_MAX_LOAD_RATIO", "10000")
        .env("MLX_AIR_BENCH_MIN_FREE_MEMORY_PERCENT", "0")
        .env("MLX_AIR_BENCH_MAX_SWAP_IO_MIB", "1000000")
        .env("MLX_AIR_BENCH_MAX_SWAP_USED_DELTA_MIB", "1000000")
        .env("MLX_AIR_BENCH_MAX_SWAP_RATE_MIB_S", "1000000")
        .env("MLX_AIR_BENCH_MIN_CPU_SPEED_LIMIT_PERCENT", "1")
        .env("MLX_AIR_BENCH_HOST_PREFLIGHT_SECONDS", "0")
        .args([
            "bench",
            "run",
            "--suite",
            "smoke",
            "--output-dir",
            output_directory.to_str().unwrap(),
            "--resume",
        ])
        .output()
        .unwrap();

    assert!(resumed.status.success(), "stderr: {}", stderr(&resumed));
    let results = read_results(&output_directory);
    assert_eq!(results["status"], "succeeded");
    assert_eq!(results["trials"].as_array().unwrap().len(), 3);
    assert_eq!(results["resumptions"][0]["kept_trials"], 0);
    assert_eq!(
        results["host_contention_events"].as_array().unwrap().len(),
        1
    );
    assert_processes_reaped(&pid_file);
}

#[test]
fn ambiguous_transport_failure_does_not_duplicate_an_inference_post() {
    let staged = StagedCli::new("no-duplicate-post");
    let output_directory = staged.base.join("no-duplicate-post-artifacts");
    let pid_file = staged.base.join("no-duplicate-post-pids");
    let request_count_file = staged.base.join("wire-request-count");

    let output = staged
        .command()
        .env("FAKE_GATEWAY_PID_FILE", &pid_file)
        .env("FAKE_GATEWAY_REQUEST_COUNT_FILE", &request_count_file)
        .env("FAKE_GATEWAY_RUN_MODE", "drop-first-request")
        .args([
            "bench",
            "run",
            "--suite",
            "smoke",
            "--output-dir",
            output_directory.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert_eq!(output.status.code(), Some(50));
    assert_eq!(fs::read_to_string(request_count_file).unwrap().trim(), "8");
    let results = read_results(&output_directory);
    assert_eq!(all_requests(&results).len(), 2);
    assert_processes_reaped(&pid_file);
}

#[test]
fn sigint_preserves_failure_stage_and_reaps_process_group() {
    let staged = StagedCli::new("interrupt-run");
    let output_directory = staged.base.join("interrupt-artifacts");
    let pid_file = staged.base.join("interrupt-pids");
    let mut child = ReapOnDrop(
        staged
            .command()
            .env("FAKE_GATEWAY_PID_FILE", &pid_file)
            .env("FAKE_GATEWAY_DELAY_READY", "1")
            .args([
                "bench",
                "run",
                "--suite",
                "smoke",
                "--output-dir",
                output_directory.to_str().unwrap(),
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    wait_for_file(&pid_file);

    let result = unsafe { libc::kill(child.id() as i32, libc::SIGINT) };
    assert_eq!(result, 0);
    let status = child.wait().unwrap();

    assert_eq!(status.code(), Some(130));
    let results = read_results(&output_directory);
    assert_eq!(results["status"], "interrupted");
    assert_eq!(results["failure_stage"], "readiness");
    assert!(output_directory.join("logs/gateway.log").is_file());
    assert!(output_directory.join("logs/worker.log").is_file());
    assert_processes_reaped(&pid_file);
}

#[test]
fn external_mode_records_server_identity_without_stopping_server() {
    let staged = StagedCli::new("external-server");
    let output_directory = staged.base.join("external-artifacts");
    let port = reserve_port();
    let config = staged.base.join("external.toml");
    fs::write(
        &config,
        format!(
            "[server]\nport = {port}\n[worker]\nmodel = \"mlx-community/Qwen3-4B-Instruct-2507-4bit\"\n"
        ),
    )
    .unwrap();
    let mut server = ReapOnDrop(
        Command::new(staged.root.join("bin/mlx_runtime_gateway"))
            .env("MLX_RUNTIME_CONFIG", &config)
            .env("MLX_AIR_BENCHMARK_ENABLED", "1")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    wait_for_port(port);

    let output = staged
        .command()
        .args([
            "bench",
            "run",
            "--suite",
            "smoke",
            "--server-mode",
            "external",
            "--base-url",
            &format!("http://127.0.0.1:{port}"),
            "--output-dir",
            output_directory.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    assert!(server.try_wait().unwrap().is_none());
    let results = read_results(&output_directory);
    assert_eq!(results["server"]["mode"], "external");
    assert_eq!(results["versions"]["gateway"], "0.1.0");
    unsafe { libc::kill(server.id() as i32, libc::SIGTERM) };
    assert!(server.wait().unwrap().success());
}

fn temp_path(label: &str) -> PathBuf {
    let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    env::temp_dir().join(format!(
        "mlx-air-bench-delegation-{label}-{}-{nanos}-{sequence}",
        std::process::id()
    ))
}

fn fake_uv_script() -> &'static str {
    r#"#!/bin/sh
set -eu
project=""
action=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        --directory)
            project="$2"
            shift 2
            ;;
        sync|run)
            action="$1"
            shift
            break
            ;;
        *)
            shift
            ;;
    esac
done

if [ "$action" = "sync" ]; then
    mkdir -p "$UV_PROJECT_ENVIRONMENT/bin"
    ln -sf "$(command -v python3)" "$UV_PROJECT_ENVIRONMENT/bin/python"
    exit 0
fi

case "${FAKE_UV_RUN_MODE:-python}" in
    exit-37)
        exit 37
        ;;
    sleep)
        : > "$FAKE_UV_READY_FILE"
        exec /bin/sleep 60
        ;;
esac

if [ "$1" = "python" ]; then
    shift
fi
export PYTHONPATH="$project"
exec "$UV_PROJECT_ENVIRONMENT/bin/python" "$@"
"#
}

fn wait_for_file(path: &Path) {
    let deadline = Instant::now() + Duration::from_secs(15);
    while !path.is_file() {
        assert!(Instant::now() < deadline, "timed out waiting for fake uv");
        thread::sleep(Duration::from_millis(20));
    }
}

fn reserve_port() -> u16 {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    listener.local_addr().unwrap().port()
}

fn wait_for_port(port: u16) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while TcpStream::connect(("127.0.0.1", port)).is_err() {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for port {port}"
        );
        thread::sleep(Duration::from_millis(20));
    }
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn read_results(directory: &Path) -> serde_json::Value {
    serde_json::from_slice(&fs::read(directory.join("results.json")).unwrap()).unwrap()
}

fn all_requests(results: &serde_json::Value) -> Vec<&serde_json::Value> {
    results["trials"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|trial| trial["requests"].as_array().unwrap())
        .collect()
}

fn request_identity(results: &serde_json::Value) -> Vec<(String, u64, u64, u64, u64, String)> {
    all_requests(results)
        .into_iter()
        .map(|request| {
            (
                request["workload_name"].as_str().unwrap().to_string(),
                request["trial_index"].as_u64().unwrap(),
                request["request_index"].as_u64().unwrap(),
                request["prompt_index"].as_u64().unwrap(),
                request["prompt_target_tokens"].as_u64().unwrap(),
                request["prompt_sha256"].as_str().unwrap().to_string(),
            )
        })
        .collect()
}

fn metric_delta(trial: &serde_json::Value, prefix: &str) -> f64 {
    trial["runtime_metrics"]
        .as_object()
        .unwrap()
        .iter()
        .find(|(name, _)| name.starts_with(prefix))
        .and_then(|(_, value)| value["delta"].as_f64())
        .unwrap()
}

fn assert_processes_reaped(pid_file: &Path) {
    let pids = fs::read_to_string(pid_file)
        .unwrap()
        .lines()
        .map(|line| line.parse::<i32>().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(pids.len(), 2);
    for pid in pids {
        let result = unsafe { libc::kill(pid, 0) };
        assert_eq!(result, -1, "process {pid} was not reaped");
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::ESRCH)
        );
    }
}
