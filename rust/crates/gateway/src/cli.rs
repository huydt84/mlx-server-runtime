//! Parser and dispatch for the public `mlx-air` CLI.

use crate::benchmark::{
    ensure_benchmark_environment, python_tool_command, BENCHMARK_MODULE, PROFILE_MODULE,
};
use crate::command_runner::{CommandRunner, ProcessCommandRunner};
use crate::configuration::{resolve_runtime_config, CliConfigOverrides};
use crate::distribution::{ApplicationPaths, DistributionPaths};
use crate::doctor::{run_doctor, DoctorReport, PlatformInfo};
use crate::environment::{ensure_runtime_environment, select_runtime_environment};
use crate::instances::{
    HttpReadinessProbe, InstanceError, InstanceErrorKind, InstanceManager, StartResult,
};
use crate::{BackendKind, GatewayError};
use clap::error::ErrorKind;
use clap::{Args, Parser, Subcommand, ValueEnum};
use std::ffi::OsString;
use std::io::Write as _;
use std::path::PathBuf;
use std::process;

/// Stable process exit categories used by `mlx-air` commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ExitCode {
    /// The command completed or terminated normally.
    NormalTermination = 0,
    /// Command-line arguments were invalid.
    InvalidArguments = 2,
    /// Runtime or benchmark environment setup failed.
    EnvironmentSetupFailure = 10,
    /// Serving failed during startup or readiness checks.
    ServingStartupOrReadinessFailure = 20,
    /// An instance name or port conflicts with existing state.
    InstanceNameOrPortConflict = 30,
    /// A `launchd` operation failed.
    LaunchdFailure = 40,
    /// Benchmark setup or execution failed.
    BenchmarkExecutionFailure = 50,
}

impl From<ExitCode> for process::ExitCode {
    fn from(value: ExitCode) -> Self {
        Self::from(value as u8)
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "mlx-air",
    version,
    about = "Native MLX model serving and benchmarking",
    disable_help_subcommand = true
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Serve a model through the OpenAI-compatible HTTP API.
    Serve(ServeArgs),
    /// List managed model-server instances.
    Ps,
    /// Follow logs for a managed instance.
    Attach {
        /// Managed instance name.
        name: String,
    },
    /// Stop a managed instance.
    Stop {
        /// Managed instance name.
        name: String,
    },
    /// Check platform and runtime dependencies.
    Doctor(DoctorArgs),
    /// Print the MLX Air version.
    Version,
    /// Print root or command help.
    Help {
        /// Command whose help should be displayed.
        #[arg(value_enum)]
        command: Option<HelpTopic>,
    },
    /// Run benchmarks and benchmark diagnostics.
    Bench {
        #[command(subcommand)]
        command: Option<BenchCommand>,
    },
    /// Capture, view, and compare inference-pipeline profiles.
    #[command(visible_alias = "profiler")]
    Profile {
        #[command(subcommand)]
        command: Option<ProfileCommand>,
    },
}

#[derive(Debug, Args)]
struct ServeArgs {
    /// Model identifier or local model path. A chat model serves chat
    /// completions; a Whisper or Supertonic 3 model serves only its audio
    /// endpoints.
    #[arg(long)]
    model: Option<String>,
    /// Whisper speech-to-text model identifier or local path served next to a
    /// chat model by `/v1/audio/transcriptions` and `/v1/audio/translations`.
    #[arg(long, value_name = "MODEL")]
    transcription_model: Option<String>,
    /// Drafter checkpoint for speculative decoding: a model identifier or
    /// local path. Off unless set; native-mlx only.
    #[arg(long, value_name = "MODEL")]
    drafter: Option<String>,
    /// Runtime configuration file.
    #[arg(long)]
    config: Option<PathBuf>,
    /// Worker backend.
    #[arg(long, value_enum)]
    backend: Option<Backend>,
    /// HTTP listen port.
    #[arg(long)]
    port: Option<u16>,
    /// Fraction (0, 1] of the Metal recommended working set for weights,
    /// activations, and the KV cache together. The KV pool gets what is left
    /// after the weights and activation reserve.
    #[arg(long, value_name = "FRACTION", value_parser = parse_memory_utilization)]
    memory_utilization: Option<f32>,
    /// Absolute KV cache pool size, such as `4GiB` or `512MiB`; overrides
    /// `--memory-utilization` for the pool.
    #[arg(long, value_name = "SIZE", value_parser = crate::parse_byte_size)]
    kv_cache_memory: Option<u64>,
    /// Tool-call format of the text model: `auto` infers it from the
    /// checkpoint, `none` rejects requests with tools, and a parser name such
    /// as `json_tools`, `qwen3_coder`, `pythonic` or `inkling2` selects it.
    #[arg(long, value_name = "PARSER")]
    tool_call_parser: Option<String>,
    /// Start a managed detached instance.
    #[arg(long, requires_all = ["name", "port"])]
    detach: bool,
    /// Managed instance name; valid only with `--detach`.
    #[arg(long, requires = "detach")]
    name: Option<String>,
}

#[derive(Debug, Default, Args)]
struct DoctorArgs {
    /// Runtime configuration file whose listen port is checked.
    #[arg(long)]
    config: Option<PathBuf>,
    /// HTTP port to check instead of the configured one.
    #[arg(long)]
    port: Option<u16>,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Backend {
    V1,
    NativeMlx,
}

impl From<Backend> for BackendKind {
    fn from(value: Backend) -> Self {
        match value {
            Backend::V1 => Self::V1,
            Backend::NativeMlx => Self::NativeMlx,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum HelpTopic {
    Serve,
    Ps,
    Attach,
    Stop,
    Doctor,
    Version,
    Help,
    Bench,
    Profile,
}

impl HelpTopic {
    fn as_str(self) -> &'static str {
        match self {
            Self::Serve => "serve",
            Self::Ps => "ps",
            Self::Attach => "attach",
            Self::Stop => "stop",
            Self::Doctor => "doctor",
            Self::Version => "version",
            Self::Help => "help",
            Self::Bench => "bench",
            Self::Profile => "profile",
        }
    }
}

#[derive(Debug, Subcommand)]
enum BenchCommand {
    /// Run a benchmark suite.
    #[command(disable_help_flag = true)]
    Run(BenchmarkArgs),
    /// Collect diagnostics for an existing benchmark result.
    #[command(disable_help_flag = true)]
    Diagnose(BenchmarkArgs),
    /// Calibrate benchmark repetition counts.
    #[command(disable_help_flag = true)]
    Calibrate(BenchmarkArgs),
    /// Compare metrics and output parity between two benchmark runs.
    #[command(disable_help_flag = true)]
    Compare(BenchmarkArgs),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BenchmarkAction {
    Run,
    Diagnose,
    Calibrate,
    Compare,
}

impl BenchmarkAction {
    fn as_str(self) -> &'static str {
        match self {
            Self::Run => "run",
            Self::Diagnose => "diagnose",
            Self::Calibrate => "calibrate",
            Self::Compare => "compare",
        }
    }
}

#[derive(Debug, Subcommand)]
enum ProfileCommand {
    /// Serve a model with profiling enabled and profile bounded requests.
    #[command(disable_help_flag = true)]
    Run(BenchmarkArgs),
    /// Build the interactive HTML view for an existing profile.
    #[command(disable_help_flag = true)]
    View(BenchmarkArgs),
    /// Compare per-stage time between a baseline and a candidate profile.
    #[command(disable_help_flag = true)]
    Compare(BenchmarkArgs),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProfileAction {
    Run,
    View,
    Compare,
}

impl ProfileAction {
    fn as_str(self) -> &'static str {
        match self {
            Self::Run => "run",
            Self::View => "view",
            Self::Compare => "compare",
        }
    }
}

#[derive(Debug, Args)]
struct BenchmarkArgs {
    /// Arguments forwarded unchanged to the benchmark implementation.
    #[arg(
        value_name = "ARG",
        trailing_var_arg = true,
        allow_hyphen_values = true
    )]
    args: Vec<OsString>,
}

struct CliOutput {
    code: ExitCode,
    stdout: String,
    stderr: String,
}

impl CliOutput {
    fn stdout(code: ExitCode, stdout: String) -> Self {
        Self {
            code,
            stdout,
            stderr: String::new(),
        }
    }

    fn stderr(code: ExitCode, stderr: String) -> Self {
        Self {
            code,
            stdout: String::new(),
            stderr,
        }
    }
}

/// Parses and dispatches the public CLI using the current process arguments.
pub fn main_entry() -> process::ExitCode {
    let output = execute(std::env::args_os(), &ProductionRuntime);
    let mut stdout = std::io::stdout().lock();
    let mut stderr = std::io::stderr().lock();
    let _ = stdout.write_all(output.stdout.as_bytes());
    let _ = stderr.write_all(output.stderr.as_bytes());
    output.code.into()
}

fn execute<I, T>(args: I, runtime: &dyn RuntimeOperations) -> CliOutput
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    match Cli::try_parse_from(args) {
        Ok(cli) => dispatch(cli, runtime),
        Err(error) => clap_output(error),
    }
}

fn dispatch(cli: Cli, runtime: &dyn RuntimeOperations) -> CliOutput {
    match cli.command {
        None => help_output(None),
        Some(Command::Help { command }) => help_output(command.map(HelpTopic::as_str)),
        Some(Command::Bench { command: None }) => help_output(Some("bench")),
        Some(Command::Profile { command: None }) => help_output(Some("profile")),
        Some(Command::Version) => CliOutput::stdout(
            ExitCode::NormalTermination,
            format!("mlx-air {}\n", env!("CARGO_PKG_VERSION")),
        ),
        Some(Command::Serve(args)) if args.detach => match runtime.serve_detached(&args) {
            Ok(result) => CliOutput::stdout(ExitCode::NormalTermination, result.render()),
            Err(failure) => {
                CliOutput::stderr(failure.code, format!("error: {}\n", failure.message))
            }
        },
        Some(Command::Serve(args)) => match runtime.serve(&args) {
            Ok(()) => CliOutput::stdout(ExitCode::NormalTermination, String::new()),
            Err(failure) => {
                CliOutput::stderr(failure.code, format!("error: {}\n", failure.message))
            }
        },
        Some(Command::Doctor(args)) => match runtime.doctor(&args) {
            Ok(report) => doctor_output(&report),
            Err(message) => CliOutput::stderr(
                ExitCode::EnvironmentSetupFailure,
                format!("error: {message}\n"),
            ),
        },
        Some(Command::Ps) => match runtime.ps() {
            Ok(output) => CliOutput::stdout(ExitCode::NormalTermination, output),
            Err(failure) => {
                CliOutput::stderr(failure.code, format!("error: {}\n", failure.message))
            }
        },
        Some(Command::Attach { name }) => match runtime.attach(&name) {
            Ok(()) => CliOutput::stdout(ExitCode::NormalTermination, String::new()),
            Err(failure) => {
                CliOutput::stderr(failure.code, format!("error: {}\n", failure.message))
            }
        },
        Some(Command::Stop { name }) => match runtime.stop(&name) {
            Ok(output) => CliOutput::stdout(ExitCode::NormalTermination, output),
            Err(failure) => {
                CliOutput::stderr(failure.code, format!("error: {}\n", failure.message))
            }
        },
        Some(Command::Bench {
            command: Some(command),
        }) => {
            let (action, args) = match command {
                BenchCommand::Run(args) => (BenchmarkAction::Run, args.args),
                BenchCommand::Diagnose(args) => (BenchmarkAction::Diagnose, args.args),
                BenchCommand::Calibrate(args) => (BenchmarkAction::Calibrate, args.args),
                BenchCommand::Compare(args) => (BenchmarkAction::Compare, args.args),
            };
            match runtime.benchmark(action, &args) {
                Ok(()) => CliOutput::stdout(ExitCode::NormalTermination, String::new()),
                Err(failure) => {
                    CliOutput::stderr(failure.code, format!("error: {}\n", failure.message))
                }
            }
        }
        Some(Command::Profile {
            command: Some(command),
        }) => {
            let (action, args) = match command {
                ProfileCommand::Run(args) => (ProfileAction::Run, args.args),
                ProfileCommand::View(args) => (ProfileAction::View, args.args),
                ProfileCommand::Compare(args) => (ProfileAction::Compare, args.args),
            };
            match runtime.profile(action, &args) {
                Ok(()) => CliOutput::stdout(ExitCode::NormalTermination, String::new()),
                Err(failure) => {
                    CliOutput::stderr(failure.code, format!("error: {}\n", failure.message))
                }
            }
        }
    }
}

trait RuntimeOperations {
    fn serve(&self, args: &ServeArgs) -> Result<(), RuntimeFailure>;
    fn serve_detached(&self, args: &ServeArgs) -> Result<StartResult, RuntimeFailure>;
    fn ps(&self) -> Result<String, RuntimeFailure>;
    fn attach(&self, name: &str) -> Result<(), RuntimeFailure>;
    fn stop(&self, name: &str) -> Result<String, RuntimeFailure>;
    fn doctor(&self, args: &DoctorArgs) -> Result<DoctorReport, String>;
    fn benchmark(&self, action: BenchmarkAction, args: &[OsString]) -> Result<(), RuntimeFailure>;
    fn profile(&self, action: ProfileAction, args: &[OsString]) -> Result<(), RuntimeFailure>;
}

struct RuntimeFailure {
    code: ExitCode,
    message: String,
}

impl RuntimeFailure {
    fn environment(message: impl Into<String>) -> Self {
        Self {
            code: ExitCode::EnvironmentSetupFailure,
            message: message.into(),
        }
    }

    fn serving(error: GatewayError) -> Self {
        let code = match &error {
            GatewayError::Io(error) if error.kind() == std::io::ErrorKind::AddrInUse => {
                ExitCode::InstanceNameOrPortConflict
            }
            _ => ExitCode::ServingStartupOrReadinessFailure,
        };
        Self {
            code,
            message: error.to_string(),
        }
    }

    fn instance(error: InstanceError) -> Self {
        let code = match error.kind() {
            InstanceErrorKind::Conflict => ExitCode::InstanceNameOrPortConflict,
            InstanceErrorKind::Launchd => ExitCode::LaunchdFailure,
            InstanceErrorKind::Serving => ExitCode::ServingStartupOrReadinessFailure,
        };
        Self {
            code,
            message: error.to_string(),
        }
    }

    fn launchd(message: impl Into<String>) -> Self {
        Self {
            code: ExitCode::LaunchdFailure,
            message: message.into(),
        }
    }

    fn benchmark(message: impl Into<String>) -> Self {
        Self {
            code: ExitCode::BenchmarkExecutionFailure,
            message: message.into(),
        }
    }
}

struct ProductionRuntime;

impl RuntimeOperations for ProductionRuntime {
    fn serve(&self, args: &ServeArgs) -> Result<(), RuntimeFailure> {
        let (_distribution, application, mut config) = resolve_serve_context(args)?;
        let socket_path = application
            .create_foreground_socket_path()
            .map_err(|err| RuntimeFailure::environment(err.to_string()))?;
        config.worker.ipc_path = socket_path.to_string_lossy().into_owned();
        crate::run(config).map_err(RuntimeFailure::serving)
    }

    fn serve_detached(&self, args: &ServeArgs) -> Result<StartResult, RuntimeFailure> {
        let name = args.name.as_deref().ok_or_else(|| {
            RuntimeFailure::instance(InstanceError::new(
                InstanceErrorKind::Conflict,
                "--detach requires --name",
            ))
        })?;
        if args.port.is_none() {
            return Err(RuntimeFailure::instance(InstanceError::new(
                InstanceErrorKind::Conflict,
                "--detach requires an explicit --port",
            )));
        }
        let (distribution, application, config) = resolve_serve_context(args)?;
        let readiness = HttpReadinessProbe;
        InstanceManager::new(&application, &ProcessCommandRunner, &readiness)
            .start(name, &config, &distribution.gateway_executable)
            .map_err(RuntimeFailure::instance)
    }

    fn ps(&self) -> Result<String, RuntimeFailure> {
        let application = ApplicationPaths::from_environment()
            .map_err(|err| RuntimeFailure::environment(err.to_string()))?;
        let readiness = HttpReadinessProbe;
        InstanceManager::new(&application, &ProcessCommandRunner, &readiness)
            .list()
            .map_err(RuntimeFailure::instance)
    }

    fn attach(&self, name: &str) -> Result<(), RuntimeFailure> {
        let application = ApplicationPaths::from_environment()
            .map_err(|err| RuntimeFailure::environment(err.to_string()))?;
        let interrupted = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let signal_id =
            signal_hook::flag::register(signal_hook::consts::SIGINT, interrupted.clone()).map_err(
                |err| RuntimeFailure::launchd(format!("register attach interrupt: {err}")),
            )?;
        let readiness = HttpReadinessProbe;
        let result = InstanceManager::new(&application, &ProcessCommandRunner, &readiness)
            .attach(name, &interrupted)
            .map_err(RuntimeFailure::instance);
        signal_hook::low_level::unregister(signal_id);
        result
    }

    fn stop(&self, name: &str) -> Result<String, RuntimeFailure> {
        let application = ApplicationPaths::from_environment()
            .map_err(|err| RuntimeFailure::environment(err.to_string()))?;
        let readiness = HttpReadinessProbe;
        InstanceManager::new(&application, &ProcessCommandRunner, &readiness)
            .stop(name)
            .map_err(RuntimeFailure::instance)
    }

    fn doctor(&self, args: &DoctorArgs) -> Result<DoctorReport, String> {
        let distribution =
            DistributionPaths::from_current_executable().map_err(|err| err.to_string())?;
        let application = ApplicationPaths::from_environment().map_err(|err| err.to_string())?;
        let selected = select_runtime_environment(&distribution, &application)
            .map_err(|err| err.to_string())?;
        let environment_config = std::env::var_os("MLX_RUNTIME_CONFIG").map(PathBuf::from);
        let overrides = CliConfigOverrides {
            port: args.port,
            ..CliConfigOverrides::default()
        };
        let config = resolve_runtime_config(
            &distribution.default_config,
            environment_config.as_deref(),
            args.config.as_deref(),
            &overrides,
            &selected.python,
        )
        .map_err(|err| err.to_string())?;
        Ok(run_doctor(
            &distribution,
            &application,
            &config,
            &ProcessCommandRunner,
            PlatformInfo::current(),
        ))
    }

    fn benchmark(&self, action: BenchmarkAction, args: &[OsString]) -> Result<(), RuntimeFailure> {
        replace_with_python_tool(BENCHMARK_MODULE, action.as_str(), args)
    }

    fn profile(&self, action: ProfileAction, args: &[OsString]) -> Result<(), RuntimeFailure> {
        replace_with_python_tool(PROFILE_MODULE, action.as_str(), args)
    }
}

/// Replaces this process with a Python tool module run in the managed
/// benchmark environment, which also hosts the profiler.
fn replace_with_python_tool(
    module: &str,
    action: &str,
    args: &[OsString],
) -> Result<(), RuntimeFailure> {
    let distribution = DistributionPaths::from_current_executable()
        .map_err(|err| RuntimeFailure::environment(err.to_string()))?;
    let application = ApplicationPaths::from_environment()
        .map_err(|err| RuntimeFailure::environment(err.to_string()))?;
    let environment =
        ensure_benchmark_environment(&distribution, &application, &ProcessCommandRunner)
            .map_err(|err| RuntimeFailure::environment(err.to_string()))?;
    let invocation_directory = std::env::current_dir()
        .map_err(|err| RuntimeFailure::environment(format!("resolve current directory: {err}")))?;
    let command = python_tool_command(
        &distribution,
        &environment,
        &invocation_directory,
        module,
        action,
        args,
    );
    ProcessCommandRunner
        .replace(&command)
        .map_err(|err| RuntimeFailure::benchmark(err.to_string()))
}

fn parse_memory_utilization(raw: &str) -> Result<f32, String> {
    let value: f64 = raw
        .parse()
        .map_err(|_| format!("invalid memory utilization {raw:?}"))?;
    crate::MemoryConfig::validate_utilization(value)
}

fn resolve_serve_context(
    args: &ServeArgs,
) -> Result<(DistributionPaths, ApplicationPaths, crate::RuntimeConfig), RuntimeFailure> {
    let distribution = DistributionPaths::from_current_executable()
        .map_err(|err| RuntimeFailure::environment(err.to_string()))?;
    let application = ApplicationPaths::from_environment()
        .map_err(|err| RuntimeFailure::environment(err.to_string()))?;
    let selected = select_runtime_environment(&distribution, &application)
        .map_err(|err| RuntimeFailure::environment(err.to_string()))?;
    let environment_config = std::env::var_os("MLX_RUNTIME_CONFIG").map(PathBuf::from);
    let overrides = CliConfigOverrides {
        model: args.model.clone(),
        transcription_model: args.transcription_model.clone(),
        drafter: args.drafter.clone(),
        backend: args.backend.map(Into::into),
        port: args.port,
        memory_utilization: args.memory_utilization,
        kv_cache_bytes: args.kv_cache_memory,
        tool_call_parser: args.tool_call_parser.clone(),
    };
    let config = resolve_runtime_config(
        &distribution.default_config,
        environment_config.as_deref(),
        args.config.as_deref(),
        &overrides,
        &selected.python,
    )
    .map_err(|err| RuntimeFailure::environment(err.to_string()))?;
    if config.server.host != "127.0.0.1" {
        return Err(RuntimeFailure::serving(GatewayError::WorkerStartup(
            format!(
                "mlx-air serves only on 127.0.0.1; configured host is {}",
                config.server.host
            ),
        )));
    }
    ensure_runtime_environment(&distribution, &application, &ProcessCommandRunner)
        .map_err(|err| RuntimeFailure::environment(err.to_string()))?;
    Ok((distribution, application, config))
}

fn doctor_output(report: &DoctorReport) -> CliOutput {
    let code = if report.passed() {
        ExitCode::NormalTermination
    } else {
        ExitCode::EnvironmentSetupFailure
    };
    CliOutput::stdout(code, report.render())
}

fn help_output(command: Option<&str>) -> CliOutput {
    let mut args = vec![OsString::from("mlx-air")];
    if let Some(command) = command {
        args.push(OsString::from(command));
    }
    args.push(OsString::from("--help"));

    match Cli::try_parse_from(args) {
        Ok(_) => CliOutput::stderr(
            ExitCode::InvalidArguments,
            "error: failed to render command help\n".to_string(),
        ),
        Err(error) => clap_output(error),
    }
}

fn clap_output(error: clap::Error) -> CliOutput {
    let rendered = error.render().to_string();
    match error.kind() {
        ErrorKind::DisplayHelp | ErrorKind::DisplayVersion => {
            CliOutput::stdout(ExitCode::NormalTermination, rendered)
        }
        _ => CliOutput::stderr(ExitCode::InvalidArguments, rendered),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::doctor::DoctorCheck;
    use std::cell::{Cell, RefCell};

    struct FakeRuntime {
        calls: Cell<usize>,
        doctor_port: Cell<Option<u16>>,
        profile_call: RefCell<Option<(ProfileAction, Vec<OsString>)>>,
    }

    impl FakeRuntime {
        fn new() -> Self {
            Self {
                calls: Cell::new(0),
                doctor_port: Cell::new(None),
                profile_call: RefCell::new(None),
            }
        }
    }

    impl RuntimeOperations for FakeRuntime {
        fn serve(&self, _args: &ServeArgs) -> Result<(), RuntimeFailure> {
            self.calls.set(self.calls.get() + 1);
            Ok(())
        }

        fn serve_detached(&self, _args: &ServeArgs) -> Result<StartResult, RuntimeFailure> {
            self.calls.set(self.calls.get() + 1);
            Ok(StartResult {
                name: "test".to_string(),
                url: "http://127.0.0.1:9000".to_string(),
                pid: 42,
            })
        }

        fn ps(&self) -> Result<String, RuntimeFailure> {
            self.calls.set(self.calls.get() + 1);
            Ok("NAME PID MODEL URL LAUNCHD READY STALE\n".to_string())
        }

        fn attach(&self, _name: &str) -> Result<(), RuntimeFailure> {
            self.calls.set(self.calls.get() + 1);
            Ok(())
        }

        fn stop(&self, name: &str) -> Result<String, RuntimeFailure> {
            self.calls.set(self.calls.get() + 1);
            Ok(format!("Stopped {name}\n"))
        }

        fn doctor(&self, args: &DoctorArgs) -> Result<DoctorReport, String> {
            self.calls.set(self.calls.get() + 1);
            self.doctor_port.set(args.port);
            Ok(DoctorReport {
                checks: vec![DoctorCheck {
                    name: "fake",
                    passed: true,
                    detail: "ok".to_string(),
                }],
            })
        }

        fn benchmark(
            &self,
            _action: BenchmarkAction,
            _args: &[OsString],
        ) -> Result<(), RuntimeFailure> {
            self.calls.set(self.calls.get() + 1);
            Ok(())
        }

        fn profile(&self, action: ProfileAction, args: &[OsString]) -> Result<(), RuntimeFailure> {
            self.calls.set(self.calls.get() + 1);
            self.profile_call.replace(Some((action, args.to_vec())));
            Ok(())
        }
    }

    fn output(args: &[&str]) -> CliOutput {
        execute(args.iter().copied(), &FakeRuntime::new())
    }

    #[test]
    fn exit_codes_remain_stable() {
        let actual = [
            ExitCode::NormalTermination as u8,
            ExitCode::InvalidArguments as u8,
            ExitCode::EnvironmentSetupFailure as u8,
            ExitCode::ServingStartupOrReadinessFailure as u8,
            ExitCode::InstanceNameOrPortConflict as u8,
            ExitCode::LaunchdFailure as u8,
            ExitCode::BenchmarkExecutionFailure as u8,
        ];

        assert_eq!(actual, [0, 2, 10, 20, 30, 40, 50]);
    }

    #[test]
    fn root_invocations_render_identical_help() {
        let runtime = FakeRuntime::new();
        let no_args = execute(["mlx-air"], &runtime);
        let help_command = execute(["mlx-air", "help"], &runtime);
        let help_flag = execute(["mlx-air", "--help"], &runtime);

        assert_eq!(
            (no_args.code, &no_args.stdout),
            (help_command.code, &help_command.stdout)
        );
        assert_eq!(help_command.stdout, help_flag.stdout);
        assert_eq!(runtime.calls.get(), 0);
    }

    #[test]
    fn serve_help_invocations_render_identical_arguments() {
        let help_command = output(&["mlx-air", "help", "serve"]);
        let help_flag = output(&["mlx-air", "serve", "--help"]);

        assert_eq!(help_command.stdout, help_flag.stdout);
    }

    #[test]
    fn bench_help_invocations_render_identical_output() {
        let runtime = FakeRuntime::new();
        let no_action = execute(["mlx-air", "bench"], &runtime);
        let help_command = execute(["mlx-air", "help", "bench"], &runtime);
        let help_flag = execute(["mlx-air", "bench", "--help"], &runtime);

        assert_eq!(
            (no_action.code, &no_action.stdout),
            (help_command.code, &help_command.stdout)
        );
        assert_eq!(help_command.stdout, help_flag.stdout);
        assert_eq!(runtime.calls.get(), 0);
    }

    #[test]
    fn parser_accepts_foreground_serve_arguments() {
        let result = Cli::try_parse_from([
            "mlx-air",
            "serve",
            "--model",
            "test-model",
            "--config",
            "/tmp/runtime.toml",
            "--backend",
            "native-mlx",
            "--port",
            "9000",
            "--tool-call-parser",
            "none",
            "--transcription-model",
            "mlx-community/whisper-large-v3-turbo-asr-fp16",
        ]);

        assert!(result.is_ok(), "unexpected parse error: {result:?}");
    }

    #[test]
    fn parser_accepts_complete_detached_serve_arguments() {
        let result = Cli::try_parse_from([
            "mlx-air",
            "serve",
            "--model",
            "test-model",
            "--detach",
            "--name",
            "test-instance",
            "--port",
            "9000",
        ]);

        assert!(result.is_ok(), "unexpected parse error: {result:?}");
    }

    #[test]
    fn parser_rejects_detach_without_name() {
        let error = Cli::try_parse_from([
            "mlx-air",
            "serve",
            "--model",
            "test-model",
            "--detach",
            "--port",
            "9000",
        ])
        .unwrap_err();

        assert_eq!(error.kind(), ErrorKind::MissingRequiredArgument);
    }

    #[test]
    fn parser_rejects_detach_without_explicit_port() {
        let error = Cli::try_parse_from([
            "mlx-air",
            "serve",
            "--model",
            "test-model",
            "--detach",
            "--name",
            "test-instance",
        ])
        .unwrap_err();

        assert_eq!(error.kind(), ErrorKind::MissingRequiredArgument);
    }

    #[test]
    fn parser_rejects_name_without_detach() {
        let error = Cli::try_parse_from([
            "mlx-air",
            "serve",
            "--model",
            "test-model",
            "--name",
            "test-instance",
        ])
        .unwrap_err();

        assert_eq!(error.kind(), ErrorKind::MissingRequiredArgument);
    }

    #[test]
    fn parser_rejects_unknown_backend() {
        let error = Cli::try_parse_from([
            "mlx-air",
            "serve",
            "--model",
            "test-model",
            "--backend",
            "unknown",
        ])
        .unwrap_err();

        assert_eq!(error.kind(), ErrorKind::InvalidValue);
    }

    #[test]
    fn parser_rejects_unknown_command() {
        let error = Cli::try_parse_from(["mlx-air", "unknown"]).unwrap_err();

        assert_eq!(error.kind(), ErrorKind::InvalidSubcommand);
    }

    #[test]
    fn parser_accepts_benchmark_leaf_arguments_without_interpreting_them() {
        let result = Cli::try_parse_from([
            "mlx-air", "bench", "run", "--suite", "smoke", "--focus", "latency",
        ]);

        assert!(result.is_ok(), "unexpected parse error: {result:?}");
    }

    #[test]
    fn parser_forwards_benchmark_leaf_help_instead_of_rendering_rust_help() {
        let result = Cli::try_parse_from(["mlx-air", "bench", "run", "--help"]).unwrap();
        let Some(Command::Bench {
            command: Some(BenchCommand::Run(args)),
        }) = result.command
        else {
            panic!("expected bench run command");
        };

        assert_eq!(args.args, [OsString::from("--help")]);
    }

    #[test]
    fn benchmark_action_dispatches_to_runtime() {
        let runtime = FakeRuntime::new();

        let result = execute(["mlx-air", "bench", "run", "--suite", "smoke"], &runtime);

        assert_eq!(result.code, ExitCode::NormalTermination);
        assert_eq!(runtime.calls.get(), 1);
    }

    #[test]
    fn benchmark_compare_forwards_arguments_and_appears_in_help() {
        let runtime = FakeRuntime::new();
        let help = execute(["mlx-air", "bench", "--help"], &runtime);
        assert!(help.stdout.contains("compare"));

        let parsed = Cli::try_parse_from([
            "mlx-air",
            "bench",
            "compare",
            "results/a",
            "results/b",
            "--require-parity",
        ])
        .unwrap();
        let Some(Command::Bench {
            command: Some(BenchCommand::Compare(args)),
        }) = parsed.command
        else {
            panic!("expected bench compare command");
        };
        assert_eq!(
            args.args,
            [
                OsString::from("results/a"),
                OsString::from("results/b"),
                OsString::from("--require-parity"),
            ]
        );
    }

    #[test]
    fn profile_help_invocations_render_identical_output() {
        let runtime = FakeRuntime::new();
        let no_action = execute(["mlx-air", "profile"], &runtime);
        let help_command = execute(["mlx-air", "help", "profile"], &runtime);
        let help_flag = execute(["mlx-air", "profile", "--help"], &runtime);

        assert_eq!(
            (no_action.code, &no_action.stdout),
            (help_command.code, &help_command.stdout)
        );
        assert_eq!(help_command.stdout, help_flag.stdout);
        assert!(help_flag.stdout.contains("compare"));
        assert_eq!(runtime.calls.get(), 0);
    }

    #[test]
    fn profile_actions_forward_arguments_unchanged() {
        for (action, expected) in [
            ("run", ProfileAction::Run),
            ("view", ProfileAction::View),
            ("compare", ProfileAction::Compare),
        ] {
            let runtime = FakeRuntime::new();
            let result = execute(
                ["mlx-air", "profile", action, "--model", "m", "--help"],
                &runtime,
            );

            assert_eq!(result.code, ExitCode::NormalTermination);
            assert_eq!(
                runtime.profile_call.borrow().clone(),
                Some((
                    expected,
                    vec![
                        OsString::from("--model"),
                        OsString::from("m"),
                        OsString::from("--help")
                    ]
                ))
            );
        }
    }

    #[test]
    fn profiler_alias_dispatches_to_profile() {
        let runtime = FakeRuntime::new();
        let result = execute(["mlx-air", "profiler", "view", "profiles/a"], &runtime);

        assert_eq!(result.code, ExitCode::NormalTermination);
        assert_eq!(
            runtime.profile_call.borrow().clone(),
            Some((ProfileAction::View, vec![OsString::from("profiles/a")]))
        );
    }

    #[test]
    fn foreground_serve_returns_normal_termination_after_runtime_stops() {
        let result = output(&["mlx-air", "serve", "--model", "test-model"]);

        assert_eq!(result.code, ExitCode::NormalTermination);
        assert!(result.stderr.is_empty());
    }

    #[test]
    fn detached_serve_prints_managed_instance_details() {
        let result = output(&[
            "mlx-air",
            "serve",
            "--model",
            "test-model",
            "--detach",
            "--name",
            "test",
            "--port",
            "9000",
        ]);

        assert_eq!(result.code, ExitCode::NormalTermination);
        assert_eq!(
            result.stdout,
            "Started test at http://127.0.0.1:9000 (PID 42)\n"
        );
    }

    #[test]
    fn managed_lifecycle_commands_dispatch_to_runtime() {
        let runtime = FakeRuntime::new();

        let ps = execute(["mlx-air", "ps"], &runtime);
        let attach = execute(["mlx-air", "attach", "test"], &runtime);
        let stop = execute(["mlx-air", "stop", "test"], &runtime);

        assert_eq!(ps.code, ExitCode::NormalTermination);
        assert_eq!(attach.code, ExitCode::NormalTermination);
        assert_eq!(stop.stdout, "Stopped test\n");
        assert_eq!(runtime.calls.get(), 3);
    }

    #[test]
    fn doctor_uses_normal_exit_for_successful_report() {
        let result = output(&["mlx-air", "doctor"]);

        assert_eq!(result.code, ExitCode::NormalTermination);
        assert_eq!(result.stdout, "[PASS] fake: ok\n");
    }

    #[test]
    fn doctor_passes_the_requested_port_to_the_runtime() {
        let runtime = FakeRuntime::new();
        let default = execute(["mlx-air", "doctor"], &runtime);
        assert_eq!(default.code, ExitCode::NormalTermination);
        assert_eq!(runtime.doctor_port.get(), None);

        let custom = execute(["mlx-air", "doctor", "--port", "18500"], &runtime);
        assert_eq!(custom.code, ExitCode::NormalTermination);
        assert_eq!(runtime.doctor_port.get(), Some(18500));
    }

    #[test]
    fn doctor_rejects_an_invalid_port() {
        let runtime = FakeRuntime::new();
        let result = execute(["mlx-air", "doctor", "--port", "70000"], &runtime);

        assert_ne!(result.code, ExitCode::NormalTermination);
        assert_eq!(runtime.calls.get(), 0);
    }

    #[test]
    fn doctor_uses_environment_exit_for_failed_report() {
        let report = DoctorReport {
            checks: vec![DoctorCheck {
                name: "fake",
                passed: false,
                detail: "failed".to_string(),
            }],
        };

        let result = doctor_output(&report);

        assert_eq!(result.code, ExitCode::EnvironmentSetupFailure);
        assert_eq!(result.stdout, "[FAIL] fake: failed\n");
    }

    #[test]
    fn version_prints_package_version() {
        let runtime = FakeRuntime::new();
        let result = execute(["mlx-air", "version"], &runtime);

        assert_eq!(result.code, ExitCode::NormalTermination);
        assert_eq!(
            result.stdout,
            format!("mlx-air {}\n", env!("CARGO_PKG_VERSION"))
        );
        assert_eq!(runtime.calls.get(), 0);
    }
}
