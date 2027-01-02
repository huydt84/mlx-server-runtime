# Host-Only Validation

Checks in `mlx-host-validation/scripts/` require Apple Silicon, Metal, MLX, or
local model checkpoints.

## Conventions

- **Naming**: Name each script after the capability it verifies
  (`native_<capability>.sh` for the native runtime, `cli_<command>.sh` for the
  `mlx-air` CLI). Apply the same naming to Python helpers, fixtures,
  environment variables (`MLX_<CAPABILITY>_*`), output keys, and report paths.
  Avoid plan-phase labels (`Phase N`).
- **Options and ports**: Declare every script setting with
  `mlx-host-validation/scripts/lib/cli.sh` (`cli_option` with a flag and an
  `MLX_<CAPABILITY>_*` variable, then `cli_parse "$@"` before any side effect).
  Give each gateway script its own default port and call `cli_require_free_port`.
- **Startup readiness**: Use `gateway_wait_ready` from
  `mlx-host-validation/scripts/lib/gateway.sh` so failed startups abort
  immediately with the log tail.
- **Isolation**: Each script is a separate integration test exercising only its
  own capability. Do not invoke another host-validation script or add meta
  completion gates that re-run other scripts.
- **Evolution**: When work for a capability lands, extend that capability's
  script instead of adding a new one, and delete scripts whose checks another
  script already covers.
- **Evidence boundary**: Scripts assert public behavior, lifecycle, metrics,
  parity, and deterministic success/failure output. Performance conclusions
  require `results.json` produced by `mlx-air bench run`.
- **Reporting**: Label host-only checks clearly and report exactly what ran on
  Apple Silicon versus what remains unexecuted.
