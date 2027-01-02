#!/usr/bin/env python3
"""Build reproducible MLX Air release metadata and archives."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import stat
import sys
import tarfile
import tomllib
from pathlib import Path

SEMVER_PATTERN = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?$"
)
PLATFORM = "darwin-arm64"
LAYOUT_SCHEMA_VERSION = 1
LAYOUT_PATHS = {
    "cli": "bin/mlx-air",
    "gateway": "bin/mlx_runtime_gateway",
    "python_project": "python",
    "runtime_config": "config/runtime.toml",
    "benchmark_config": "config/benchmark.toml",
    "licenses": "licenses",
}
REQUIRED_FILES = (
    "bin/mlx-air",
    "bin/mlx_runtime_gateway",
    "python/pyproject.toml",
    "python/uv.lock",
    "python/mlx_worker/__init__.py",
    "python/mlx_benchmark/__init__.py",
    "config/runtime.toml",
    "config/benchmark.toml",
    "licenses/LICENSE",
    "metadata/version.txt",
    "metadata/layout.json",
)


class ReleaseError(ValueError):
    """Report invalid release inputs or distribution contents."""


def _load_toml(path: Path) -> dict[str, object]:
    try:
        with path.open("rb") as file:
            return tomllib.load(file)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ReleaseError(f"failed to read {path}: {error}") from error


def _workspace_version(repo_root: Path) -> str | None:
    workspace_manifest = repo_root / "Cargo.toml"
    if not workspace_manifest.is_file():
        return None
    data = _load_toml(workspace_manifest)
    workspace = data.get("workspace")
    if not isinstance(workspace, dict):
        return None
    package = workspace.get("package")
    if not isinstance(package, dict) or "version" not in package:
        return None
    version = package.get("version")
    if not isinstance(version, str):
        raise ReleaseError(
            f"workspace package version is invalid in {workspace_manifest}"
        )
    return version


def _package_version(path: Path, workspace_version: str | None = None) -> str:
    data = _load_toml(path)
    package = data.get("package") or data.get("project")
    if not isinstance(package, dict):
        raise ReleaseError(f"package version is missing from {path}")
    version = package.get("version")
    if isinstance(version, dict) and version.get("workspace") is True:
        if workspace_version is None:
            raise ReleaseError(
                f"{path} inherits workspace version, but workspace.package.version is missing"
            )
        return workspace_version
    if not isinstance(version, str):
        raise ReleaseError(f"package version is missing from {path}")
    return version


def _lockfile_versions(
    repo_root: Path, relative_path: str, package_names: tuple[str, ...]
) -> dict[str, str]:
    lockfile = repo_root / relative_path
    if not lockfile.is_file():
        return {}
    data = _load_toml(lockfile)
    packages = data.get("package")
    if not isinstance(packages, list):
        raise ReleaseError(f"lockfile {relative_path} is missing package entries")
    by_name: dict[str, str] = {}
    for entry in packages:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        version = entry.get("version")
        if name in package_names and isinstance(version, str):
            by_name[name] = version
    versions: dict[str, str] = {}
    for name in package_names:
        if name not in by_name:
            raise ReleaseError(
                f"lockfile {relative_path} is missing version for package {name}"
            )
        versions[f"{relative_path}:{name}"] = by_name[name]
    return versions


def _release_please_manifest_version(repo_root: Path) -> dict[str, str]:
    manifest_path = repo_root / ".release-please-manifest.json"
    if not manifest_path.is_file():
        return {}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ReleaseError(f"failed to read {manifest_path}: {error}") from error
    if not isinstance(data, dict) or not isinstance(data.get("."), str):
        raise ReleaseError(
            "root version '.' is missing from .release-please-manifest.json"
        )
    return {".release-please-manifest.json": data["."]}


def resolve_version(repo_root: Path, tag: str | None) -> str:
    """Validate Rust, Python, lockfile, and manifest versions and return the release version."""
    workspace_version = _workspace_version(repo_root)
    versions: dict[str, str] = {}
    if workspace_version is not None:
        versions["Cargo.toml"] = workspace_version
    for relative_path in (
        "rust/crates/gateway/Cargo.toml",
        "rust/crates/protocol/Cargo.toml",
    ):
        versions[relative_path] = _package_version(
            repo_root / relative_path, workspace_version=workspace_version
        )
    versions["python/pyproject.toml"] = _package_version(
        repo_root / "python/pyproject.toml"
    )
    versions.update(
        _lockfile_versions(
            repo_root,
            "Cargo.lock",
            ("mlx_runtime_gateway", "mlx_runtime_protocol"),
        )
    )
    versions.update(_lockfile_versions(repo_root, "python/uv.lock", ("mlx-worker",)))
    versions.update(_release_please_manifest_version(repo_root))

    unique_versions = set(versions.values())
    if len(unique_versions) != 1:
        details = ", ".join(f"{label}={value}" for label, value in versions.items())
        raise ReleaseError(f"package versions do not match: {details}")

    version = unique_versions.pop()
    if not SEMVER_PATTERN.fullmatch(version):
        raise ReleaseError(f"package version is not semantic: {version}")
    if tag:
        if not tag.startswith("v") or not SEMVER_PATTERN.fullmatch(tag[1:]):
            raise ReleaseError(
                f"release tag is not a semantic v-prefixed version: {tag}"
            )
        if tag[1:] != version:
            raise ReleaseError(
                f"release tag {tag} does not match package version {version}"
            )
    return version


def write_metadata(stage_dir: Path, version: str) -> None:
    """Write the version and machine-readable distribution layout metadata."""
    _validate_semver(version)
    metadata_dir = stage_dir / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=False)
    (metadata_dir / "version.txt").write_text(f"{version}\n", encoding="utf-8")
    layout = {
        "schema_version": LAYOUT_SCHEMA_VERSION,
        "distribution": "mlx-air",
        "version": version,
        "platform": PLATFORM,
        "paths": LAYOUT_PATHS,
    }
    (metadata_dir / "layout.json").write_text(
        json.dumps(layout, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def validate_stage(stage_dir: Path, version: str) -> None:
    """Validate that a staged distribution contains the complete release layout."""
    _validate_semver(version)
    if not stage_dir.is_dir():
        raise ReleaseError(f"staged distribution does not exist: {stage_dir}")
    for relative_path in REQUIRED_FILES:
        path = stage_dir / relative_path
        if not path.is_file():
            raise ReleaseError(f"staged distribution is missing {relative_path}")
        if path.is_symlink():
            raise ReleaseError(
                f"staged distribution must not contain symlinked file {relative_path}"
            )

    for relative_path in ("bin/mlx-air", "bin/mlx_runtime_gateway"):
        mode = (stage_dir / relative_path).stat().st_mode
        if not mode & stat.S_IXUSR:
            raise ReleaseError(f"staged binary is not executable: {relative_path}")

    staged_version = (
        (stage_dir / "metadata/version.txt").read_text(encoding="utf-8").strip()
    )
    if staged_version != version:
        raise ReleaseError(
            f"staged version metadata {staged_version!r} does not match release version {version}"
        )
    try:
        layout = json.loads(
            (stage_dir / "metadata/layout.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as error:
        raise ReleaseError(f"invalid staged layout metadata: {error}") from error
    expected_layout = {
        "schema_version": LAYOUT_SCHEMA_VERSION,
        "distribution": "mlx-air",
        "version": version,
        "platform": PLATFORM,
        "paths": LAYOUT_PATHS,
    }
    if layout != expected_layout:
        raise ReleaseError(
            "staged layout metadata does not match the release layout contract"
        )


def create_archive(
    stage_dir: Path, output_dir: Path, version: str
) -> tuple[Path, Path]:
    """Create a deterministic tar.gz archive and its SHA-256 checksum file."""
    validate_stage(stage_dir, version)
    output_dir.mkdir(parents=True, exist_ok=True)
    archive = output_dir / f"mlx-air-{version}-{PLATFORM}.tar.gz"
    checksum_file = archive.with_suffix(archive.suffix + ".sha256")
    for path in (archive, checksum_file):
        if path.exists():
            raise ReleaseError(f"refusing to replace existing release output: {path}")

    archive_root = f"mlx-air-{version}"
    with (
        archive.open("xb") as raw_archive,
        gzip.GzipFile(
            filename="", mode="wb", fileobj=raw_archive, mtime=0
        ) as compressed,
        tarfile.open(fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT) as tar,
    ):
        _add_tar_entry(tar, stage_dir, archive_root)
        for path in sorted(stage_dir.rglob("*"), key=lambda item: item.as_posix()):
            relative_path = path.relative_to(stage_dir).as_posix()
            _add_tar_entry(tar, path, f"{archive_root}/{relative_path}")

    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    checksum_file.write_text(f"{digest}  {archive.name}\n", encoding="utf-8")
    return archive, checksum_file


def _add_tar_entry(tar: tarfile.TarFile, path: Path, archive_name: str) -> None:
    info = tar.gettarinfo(str(path), arcname=archive_name)
    info.uid = 0
    info.gid = 0
    info.uname = "root"
    info.gname = "wheel"
    info.mtime = 0
    info.pax_headers = {}
    if path.is_dir() or archive_name.endswith(
        ("/bin/mlx-air", "/bin/mlx_runtime_gateway")
    ):
        info.mode = 0o755
    else:
        info.mode = 0o644
    if path.is_file():
        with path.open("rb") as file:
            tar.addfile(info, file)
    else:
        tar.addfile(info)


def _validate_semver(version: str) -> None:
    if not SEMVER_PATTERN.fullmatch(version):
        raise ReleaseError(f"version is not semantic: {version}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    version_parser = subparsers.add_parser(
        "version", help="validate and print package version"
    )
    version_parser.add_argument("--repo-root", type=Path, required=True)
    version_parser.add_argument("--tag")

    metadata_parser = subparsers.add_parser(
        "metadata", help="write staged layout metadata"
    )
    metadata_parser.add_argument("--stage-dir", type=Path, required=True)
    metadata_parser.add_argument("--version", required=True)

    archive_parser = subparsers.add_parser(
        "archive", help="validate and archive a staged layout"
    )
    archive_parser.add_argument("--stage-dir", type=Path, required=True)
    archive_parser.add_argument("--output-dir", type=Path, required=True)
    archive_parser.add_argument("--version", required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the requested release operation."""
    args = _parser().parse_args(argv)
    try:
        if args.command == "version":
            print(resolve_version(args.repo_root.resolve(), args.tag))
        elif args.command == "metadata":
            write_metadata(args.stage_dir.resolve(), args.version)
        elif args.command == "archive":
            archive, checksum = create_archive(
                args.stage_dir.resolve(), args.output_dir.resolve(), args.version
            )
            print(archive)
            print(checksum)
        else:  # pragma: no cover - argparse enforces the command set.
            raise ReleaseError(f"unsupported command: {args.command}")
    except ReleaseError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
