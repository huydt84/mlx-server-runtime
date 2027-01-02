"""Split the collected test files across parallel CI jobs."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from pathlib import PurePosixPath

DEFAULT_SECONDS = 1.0

CI_SECONDS: Mapping[str, float] = {
    "test_native_mlx_inkling2.py": 61.5,
    "test_native_mlx_packed_matmul.py": 48.5,
    "test_native_mlx_tiled_matmul.py": 37.5,
    "test_native_mlx_neutrino2.py": 33.5,
    "test_native_mlx_kv_codec.py": 24.5,
    "test_native_mlx_neutrino2_drafter.py": 23.0,
    "test_whisper_pipeline.py": 14.0,
    "test_native_mla.py": 13.5,
    "test_native_mlx_paged_attention.py": 9.5,
    "test_native_diffusion.py": 9.0,
    "test_native_mlx_qwen4.py": 7.5,
    "test_native_mlx_metal_source.py": 7.0,
    "test_native_vlm.py": 5.0,
    "test_image_kernels.py": 4.0,
    "test_release_tool.py": 3.5,
    "test_transcription.py": 3.5,
}


def parse_shard(value: str) -> tuple[int, int]:
    """Parse ``INDEX/COUNT`` with a one-based index.

    Args:
        value: Shard selector such as ``2/3``.

    Returns:
        The one-based index and the shard count.

    Raises:
        ValueError: If the selector is malformed or out of range.
    """
    index, separator, count = value.partition("/")
    if not (separator and index.isdecimal() and count.isdecimal()):
        raise ValueError(f"shard must look like 1/3, got {value!r}")
    if not 1 <= int(index) <= int(count):
        raise ValueError(f"shard index must be between 1 and the count, got {value!r}")
    return int(index), int(count)


def assign_shards(files: Collection[str], count: int) -> dict[str, int]:
    """Assign every test file to one shard, longest measured file first.

    Args:
        files: Test file paths as pytest reports them.
        count: Number of shards.

    Returns:
        The one-based shard index of each file.
    """
    seconds = {
        file: CI_SECONDS.get(PurePosixPath(file).name, DEFAULT_SECONDS)
        for file in files
    }
    loads = [0.0] * count
    assignment = {}
    for file in sorted(seconds, key=lambda file: (-seconds[file], file)):
        shard = loads.index(min(loads))
        loads[shard] += seconds[file]
        assignment[file] = shard + 1
    return assignment
