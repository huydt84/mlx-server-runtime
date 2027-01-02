from __future__ import annotations

import sys
from pathlib import Path

import pytest

PYTHON_ROOT = Path(__file__).resolve().parents[1]
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from tests.sharding import assign_shards, parse_shard


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register the option that runs one CI shard of the suite."""
    parser.addoption(
        "--shard",
        metavar="INDEX/COUNT",
        help="run only the test files assigned to one shard, such as 1/3",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Deselect the test files that belong to other shards."""
    selector = config.getoption("--shard")
    if selector is None:
        return
    try:
        index, count = parse_shard(selector)
    except ValueError as error:
        raise pytest.UsageError(str(error)) from error
    files = {item.nodeid.partition("::")[0] for item in items}
    assignment = assign_shards(files, count)
    selected, deselected = [], []
    for item in items:
        shard = assignment[item.nodeid.partition("::")[0]]
        (selected if shard == index else deselected).append(item)
    config.hook.pytest_deselected(items=deselected)
    items[:] = selected


@pytest.fixture(autouse=True)
def _treat_test_models_as_chat_models(monkeypatch: pytest.MonkeyPatch) -> None:
    from mlx_worker import main as worker_main

    monkeypatch.setattr(worker_main, "detect_model_kind", lambda _model: "chat")
