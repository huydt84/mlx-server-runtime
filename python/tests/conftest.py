from __future__ import annotations

import sys
from pathlib import Path

import pytest

PYTHON_ROOT = Path(__file__).resolve().parents[1]
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))


@pytest.fixture(autouse=True)
def _treat_test_models_as_chat_models(monkeypatch: pytest.MonkeyPatch) -> None:
    from mlx_worker import main as worker_main

    monkeypatch.setattr(worker_main, "detect_model_kind", lambda _model: "chat")
