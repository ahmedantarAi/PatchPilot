"""Unit tests for security hardening and health audit quick wins (QW-08, QW-15, QW-35)."""

from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from patchpilot.config import Settings
from patchpilot.distillation.exporter import diff_to_search_replace
from patchpilot.evals.realworld_mini import REALWORLD_MINI_SPECS
from patchpilot.pipeline.graph import run_pipeline
from patchpilot.pipeline.models import PipelineState
from patchpilot.providers.base import post_json_with_retry
from patchpilot.providers.gemini import GeminiProvider
from patchpilot.providers.mock import MockProvider
from patchpilot.providers.ollama import OllamaProvider
from patchpilot.providers.openrouter import OpenRouterProvider
from patchpilot.retrieval import HashEmbedder
from patchpilot.review import runner as review_runner
from patchpilot.sandbox.runner import SandboxResult
from patchpilot.sandbox.tar_and_diff import JUnitReport, TarSafetyError


def test_retry_after_is_capped_to_retry_max_delay_s() -> None:
    attempts = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "86400"}, json={"error": "slow"})
        return httpx.Response(200, json={"ok": True})

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    data = asyncio.run(
        post_json_with_retry(
            provider_name="test",
            url="https://example.test/v1/chat",
            payload={"hello": "world"},
            timeout_s=5.0,
            max_attempts=2,
            retry_base_delay_s=0.1,
            retry_max_delay_s=2.5,
            transport=httpx.MockTransport(handler),
            sleep=fake_sleep,
        )
    )
    assert data == {"ok": True}
    assert attempts == 2
    assert sleeps == [2.5]


def test_plumbing_mock_verify_rejects_path_traversal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _NotReady:
        returncode = 1

    monkeypatch.setattr(
        review_runner.subprocess,
        "run",
        lambda *args, **kwargs: _NotReady(),
    )
    runner, verify_fn = review_runner._resolve_verify_mechanism("mock", None, None)
    assert runner is None
    assert verify_fn is not None

    res = asyncio.run(
        verify_fn(
            {"../escaped.py": "print('pwn')\n"},
            "--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-a\n+b\n",
        )
    )
    assert res.exit_code == 1
    assert res.patch_applied is False
    assert res.error is not None
    assert "traversal" in res.error.lower() or ".." in res.error


def test_diff_to_search_replace_rejects_path_traversal() -> None:
    with pytest.raises(TarSafetyError):
        diff_to_search_replace(
            {"app.py": "x = 1\n", "../escape.py": "pwn = 1\n"},
            "--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n",
        )


def test_qlora_colab_notebook_json_and_trl_api() -> None:
    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "train_qlora_colab.ipynb"
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = data["cells"]
    code_sources = ["".join(c["source"]) for c in cells if c.get("cell_type") == "code"]
    full_code = "\n".join(code_sources)

    for idx, src in enumerate(code_sources):
        ast.parse(src, filename=f"cell_{idx}")

    assert "SFTConfig(" in full_code
    assert "processing_class=tokenizer" in full_code
    assert "MODELFILE_CONTENT" in full_code
    assert "MODElFILE_CONTENT" not in full_code
    assert "unsloth.git@" in full_code


def test_settings_qdrant_and_embed_model_env_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PP_QDRANT_BASE_URL", "http://127.0.0.1:6339")
    monkeypatch.setenv("PP_OLLAMA_EMBED_MODEL", "mxbai-embed-large")
    cfg = Settings(_env_file=None)
    assert cfg.qdrant_base_url == "http://127.0.0.1:6339"
    assert cfg.ollama_embed_model == "mxbai-embed-large"


def test_pipeline_skips_delete_collection_when_indexing_failed() -> None:
    deleted: list[str] = []

    class _DownQdrant:
        async def index_case_files(self, files: Any, embedder: Any) -> str | None:
            return None

        async def search(
            self, collection_name: str, vector: list[float], limit: int = 3
        ) -> list[dict[str, Any]]:
            return []

        async def delete_collection(self, collection_name: str) -> bool:
            deleted.append(collection_name)
            return True

    async def ok_verify(fs: dict[str, str], patch: str) -> SandboxResult:
        return SandboxResult(
            exit_code=0,
            patch_applied=True,
            junit=JUnitReport(passed=1, failures=0, errors=0),
        )

    state = PipelineState(
        case_id="qdrant-down-guard",
        files={"app.py": "def add(a, b):\n    return a - b\n"},
        data_class="public",
        provider="mock",
    )
    asyncio.run(
        run_pipeline(
            state,
            provider=MockProvider(
                canned="<<<<<<< SEARCH:app.py\nreturn a - b\n=======\nreturn a + b\n>>>>>>> REPLACE"
            ),
            verify_fn=ok_verify,
            qdrant=_DownQdrant(),  # type: ignore[arg-type]
            embedder=HashEmbedder(dim=16),
        )
    )
    assert deleted == []


def test_realworld_mini_specs_excludes_dropped_0004() -> None:
    case_ids = [s.case_id for s in REALWORLD_MINI_SPECS]
    assert "0004" not in case_ids
    assert len(case_ids) == 14


def test_providers_lazily_instantiate_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail_settings(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Settings() should not be instantiated when all options are explicit")

    monkeypatch.setattr("patchpilot.providers.ollama.Settings", _fail_settings)
    monkeypatch.setattr("patchpilot.providers.gemini.Settings", _fail_settings)
    monkeypatch.setattr("patchpilot.providers.openrouter.Settings", _fail_settings)

    ol = OllamaProvider(
        "http://localhost:11434",
        "qwen2.5-coder:7b",
        timeout_s=5.0,
        max_attempts=2,
        retry_base_delay_s=0.1,
        retry_max_delay_s=1.0,
    )
    gm = GeminiProvider(
        "fake-key",
        "gemini-test",
        timeout_s=5.0,
        max_attempts=2,
        retry_base_delay_s=0.1,
        retry_max_delay_s=1.0,
    )
    orr = OpenRouterProvider(
        "fake-key",
        "openrouter-test",
        timeout_s=5.0,
        max_attempts=2,
        retry_base_delay_s=0.1,
        retry_max_delay_s=1.0,
    )
    assert ol.timeout_s == 5.0
    assert gm.max_attempts == 2
    assert orr.retry_max_delay_s == 1.0
