"""Tests for local pipeline chunked processing (FileState, PipelineContext.alive, _auto_batch_size)."""

import concurrent.futures
import os
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from bibr.local.pipeline import LocalPipeline, _auto_batch_size
from bibr.pipeline.context import PipelineContext, RunConfig
from bibr.pipeline.progress import NullProgress
from bibr.pipeline.state import FileState

# --- FileState cleanup ---


class TestFileStateFreePreOcr:
    def test_nulls_consumed_fields(self):
        fs = FileState(path=Path("test.pdf"))
        fs.pdf_bytes = b"fake-pdf"
        fs.page_images = ["img1", "img2"]
        fs.layout_results = [[], []]
        fs.page_indices = [0, 1]

        fs.free_pre_ocr()

        assert fs.pdf_bytes is None
        assert fs.page_images is None
        assert fs.layout_results is None

    def test_preserves_page_indices(self):
        fs = FileState(path=Path("test.pdf"))
        fs.page_indices = [0, 1, 2]
        fs.page_images = ["a", "b", "c"]

        fs.free_pre_ocr()

        assert fs.page_indices == [0, 1, 2]


class TestFileStateFreePreParse:
    def test_nulls_ocr_regions(self):
        fs = FileState(path=Path("test.pdf"))
        fs.ocr_regions = [[{"content": "text"}]]
        fs.contents = "placeholder"

        fs.free_pre_parse()

        assert fs.ocr_regions is None

    def test_preserves_contents(self):
        fs = FileState(path=Path("test.pdf"))
        fs.ocr_regions = [[]]
        fs.contents = "important"

        fs.free_pre_parse()

        assert fs.contents == "important"


class TestFileStateFreeAll:
    def test_nulls_all_intermediate(self):
        fs = FileState(path=Path("test.pdf"))
        fs.pdf_bytes = b"x"
        fs.page_images = []
        fs.page_indices = [0]
        fs.layout_results = [[]]
        fs.ocr_regions = [[]]
        fs.contents = "c"
        fs.paper = "p"

        fs.free_all()

        assert fs.pdf_bytes is None
        assert fs.page_images is None
        assert fs.page_indices is None
        assert fs.layout_results is None
        assert fs.ocr_regions is None
        assert fs.contents is None
        assert fs.paper is None

    def test_preserves_result_json(self):
        fs = FileState(path=Path("test.pdf"))
        fs.result_json = {"paper_id": "test"}
        fs.contents = "c"

        fs.free_all()

        assert fs.result_json == {"paper_id": "test"}

    def test_preserves_error(self):
        fs = FileState(path=Path("test.pdf"))
        fs.error = "something failed"

        fs.free_all()

        assert fs.error == "something failed"


# --- PipelineContext.alive helper ---


def _ctx_alive(file_states: list[FileState]) -> list[FileState]:
    return PipelineContext(
        file_states=file_states,
        progress=NullProgress(),
        resources=MagicMock(),
        config=RunConfig(),
    ).alive()


class TestAlive:
    def test_filters_errored_files(self):
        fs1 = FileState(path=Path("a.pdf"))
        fs2 = FileState(path=Path("b.pdf"))
        fs2.error = "failed"
        fs3 = FileState(path=Path("c.pdf"))

        result = _ctx_alive([fs1, fs2, fs3])

        assert result == [fs1, fs3]

    def test_all_alive(self):
        fs1 = FileState(path=Path("a.pdf"))
        fs2 = FileState(path=Path("b.pdf"))

        result = _ctx_alive([fs1, fs2])

        assert result == [fs1, fs2]

    def test_all_errored(self):
        fs1 = FileState(path=Path("a.pdf"))
        fs1.error = "err1"
        fs2 = FileState(path=Path("b.pdf"))
        fs2.error = "err2"

        result = _ctx_alive([fs1, fs2])

        assert result == []

    def test_empty_list(self):
        assert _ctx_alive([]) == []


# --- _auto_batch_size ---


class TestAutoBatchSize:
    def test_aggressive(self):
        assert _auto_batch_size("aggressive") == 3

    def test_balanced(self):
        assert _auto_batch_size("balanced") == 8

    def test_keep_all(self):
        assert _auto_batch_size("keep_all") == 20


# --- FileState defaults ---


class TestFileStateDefaults:
    def test_default_fields_are_none(self):
        fs = FileState(path=Path("test.pdf"))
        assert fs.pdf_bytes is None
        assert fs.page_images is None
        assert fs.page_indices is None
        assert fs.layout_results is None
        assert fs.ocr_regions is None
        assert fs.contents is None
        assert fs.paper is None
        assert fs.result_json is None
        assert fs.error is None
        assert fs.paper_id is None

    def test_stage_times_default_empty_dict(self):
        fs = FileState(path=Path("test.pdf"))
        assert fs.stage_times == {}

    def test_stage_times_independent_per_instance(self):
        fs1 = FileState(path=Path("a.pdf"))
        fs2 = FileState(path=Path("b.pdf"))
        fs1.stage_times["layout"] = 1.5
        assert "layout" not in fs2.stage_times

    def test_structured_error_defaults(self):
        fs = FileState(path=Path("test.pdf"))
        assert fs.error_code is None
        assert fs.failed_stage is None
        assert fs.warnings == []

    def test_set_error_populates_all_fields(self):
        fs = FileState(path=Path("test.pdf"))
        fs.set_error("OCR failed: timeout", code="ocr_timeout", stage="ocr")
        assert fs.error == "OCR failed: timeout"
        assert fs.error_code == "ocr_timeout"
        assert fs.failed_stage == "ocr"

    def test_a_later_error_replaces_the_outage_flag(self):
        fs = FileState(path=Path("test.pdf"))
        fs.set_error("OCR backend init failed", code="ocr_failed", stage="ocr", outage=True)
        assert fs.error_outage is True
        fs.set_error("Post-parse failed", code="post_parse_failed", stage="post_parse")
        assert fs.error_outage is False

    def test_warnings_independent_per_instance(self):
        fs1 = FileState(path=Path("a.pdf"))
        fs2 = FileState(path=Path("b.pdf"))
        fs1.warnings.append("crossref timed out")
        assert fs2.warnings == []


# --- pipeline lifetime: aclose tears down LLM server, process_chunk does not ---


@pytest.mark.asyncio
async def test_process_chunk_does_not_shut_down_llm_server_per_request():
    """Per-request finally must NOT teardown the local LLM server.

    The serve worker reuses a single pipeline across requests; tearing
    down vllm-mlx between calls would force a 30-90s reload every time.
    Owners must call ``aclose`` once at end of life instead.
    """
    pipe = LocalPipeline(llm_backend="cloud")
    pipe._resources = MagicMock()
    pipe._resources.shutdown_llm_server = MagicMock()
    pipe._resources.close_llm_client = AsyncMock()

    class KillStage:
        name = "kill"

        async def run(self, ctx):
            for fs in ctx.alive():
                fs.set_error("boom", code="x", stage="kill")

    pipe._stages = [KillStage()]

    fs = FileState(path=Path("x.pdf"))
    await pipe.process_chunk([fs])

    pipe._resources.shutdown_llm_server.assert_not_called()


@pytest.mark.asyncio
async def test_aclose_shuts_down_llm_server_and_ocr():
    """``Pipeline.aclose`` is the explicit teardown the owner calls once."""
    pipe = LocalPipeline(llm_backend="cloud")
    pipe._resources = MagicMock()
    pipe._resources.close_llm_server = AsyncMock()
    pipe._resources.close_llm_client = AsyncMock()

    async def _fake_shutdown_ocr():
        return None

    pipe._resources.shutdown_ocr = MagicMock(side_effect=_fake_shutdown_ocr)

    await pipe.aclose()

    pipe._resources.close_llm_server.assert_awaited_once()
    pipe._resources.shutdown_ocr.assert_called_once()
    pipe._resources.close_llm_client.assert_awaited_once()


# --- ResourceManager OCR executor cleanup ---


@pytest.mark.asyncio
async def test_await_ocr_cleans_up_executor_on_failure():
    from bibr.pipeline.resources import ResourceManager

    rm = ResourceManager()

    def boom():
        raise RuntimeError("init failed")

    rm._create_ocr_client = boom
    # Simulate that preload was started.
    rm._ocr_executor = concurrent.futures.ThreadPoolExecutor(1)
    rm._ocr_future = rm._ocr_executor.submit(boom)

    with pytest.raises(RuntimeError):
        await rm.await_ocr()

    assert rm._ocr_future is None, "future field must be cleared after failure"
    assert rm._ocr_executor is None, "executor must be shut down + cleared after failure"


# --- llm backend alias resolution (library API parity with the CLI) ---


class TestLlmBackendResolution:
    """LocalPipeline must resolve the "local" alias like the CLI does.

    chew(llm="local") used to pass "local" through unresolved:
    start_llm_server matched neither vllm-mlx nor vllm and silently
    started no server at all.
    """

    def test_local_alias_resolves_to_rapid_mlx_on_mac_arm_when_available(self, monkeypatch):
        import platform

        from bibr.local import rapid_mlx

        monkeypatch.setattr(platform, "system", lambda: "Darwin")
        monkeypatch.setattr(platform, "machine", lambda: "arm64")
        monkeypatch.setattr(
            rapid_mlx, "rapid_mlx_unavailable_reason", lambda executable=None, settings=None: None
        )
        # This test isolates the LLM alias. Pin the unrelated OCR backend so
        # the result does not depend on a checkout-local OCR_BACKEND in .env.
        pipe = LocalPipeline(llm_backend="local", ocr_backend="glm-rapid-mlx")
        assert pipe.llm_backend == "rapid-mlx"
        assert pipe._config.llm_backend == "rapid-mlx"

    def test_local_alias_falls_back_to_vllm_mlx_on_mac_arm(self, monkeypatch):
        import platform

        from bibr.local import rapid_mlx

        monkeypatch.setattr(platform, "system", lambda: "Darwin")
        monkeypatch.setattr(platform, "machine", lambda: "arm64")
        monkeypatch.setattr(
            rapid_mlx,
            "rapid_mlx_unavailable_reason",
            lambda executable=None, settings=None: "'rapid-mlx' was not found or is not executable",
        )
        # Isolate the LLM fallback from OCR auto-detection: this test
        # deliberately makes Rapid-MLX unavailable for the LLM decision.
        pipe = LocalPipeline(llm_backend="local", ocr_backend="glm-rapid-mlx")
        assert pipe.llm_backend == "vllm-mlx"
        assert pipe._config.llm_backend == "vllm-mlx"

    def test_local_pipeline_uses_instance_settings_for_rapid_mlx(self, monkeypatch):
        """LocalPipeline hands its settings snapshot to the resolver (16).

        Dropping ``settings=`` from the ``resolve_llm_backend`` call falls
        back to the process-global executable lookup, so an injected
        ``rapid_mlx.executable`` would resolve ``local`` to vllm-mlx while
        the server later launches rapid-mlx.
        """
        import platform
        import sys

        from bibr.config import GlobalSettings
        from bibr.local import rapid_mlx

        pipeline_settings = GlobalSettings()
        # Resolvable on every OS; a bare "python3" need not be on PATH on Windows.
        pipeline_settings.rapid_mlx.executable = sys.executable
        global_settings = GlobalSettings()
        global_settings.rapid_mlx.executable = "definitely-not-on-path-bibr"

        monkeypatch.setattr(platform, "system", lambda: "Darwin")
        monkeypatch.setattr(platform, "machine", lambda: "arm64")
        monkeypatch.setattr(rapid_mlx, "snapshot_settings", lambda settings=None: global_settings)
        pipe = LocalPipeline(
            llm_backend="local", ocr_backend="glm-rapid-mlx", settings=pipeline_settings
        )
        assert pipe.llm_backend == "rapid-mlx"
        assert pipe._config.llm_backend == "rapid-mlx"

    def test_local_alias_resolves_to_vllm_elsewhere(self, monkeypatch):
        import platform

        monkeypatch.setattr("sys.platform", "linux")
        monkeypatch.setattr("bibr.local.llm_models.detect_hardware", lambda: ("cuda", 24.0))
        monkeypatch.setattr(platform, "system", lambda: "Linux")
        monkeypatch.setattr(platform, "machine", lambda: "x86_64")
        pipe = LocalPipeline(llm_backend="local")
        assert pipe.llm_backend == "vllm"
        assert pipe._config.llm_backend == "vllm"

    def test_concrete_backends_pass_through(self):
        for name in ("cloud", "vllm-mlx", "vllm"):
            assert LocalPipeline(llm_backend=name).llm_backend == name

    def test_no_llm_forces_cloud_backend(self):
        # --no-llm must not launch a managed local server that will never be
        # called: the resolved backend is forced to "cloud" (no server start).
        pipe = LocalPipeline(llm_backend="vllm", no_llm=True)
        assert pipe.llm_backend == "cloud"
        assert pipe._config.llm_backend == "cloud"

    @pytest.mark.parametrize(
        ("llm_backend", "no_llm", "chain"),
        [
            ("llama-cpp", False, ["glm-llama"]),
            ("vllm", False, ["paddle-vllm", "glm-llama"]),
            # --no-llm starts no LLM server, so nothing displaces paddle-vllm.
            ("llama-cpp", True, ["paddle-vllm", "glm-llama"]),
        ],
    )
    def test_the_resources_resolve_ocr_beside_the_pipelines_llm_backend(
        self, monkeypatch, llm_backend, no_llm, chain
    ):
        """LocalPipeline hands its LLM backend to ResourceManager.

        Without it the automatic OCR chain on a 24 GB Linux card starts
        PaddleOCR-VL on vLLM beside a llama.cpp LLM, a pair bibr does not hand
        GPU memory between (setup pairs GLM-OCR with it).
        """
        from bibr.ocr import registry

        monkeypatch.setattr(registry.sys, "platform", "linux")
        monkeypatch.setattr(registry.platform, "machine", lambda: "x86_64")
        monkeypatch.setattr(registry, "_cuda_vram_gb", lambda: 24.0)
        pipe = LocalPipeline(
            llm_backend=llm_backend, no_llm=no_llm, ocr_backend="paddle", memory_mode="balanced"
        )
        resources = pipe._resources
        assert [c.backend for c in resources._resolve_ocr_candidates()] == chain
        assert resources._starts_managed_paddle_vllm() is (chain[0] == "paddle-vllm")


# --- PIPELINE_MEMORY_MODE wiring ---


class TestMemoryModeSetting:
    """PIPELINE_MEMORY_MODE must actually be consumed.

    Resolution order: explicit arg/flag > PIPELINE_MEMORY_MODE > RAM
    auto-detect. The setting existed but nothing read it.
    """

    def test_setting_overrides_autodetect(self, monkeypatch):
        from bibr.config import Settings
        from bibr.local.pipeline import _default_memory_mode

        monkeypatch.setattr(Settings.pipeline, "memory_mode", "keep_all")
        assert _default_memory_mode() == "keep_all"

    def test_unset_falls_back_to_ram_detect(self, monkeypatch):
        import bibr.local.pipeline as lp
        from bibr.config import Settings

        monkeypatch.setattr(Settings.pipeline, "memory_mode", None)
        # Pin hardware detection so the RAM fallback is exercised deterministically
        # regardless of the machine the test runs on (e.g. an Apple Silicon dev box).
        monkeypatch.setattr("bibr.local.llm_models.detect_hardware", lambda: (None, None))
        monkeypatch.setattr(lp, "_get_system_memory_gb", lambda: 4.0)
        assert lp._default_memory_mode() == "aggressive"
        monkeypatch.setattr(lp, "_get_system_memory_gb", lambda: 32.0)
        assert lp._default_memory_mode() == "balanced"

    @staticmethod
    def _cgroup_tree(tmp_path, *, own="/", files=None):
        """A fake /proc/self/cgroup and /sys/fs/cgroup; *files* maps relative path to content."""
        proc = tmp_path / "proc_cgroup"
        proc.write_text(f"0::{own}\n")
        root = tmp_path / "cg"
        root.mkdir()
        for rel, content in (files or {}).items():
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)
        return str(proc), str(root)

    def test_cgroup_memory_limit_takes_the_smallest_limit_up_the_tree(self, tmp_path):
        from bibr.local.pipeline import _cgroup_memory_limit_bytes

        proc, root = self._cgroup_tree(
            tmp_path,
            own="/job/step",
            files={
                "job/step/memory.max": "max\n",
                "job/memory.max": f"{6 * 1024**3}\n",
                "memory.max": f"{16 * 1024**3}\n",
            },
        )
        assert _cgroup_memory_limit_bytes(proc, root) == 6 * 1024**3

    def test_cgroup_memory_limit_is_none_without_a_limit(self, tmp_path):
        from bibr.local.pipeline import _cgroup_memory_limit_bytes

        proc, root = self._cgroup_tree(tmp_path, files={"memory.max": "max\n"})
        assert _cgroup_memory_limit_bytes(proc, root) is None
        assert _cgroup_memory_limit_bytes(str(tmp_path / "absent"), str(tmp_path / "none")) is None

    def test_cgroup_memory_limit_reads_cgroup_v1(self, tmp_path):
        from bibr.local.pipeline import _cgroup_memory_limit_bytes

        proc, root = self._cgroup_tree(
            tmp_path, files={"memory/memory.limit_in_bytes": f"{4 * 1024**3}\n"}
        )
        assert _cgroup_memory_limit_bytes(proc, root) == 4 * 1024**3

    @pytest.mark.skipif(not hasattr(os, "sysconf"), reason="reads RAM through os.sysconf")
    def test_system_memory_is_the_cgroup_limit_when_that_is_smaller(self, monkeypatch):
        import bibr.local.pipeline as lp

        # A machine with 64 GB: 4 KiB pages. macOS and Windows never reach this branch.
        monkeypatch.setattr(lp.os, "name", "posix")
        monkeypatch.setattr(
            lp.os, "sysconf", lambda key: 4096 if key == "SC_PAGE_SIZE" else 64 * 1024**3 // 4096
        )
        monkeypatch.setattr("subprocess.run", MagicMock(return_value=MagicMock(returncode=1)))
        monkeypatch.setattr(lp, "_cgroup_memory_limit_bytes", lambda: 8 * 1024**3)
        assert lp._get_system_memory_gb() == 8.0
        assert lp._auto_memory_mode(None, None, lp._get_system_memory_gb()) == "aggressive"
        # cgroup v1 writes "no limit" as a number near 2**63: the machine's RAM stands.
        monkeypatch.setattr(lp, "_cgroup_memory_limit_bytes", lambda: 2**63 - 4096)
        assert lp._get_system_memory_gb() == 64.0
        monkeypatch.setattr(lp, "_cgroup_memory_limit_bytes", lambda: None)
        assert lp._get_system_memory_gb() == 64.0

    def test_auto_memory_mode_rule(self):
        from bibr.local.pipeline import _auto_memory_mode

        # Discrete NVIDIA GPUs with bibr's own LLM server on the card: below
        # 12 GB (an RTX 5070's 12,227 MiB counts as 12) cards run aggressive.
        for llm in ("local", "vllm", "llama-cpp"):
            assert _auto_memory_mode("cuda", 6.0, 64.0, llm_backend=llm) == "aggressive"
            assert _auto_memory_mode("cuda", 8.0, 64.0, llm_backend=llm) == "aggressive"
            assert _auto_memory_mode("cuda", 10.0, 64.0, llm_backend=llm) == "aggressive"
            assert _auto_memory_mode("cuda", 11.0, 64.0, llm_backend=llm) == "aggressive"
            assert _auto_memory_mode("cuda", 12227 / 1024, 64.0, llm_backend=llm) == "balanced"
            assert _auto_memory_mode("cuda", 12.0, 64.0, llm_backend=llm) == "balanced"
            assert _auto_memory_mode("cuda", 24.0, 64.0, llm_backend=llm) == "balanced"

    @pytest.mark.parametrize("llm", [None, "cloud", "llmster"])
    def test_auto_memory_mode_without_a_local_llm_server_keeps_the_8_gb_rule(self, llm):
        """A cloud or remote LLM with local OCR keeps the rule from before the
        12 GB threshold: batches of 8, a resident OCR server and the streaming
        back half on a 10 or 11 GB card."""
        from bibr.local.pipeline import _auto_memory_mode

        assert _auto_memory_mode("cuda", 6.0, 64.0, llm_backend=llm) == "aggressive"
        assert _auto_memory_mode("cuda", 8.0, 64.0, llm_backend=llm) == "aggressive"
        assert _auto_memory_mode("cuda", 8188 / 1024, 64.0, llm_backend=llm) == "aggressive"
        assert _auto_memory_mode("cuda", 10.0, 64.0, llm_backend=llm) == "balanced"
        assert _auto_memory_mode("cuda", 11.0, 64.0, llm_backend=llm) == "balanced"
        assert _auto_memory_mode("cuda", 24.0, 64.0, llm_backend=llm) == "balanced"

    def test_mlx_ignores_the_llm_backend(self):
        from bibr.local.pipeline import _auto_memory_mode

        for llm in (None, "cloud", "vllm-mlx", "rapid-mlx"):
            assert _auto_memory_mode("mlx", 8.0, 8.0, llm_backend=llm) == "aggressive"
            assert _auto_memory_mode("mlx", 16.0, 16.0, llm_backend=llm) == "balanced"

    def test_auto_memory_mode_rule_platforms(self):
        from bibr.local.pipeline import _auto_memory_mode

        # Apple Silicon hands unified memory from OCR to LLM sequentially and
        # the MLX models are small, so 16 GB runs balanced; only ≤8 GB needs
        # aggressive (via the system-RAM rule — accel_gb is unified memory).
        assert _auto_memory_mode("mlx", 8.0, 8.0) == "aggressive"
        assert _auto_memory_mode("mlx", 16.0, 16.0) == "balanced"
        assert _auto_memory_mode("mlx", 32.0, 32.0) == "balanced"
        # No detected accelerator: fall back to total system RAM.
        assert _auto_memory_mode(None, None, 4.0) == "aggressive"
        assert _auto_memory_mode(None, None, 32.0) == "balanced"

    @pytest.mark.parametrize(
        ("llm_backend", "no_llm", "expected"),
        [
            ("cloud", False, "balanced"),
            ("vllm", False, "aggressive"),
            ("llama-cpp", False, "aggressive"),
            # --no-llm never starts the LLM server it names.
            ("vllm", True, "balanced"),
        ],
    )
    def test_pipeline_default_follows_the_llm_backend(
        self, monkeypatch, llm_backend, no_llm, expected
    ):
        """A 10 GB card: aggressive only when bibr's own LLM server shares it."""
        from bibr.config import Settings

        monkeypatch.setattr(Settings.pipeline, "memory_mode", None)
        monkeypatch.setattr("bibr.local.llm_models.detect_hardware", lambda: ("cuda", 10.0))
        monkeypatch.setattr("bibr.local.pipeline._get_system_memory_gb", lambda: 32.0)
        pipeline = LocalPipeline(llm_backend=llm_backend, no_llm=no_llm)
        assert pipeline.memory_mode == expected

    def test_pipeline_default_uses_setting(self, monkeypatch):
        from bibr.config import Settings

        monkeypatch.setattr(Settings.pipeline, "memory_mode", "keep_all")
        assert LocalPipeline(llm_backend="cloud").memory_mode == "keep_all"

    def test_explicit_arg_wins_over_setting(self, monkeypatch):
        from bibr.config import Settings

        monkeypatch.setattr(Settings.pipeline, "memory_mode", "keep_all")
        pipe = LocalPipeline(memory_mode="aggressive", llm_backend="cloud")
        assert pipe.memory_mode == "aggressive"


# --- run mode: LocalPipeline(mode=...) ---

_RUN_MODE_ENV = (
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "LANGEXTRACT_API_KEY",
    "ANTHROPIC_API_KEY",
    "CLAUDE_API_KEY",
    "GROQ_API_KEY",
    "OPENAI_API_KEY",
    "LLM_API_KEY",
    "LLM_BASE_URL",
    "LLM_PROVIDER",
    "LLM_MODEL",
    "LLM_BACKEND",
    "PIPELINE_MODE",
    "OCR_BACKEND",
)


@pytest.fixture
def keyless_settings(monkeypatch):
    """Settings for a machine with no LLM configured, whatever the test environment holds."""
    from bibr.config import GlobalSettings

    for var in _RUN_MODE_ENV:
        monkeypatch.delenv(var, raising=False)
    return GlobalSettings()


@pytest.fixture
def keyed_settings(keyless_settings):
    keyless_settings.GOOGLE_API_KEY = "test-key"
    return keyless_settings


class TestLocalPipelineMode:
    def test_standard_takes_the_cloud_backends_semantics(self, keyless_settings):
        pipe = LocalPipeline(mode="standard", settings=keyless_settings)
        assert pipe.mode == "standard"
        assert pipe._config.mode == "standard"
        assert pipe.llm_backend == "cloud"
        assert pipe._config.llm_backend == "cloud"

    def test_standard_does_not_start_a_managed_llm_server(self, keyless_settings):
        pipe = LocalPipeline(mode="standard", llm_backend="vllm", settings=keyless_settings)
        assert pipe.llm_backend == "cloud"
        assert pipe._resources._llm_backend == "cloud"

    def test_xl_keeps_the_requested_backend(self, keyless_settings):
        pipe = LocalPipeline(mode="xl", llm_backend="vllm", settings=keyless_settings)
        assert pipe.mode == "xl"
        assert pipe.llm_backend == "vllm"

    def test_no_llm_stays_xl(self, keyless_settings):
        """Structure only is not standard: it never takes the tagger overlay."""
        pipe = LocalPipeline(no_llm=True, mode="standard", settings=keyless_settings)
        assert pipe.mode == "xl"
        assert pipe._config.mode == "xl"
        assert pipe._settings_for(pipe._config).ml.front_tagger_mode == "off"

    def test_default_and_auto_with_no_llm_configured_are_standard(self, keyless_settings):
        for requested in (None, "auto"):
            pipe = LocalPipeline(mode=requested, settings=keyless_settings)
            assert pipe.mode == "standard"

    def test_default_with_a_stray_key_stays_standard_while_auto_resolves_xl(self, keyed_settings):
        assert LocalPipeline(mode=None, settings=keyed_settings).mode == "standard"
        assert LocalPipeline(mode="auto", settings=keyed_settings).mode == "xl"

    def test_legacy_mode_aliases_resolve_cleanly(self, keyed_settings):
        assert LocalPipeline(mode="lite", settings=keyed_settings).mode == "standard"
        assert LocalPipeline(mode="fast", settings=keyed_settings).mode == "standard"
        assert LocalPipeline(mode="full", settings=keyed_settings).mode == "xl"

    def test_pipeline_mode_setting_decides_when_no_flag_is_given(self, monkeypatch):
        from bibr.config import GlobalSettings

        for var in _RUN_MODE_ENV:
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("PIPELINE_MODE", "xl")
        assert LocalPipeline(settings=GlobalSettings()).mode == "xl"
        monkeypatch.setenv("PIPELINE_MODE", "standard")
        monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
        assert LocalPipeline(settings=GlobalSettings()).mode == "standard"

    def test_the_argument_wins_over_the_setting(self, monkeypatch):
        from bibr.config import GlobalSettings

        for var in _RUN_MODE_ENV:
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("PIPELINE_MODE", "standard")
        assert LocalPipeline(mode="xl", settings=GlobalSettings()).mode == "xl"

    def test_unknown_mode_is_rejected(self, keyless_settings):
        from bibr.exceptions import InputValidationError

        with pytest.raises(InputValidationError, match="Unknown run mode"):
            LocalPipeline(mode="turbo", settings=keyless_settings)

    def test_the_mode_and_the_backend_decide_about_the_front_tagger(self, keyed_settings):
        standard = LocalPipeline(mode="standard", settings=keyed_settings)
        cloud = LocalPipeline(mode="xl", settings=keyed_settings)
        local = LocalPipeline(mode="xl", llm_backend="vllm", settings=keyed_settings)
        assert standard._settings_for(standard._config).ml.front_tagger_mode == "only"
        assert cloud._settings_for(cloud._config).ml.front_tagger_mode == "off"
        assert local._settings_for(local._config).ml.front_tagger_mode == "first"
        assert cloud.settings.ml.front_tagger_mode == keyed_settings.ml.front_tagger_mode

    def test_the_standard_overlay_leaves_the_pipelines_own_settings_alone(self, keyless_settings):
        pipe = LocalPipeline(mode="standard", settings=keyless_settings)
        before = pipe.settings.ml.front_tagger_mode
        assert pipe._settings_for(pipe._config) is not pipe.settings
        assert pipe.settings.ml.front_tagger_mode == before

    def test_a_standard_run_reports_no_llm_usage(self, keyless_settings):
        """A standard run builds no client, so there is nothing to ask for token counts."""
        pipe = LocalPipeline(mode="standard", settings=keyless_settings)
        assert pipe.llm_usage_snapshot() == {}


class TestLocalPipelineOcrRoute:
    """A standard run reads the PDF text layer unless the caller chose an OCR route."""

    def _route(self, pipe) -> str:
        assert pipe._resources.ocr_backend == pipe.ocr_backend
        return pipe.ocr_backend

    def test_standard_without_an_ocr_choice_reads_the_text_layer(self, keyless_settings):
        assert (
            self._route(LocalPipeline(mode="standard", settings=keyless_settings)) == "text-layer"
        )

    @pytest.mark.parametrize(
        ("kwargs", "backend"),
        [
            ({"ocr_backend": "paddle"}, "paddle"),
            ({"ocr_backend": "glm-llama"}, "glm-llama"),
            ({"ocr_url": "http://127.0.0.1:8118"}, "paddle-http"),
            ({"ocr_requested": True}, "paddle"),
            ({"ocr_profile": "glm"}, "paddle"),
        ],
        ids=["paddle", "glm-llama", "server-url", "caller-says-so", "profile"],
    )
    def test_standard_with_an_ocr_choice_keeps_that_route(self, keyless_settings, kwargs, backend):
        pipe = LocalPipeline(mode="standard", settings=keyless_settings, **kwargs)
        assert self._route(pipe) == backend

    @pytest.mark.parametrize(
        ("variable", "value", "backend"),
        [("OCR_BACKEND", "paddle", "paddle"), ("OCR_PROFILE", "glm", "paddle")],
    )
    def test_standard_with_an_ocr_route_set_in_the_environment_keeps_it(
        self, monkeypatch, variable, value, backend
    ):
        from bibr.config import GlobalSettings

        for var in _RUN_MODE_ENV:
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv(variable, value)
        pipe = LocalPipeline(mode="standard", settings=GlobalSettings())
        assert self._route(pipe) == backend

    def test_the_caller_can_say_no_even_when_a_backend_is_named(self, keyless_settings):
        pipe = LocalPipeline(
            mode="standard", ocr_backend="paddle", ocr_requested=False, settings=keyless_settings
        )
        assert self._route(pipe) == "text-layer"

    def test_default_with_no_llm_is_a_standard_run_and_reads_the_text_layer(self, keyless_settings):
        assert self._route(LocalPipeline(settings=keyless_settings)) == "text-layer"

    def test_xl_keeps_the_automatic_chain(self, keyed_settings):
        assert self._route(LocalPipeline(mode="xl", settings=keyed_settings)) == "paddle"

    def test_no_llm_is_an_xl_run_and_keeps_the_automatic_chain(self, keyless_settings):
        assert self._route(LocalPipeline(no_llm=True, settings=keyless_settings)) == "paddle"

    def test_the_text_layer_route_leaves_the_gpu_to_the_classifiers(self, keyless_settings):
        """No managed OCR server starts, so no share of the card is held back for one."""
        from bibr.local.pipeline import _managed_gpu_fraction

        assert _managed_gpu_fraction("cloud", "text-layer", keyless_settings) == 0.0
