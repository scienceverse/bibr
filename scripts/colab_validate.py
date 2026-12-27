#!/usr/bin/env python3
"""Reusable Google Colab GPU large-scale extraction & validation driver for bibr.

Orchestrates one or more Google Colab GPU VMs via the ``colab`` CLI to run
high-throughput standard-mode extraction (``bibr serve --standard --ocr text-layer``),
optionally hot-patching local uncommitted ``bibr/`` edits onto a warm session,
downloading extracted JSONs, scoring against gold via ``evaluation.evaluate``,
and gating regressions via ``evaluation.compare_runs --fail-on-regression``.

Examples
--------
1. Quick validation on a local PDF folder (private or OA) with regression gate:

    python scripts/colab_validate.py \
        --pdf-dir /path/to/cohort_pdfs \
        --output-dir /tmp/colab_run \
        --gold-dir /path/to/cohort_gold \
        --baseline-score /path/to/baseline_core_v8.json \
        --gpu L4,T4 --workers 2

2. Large-scale parallel OA extraction across 4 Colab GPUs from a URL manifest:

    python scripts/colab_validate.py \
        --url-manifest /path/to/oa_urls.tsv \
        --output-dir /tmp/oa_extracts \
        --shards 4 --gpu L4,T4 --workers 2 --gzip

3. Fast recursive edit-test loop on a warm Colab session (skips reinstall):

    python scripts/colab_validate.py \
        --pdf-dir /path/to/cohort_pdfs \
        --output-dir /tmp/iter2 \
        --session-prefix bibr-dev --keep-session --apply-local-diff
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import io
import json
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO_URL = "https://github.com/scienceverse/bibr.git"
DEFAULT_WORK_DIR = "/content/bibr-work"
DEFAULT_CHUNK_BYTES = 2 * 1024 * 1024  # 2 MiB max upload payload avoids Colab proxy SSL EOFs

_IPV4_COLAB_WRAPPER = """\
import socket, sys
_orig_gai = socket.getaddrinfo
def _ipv4_gai(host, port, family=0, type=0, proto=0, flags=0):
    if family in (0, socket.AF_UNSPEC):
        try:
            res = _orig_gai(host, port, socket.AF_INET, type, proto, flags)
            if res:
                return res
        except OSError:
            pass
    return _orig_gai(host, port, family, type, proto, flags)
socket.getaddrinfo = _ipv4_gai
from colab_cli.cli import main
sys.exit(main())
"""


def detect_ssh_identity(explicit: Path | None = None) -> Path | None:
    """Return an SSH private key path whose matching ``.pub`` exists, or ``None``."""
    if explicit is not None:
        p = explicit.expanduser()
        return p if p.is_file() else None
    ssh_dir = Path.home() / ".ssh"
    if not ssh_dir.is_dir():
        return None
    for name in ("id_ed25519", "id_ecdsa", "bibr_gpu_ed25519", "id_rsa"):
        cand = ssh_dir / name
        if cand.is_file() and (ssh_dir / f"{name}.pub").is_file():
            return cand
    for pub in sorted(ssh_dir.glob("*.pub")):
        priv = pub.with_suffix("")
        if priv.is_file():
            return priv
    return None


def _colab_python_from_script(colab_bin: str) -> str | None:
    """Return the Python interpreter from a ``colab`` CLI script's shebang, if any."""
    try:
        first = Path(colab_bin).read_text(encoding="utf-8", errors="ignore").splitlines()[0]
    except (OSError, IndexError):
        return None
    if first.startswith("#!") and "python" in first.lower():
        interp = first[2:].strip().split()[0]
        if Path(interp).is_file():
            return interp
    return None


def _ensure_ipv4_colab_shim() -> str | None:
    """Create a tiny IPv4-first wrapper script for ``colab`` to avoid flaky IPv6 SSL EOFs."""
    colab_bin = shutil.which("colab")
    if not colab_bin:
        return None
    py = _colab_python_from_script(colab_bin)
    if not py:
        return None
    shim = Path(tempfile.gettempdir()) / "bibr-colab-configs" / "colab-ipv4"
    shim.parent.mkdir(parents=True, exist_ok=True)
    content = f"#!{py}\n{_IPV4_COLAB_WRAPPER}"
    if not shim.is_file() or shim.read_text(encoding="utf-8", errors="ignore") != content:
        shim.write_text(content, encoding="utf-8")
        shim.chmod(0o755)
    return str(shim)


def build_colab_argv(args: list[str], *, config_path: Path, prefer_ipv4: bool = True) -> list[str]:
    """Construct the ``colab`` CLI argv, using the IPv4-preferring shim when enabled."""
    colab_bin = (
        (_ensure_ipv4_colab_shim() if prefer_ipv4 else None) or shutil.which("colab") or "colab"
    )
    return [colab_bin, "--config", str(config_path), *args]


def sanitize_run_name(name: str) -> str:
    """Sanitize a run/cohort name for use as a remote subdirectory under ``work_dir/runs``."""
    cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name.strip())
    return cleaned.strip("._-") or "default"


def split_bytes(data: bytes, max_part_bytes: int = DEFAULT_CHUNK_BYTES) -> list[bytes]:
    """Slice *data* into contiguous parts each at most *max_part_bytes* long."""
    if max_part_bytes < 1:
        raise ValueError("max_part_bytes must be >= 1")
    if not data:
        return [b""]
    return [data[i : i + max_part_bytes] for i in range(0, len(data), max_part_bytes)]


def parse_extra_env(items: list[str] | None) -> dict[str, str]:
    """Parse repeatable ``KEY=VAL`` CLI flags into an environment dictionary."""
    out: dict[str, str] = {}
    for raw in items or []:
        if "=" not in raw:
            raise ValueError(f"Expected KEY=VAL for --env, got: {raw!r}")
        k, v = raw.split("=", 1)
        k = k.strip()
        if not k:
            raise ValueError(f"Empty environment variable name in --env {raw!r}")
        out[k] = v
    return out


@dataclass(frozen=True)
class ShardSpec:
    """One Colab GPU shard's inputs and session metadata."""

    index: int
    session_name: str
    config_path: Path
    items: tuple[str, ...]
    mode: str  # "pdf" or "url"


def parse_gpu_preferences(raw: str) -> list[str]:
    """Parse a comma-separated GPU fallback list such as ``'L4,T4'``."""
    gpus = [g.strip().upper() for g in raw.split(",") if g.strip()]
    if not gpus:
        raise ValueError("At least one GPU type must be provided (e.g. 'L4,T4').")
    return gpus


def shard_items(items: list[str], num_shards: int) -> list[list[str]]:
    """Round-robin shard *items* across up to *num_shards* non-empty buckets.

    Round-robin balances heavy/long PDFs better than contiguous slices when
    inputs are grouped by journal or corpus.
    """
    if num_shards < 1:
        raise ValueError("num_shards must be >= 1")
    if not items:
        return []
    k = min(num_shards, len(items))
    buckets: list[list[str]] = [[] for _ in range(k)]
    for idx, item in enumerate(items):
        buckets[idx % k].append(item)
    return buckets


def collect_local_pdfs(
    *,
    pdf_dir: Path | None = None,
    manifest: Path | None = None,
    limit: int | None = None,
) -> list[Path]:
    """Collect deduplicated local PDF paths from a directory or line-per-path manifest."""
    paths: list[Path] = []
    seen: set[Path] = set()
    if pdf_dir is not None:
        for p in sorted(pdf_dir.glob("*.pdf")):
            rp = p.resolve()
            if rp.is_file() and rp not in seen:
                seen.add(rp)
                paths.append(rp)
    if manifest is not None:
        for line in manifest.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            rp = Path(s).expanduser().resolve()
            if rp.is_file() and rp not in seen:
                seen.add(rp)
                paths.append(rp)
    if limit is not None and limit > 0:
        paths = paths[:limit]
    return paths


def parse_url_manifest(manifest: Path, limit: int | None = None) -> list[tuple[str, str]]:
    """Parse a URL manifest of ``paper_id<TAB>url`` or plain ``url`` lines."""
    entries: list[tuple[str, str]] = []
    seen_ids: set[str] = set()
    for idx, raw in enumerate(manifest.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "\t" in line:
            pid, url = (part.strip() for part in line.split("\t", 1))
        elif "," in line and not line.lower().startswith("http"):
            pid, url = (part.strip() for part in line.split(",", 1))
        else:
            url = line
            stem = Path(url.split("?", 1)[0]).stem or f"paper_{idx:06d}"
            pid = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in stem)
        if not url.lower().startswith(("http://", "https://")):
            continue
        if pid in seen_ids:
            pid = f"{pid}_{idx}"
        seen_ids.add(pid)
        entries.append((pid, url))
    if limit is not None and limit > 0:
        entries = entries[:limit]
    return entries


def build_local_patch_bundle(repo_root: Path) -> dict[str, Any]:
    """Capture uncommitted edits & new files under ``bibr/`` and ``native/`` for Colab."""
    git_bin = shutil.which("git") or "git"
    diff_proc = subprocess.run(  # noqa: S603 - fixed local git diff command
        [git_bin, "-C", str(repo_root), "diff", "HEAD", "--", "bibr/", "native/"],
        capture_output=True,
        text=True,
        check=True,
    )
    untracked_proc = subprocess.run(  # noqa: S603 - fixed local git ls-files command
        [
            git_bin,
            "-C",
            str(repo_root),
            "ls-files",
            "--others",
            "--exclude-standard",
            "--",
            "bibr/",
            "native/",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    allowed_suffixes = (".py", ".pyx", ".toml", ".md", ".txt", ".in")
    new_files: dict[str, str] = {}
    for rel in untracked_proc.stdout.splitlines():
        rel = rel.strip()
        if not rel or not rel.endswith(allowed_suffixes):
            continue
        full = repo_root / rel
        if full.is_file():
            new_files[rel] = base64.b64encode(full.read_bytes()).decode("ascii")
    return {
        "diff_b64": base64.b64encode(diff_proc.stdout.encode("utf-8")).decode("ascii"),
        "new_files": new_files,
    }


def make_tar_chunks(files: list[Path], max_chunk_bytes: int = DEFAULT_CHUNK_BYTES) -> list[bytes]:
    """Pack *files* into one or more uncompressed tar buffers bounded by *max_chunk_bytes*.

    Uncompressed tar is fast for already-compressed PDFs and avoids proxy EOFs
    from oversized single uploads.
    """
    groups: list[list[Path]] = []
    cur: list[Path] = []
    cur_bytes = 0
    for path in files:
        size = path.stat().st_size + 1024
        if cur and cur_bytes + size > max_chunk_bytes:
            groups.append(cur)
            cur, cur_bytes = [], 0
        cur.append(path)
        cur_bytes += size
    if cur:
        groups.append(cur)

    chunks: list[bytes] = []
    for group in groups:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            for path in group:
                tar.add(path, arcname=path.name)
        chunks.append(buf.getvalue())
    return chunks


def run_colab_cmd(
    args: list[str],
    *,
    config_path: Path,
    stdin_text: str | None = None,
    retries: int = 6,
    retry_delay: float = 3.0,
    stream: bool = False,
    label: str = "",
    prefer_ipv4: bool = True,
    cmd_timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute a ``colab`` CLI command with IPv4 preference and transient retry handling."""
    cmd = build_colab_argv(args, config_path=config_path, prefer_ipv4=prefer_ipv4)
    last_exc: Exception | None = None
    last_proc: subprocess.CompletedProcess[str] | None = None

    for attempt in range(1, retries + 1):
        try:
            if stream:
                proc = subprocess.Popen(  # noqa: S603 - explicit colab CLI argv, no shell
                    cmd,
                    stdin=subprocess.PIPE if stdin_text is not None else None,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                if stdin_text is not None and proc.stdin is not None:
                    proc.stdin.write(stdin_text)
                    proc.stdin.close()
                lines: list[str] = []
                assert proc.stdout is not None
                for line in proc.stdout:
                    prefix = f"[{label}] " if label else ""
                    sys.stdout.write(f"{prefix}{line}")
                    sys.stdout.flush()
                    lines.append(line)
                rc = proc.wait()
                out = "".join(lines)
                res = subprocess.CompletedProcess(cmd, rc, stdout=out, stderr="")
            else:
                res = subprocess.run(  # noqa: S603 - explicit colab CLI argv, no shell
                    cmd,
                    input=stdin_text,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=cmd_timeout,
                )
            last_proc = res
            if res.returncode == 0:
                return res
            combined = (res.stdout or "") + "\n" + (res.stderr or "")
            transient = any(
                marker in combined
                for marker in (
                    "SSLEOFError",
                    "EOF occurred in violation of protocol",
                    "SSL",
                    "WebSocketConnectionClosedException",
                    "Connection is already closed",
                    "Connection was lost",
                    "socket is already closed",
                    "ConnectionResetError",
                    "BrokenPipeError",
                    "ConnectionError",
                    "ChunkedEncodingError",
                    "RemoteDisconnected",
                    "Read timed out",
                    "timed out",
                    "502",
                    "503",
                    "504",
                    "Bad Gateway",
                )
            )
            if not transient or attempt == retries:
                return res
            sleep_s = min(retry_delay * attempt, 15.0)
            sys.stderr.write(
                f"[{label or 'colab'}] transient transport error on attempt {attempt}/{retries}, "
                f"retrying in {sleep_s:.0f}s...\n"
            )
            time.sleep(sleep_s)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt == retries:
                raise
            time.sleep(min(retry_delay * attempt, 15.0))

    if last_proc is not None:
        return last_proc
    assert last_exc is not None
    raise last_exc


def ensure_colab_session(
    *,
    session_name: str,
    config_path: Path,
    gpus: list[str],
    retries: int = 3,
) -> str:
    """Reuse an active session in *config_path* or allocate a new one with GPU fallback."""
    if config_path.is_file():
        try:
            state = json.loads(config_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            state = {}
        if session_name in state:
            probe = run_colab_cmd(
                ["exec", "-s", session_name, "--timeout", "60"],
                config_path=config_path,
                stdin_text="print('COLAB_WARM_OK', flush=True)\n",
                retries=min(retries, 2),
                label=session_name,
                cmd_timeout=90,
            )
            if probe.returncode == 0 and "COLAB_WARM_OK" in probe.stdout:
                return str(state[session_name].get("accelerator") or "REUSED")

    errors: list[str] = []
    for gpu in gpus:
        res = run_colab_cmd(
            ["new", "--gpu", gpu, "-s", session_name],
            config_path=config_path,
            retries=retries,
            label=session_name,
        )
        if res.returncode == 0:
            return gpu
        errors.append(f"{gpu}: {(res.stderr or res.stdout).strip()[-240:]}")
    raise RuntimeError(f"Failed to allocate Colab GPU for {session_name}: {'; '.join(errors)}")


def build_bootstrap_script(
    *,
    repo_url: str,
    git_ref: str,
    work_dir: str,
    patch_bundle: dict[str, Any] | None,
    install_native: bool = False,
) -> str:
    """Generate the remote Python bootstrap script executed inside Colab."""
    patch_json = json.dumps(patch_bundle) if patch_bundle is not None else "null"
    return textwrap.dedent(
        f"""\
        import base64, json, os, shutil, subprocess, sys
        from pathlib import Path

        WORK = Path({work_dir!r})
        SRC = WORK / "src"
        VENV = WORK / ".venv"
        PY = VENV / "bin" / "python"
        INSTALL_NATIVE = {install_native!r}
        WORK.mkdir(parents=True, exist_ok=True)
        for sub in ("hf-cache", "ort-cache", "xdg-cache", "in_pdfs", "out_json", "logs"):
            (WORK / sub).mkdir(parents=True, exist_ok=True)

        def run(cmd, cwd=None, check=True):
            print("$", " ".join(cmd), flush=True)
            p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in p.stdout:
                print(line, end="", flush=True)
            rc = p.wait()
            if check and rc != 0:
                raise RuntimeError(f"Command failed (rc={{rc}}): {{cmd}}")
            return rc

        run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader"], check=False)

        if not (SRC / ".git").exists():
            run(["git", "clone", "--depth", "1", "--branch", {git_ref!r}, {repo_url!r}, str(SRC)])
        else:
            run(["git", "-C", str(SRC), "checkout", "--", "."], check=False)
            run(["git", "-C", str(SRC), "clean", "-fd", "bibr/", "native/"], check=False)
            run(["git", "-C", str(SRC), "fetch", "--depth", "1", "origin", {git_ref!r}], check=False)
            run(["git", "-C", str(SRC), "checkout", "FETCH_HEAD"], check=False)

        patch_bundle = json.loads({patch_json!r})
        if patch_bundle:
            diff_bytes = base64.b64decode(patch_bundle.get("diff_b64") or "")
            if diff_bytes.strip():
                patch_file = WORK / "local.patch"
                patch_file.write_bytes(diff_bytes)
                run(["git", "-C", str(SRC), "apply", "--whitespace=nowarn", str(patch_file)])
            for rel, b64_data in (patch_bundle.get("new_files") or {{}}).items():
                target = SRC / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(base64.b64decode(b64_data))
            print(f"[PATCH] Applied local diff ({{len(diff_bytes)}}B) + {{len(patch_bundle.get('new_files') or {{}})}} new file(s)", flush=True)

        uv = shutil.which("uv")
        if not uv:
            run([sys.executable, "-m", "pip", "install", "-q", "uv"])
            uv = shutil.which("uv") or "uv"

        if not PY.exists():
            run([uv, "venv", "--python", "3.13", str(VENV)])
            run([uv, "pip", "install", "--python", str(PY), "-e", f"{{SRC}}[local,serve]"])
            # Ensure GPU onnxruntime wins over CPU onnxruntime (Colab/pip dependency gotcha).
            # 1.26.0 is the GPU build uv.lock pins: the last one built for CUDA 12, which
            # every NVIDIA driver from 525 on runs (later builds need CUDA 13 and driver
            # 580 or newer). [cuda,cudnn] installs the CUDA libraries it loads.
            run([uv, "pip", "uninstall", "--python", str(PY), "onnxruntime"], check=False)
            run([uv, "pip", "install", "--python", str(PY), "onnxruntime-gpu[cuda,cudnn]==1.26.0"])

        if INSTALL_NATIVE:
            native_dir = SRC / "native"
            if not (native_dir / "pyproject.toml").is_file():
                raise RuntimeError(f"--native requested, but {{native_dir / 'pyproject.toml'}} does not exist on this ref")
            shutil.rmtree(native_dir / "build", ignore_errors=True)
            cmd = [uv, "pip", "install", "--python", str(PY), "--no-deps", "--reinstall"]
            constraints = native_dir / "build-constraints.txt"
            if constraints.is_file():
                cmd.extend(["--build-constraints", str(constraints)])
            cmd.append(str(native_dir))
            run(cmd)
        else:
            run([uv, "pip", "uninstall", "--python", str(PY), "bibr-native"], check=False)

        native_check = (
            "from bibr.utils.native import format_status; "
            "lvl, msg = format_status(); "
            "print('NATIVE_STATUS=', lvl, msg)"
        )
        run([str(PY), "-c", native_check], check=False)

        # Run a one-node graph on the GPU: a GPU build lists CUDAExecutionProvider even
        # when its CUDA libraries cannot load, and then runs every model on the CPU.
        cuda_check = "; ".join([
            "import numpy as np, onnxruntime as ort",
            "getattr(ort, 'preload_dlls', lambda: None)()",
            "model = bytes.fromhex('08081204626962723a350a0e0a01780a017812017922034164641201675a0f0a0178120a0a08080112040a020801620f0a0179120a0a08080112040a02080142040a00100d')",
            "s = ort.InferenceSession(model, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])",
            "s.run(None, dict(x=np.ones(1, dtype=np.float32)))",
            "print('ORT_SESSION_PROVIDERS=', s.get_providers())",
        ])
        out = subprocess.check_output([str(PY), "-c", cuda_check], text=True).strip()
        print(out, flush=True)
        if "ORT_SESSION_PROVIDERS= ['CUDAExecutionProvider'" not in out:
            raise RuntimeError(f"ONNX Runtime did not run a graph on the GPU in the Colab venv: {{out}}")
        print("BOOTSTRAP_OK", flush=True)
        """
    )


def build_remote_extract_script(
    *,
    work_dir: str,
    mode: str,
    workers: int,
    concurrency: int,
    gzip_out: bool,
    url_entries: list[tuple[str, str]] | None = None,
    run_dir: str | None = None,
    force_reextract: bool = False,
    extra_env: dict[str, str] | None = None,
) -> str:
    """Generate the remote multi-worker ``bibr serve`` extraction script."""
    entries_json = json.dumps(url_entries or [])
    extra_env_json = json.dumps(extra_env or {})
    effective_run_dir = run_dir or work_dir
    return textwrap.dedent(
        f"""\
        import concurrent.futures, gzip, json, os, signal, subprocess, sys, time, urllib.request
        from pathlib import Path

        WORK = Path({work_dir!r})
        RUN_DIR = Path({effective_run_dir!r})
        PY = WORK / ".venv" / "bin" / "python"
        BIBR = WORK / ".venv" / "bin" / "bibr"
        IN_DIR = RUN_DIR / "in_pdfs"
        OUT_DIR = RUN_DIR / "out_json"
        LOG_DIR = WORK / "logs"
        IN_DIR.mkdir(parents=True, exist_ok=True)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        if {force_reextract!r}:
            for old in OUT_DIR.iterdir():
                if old.is_file():
                    old.unlink()
        MODE = {mode!r}
        WORKERS = {workers}
        CONCURRENCY = {concurrency}
        GZIP_OUT = {gzip_out!r}

        if MODE == "url":
            entries = json.loads({entries_json!r})
            def _fetch(item):
                pid, url = item
                dest = IN_DIR / f"{{pid}}.pdf"
                if dest.is_file() and dest.stat().st_size > 1024:
                    return (pid, True, "cached")
                req = urllib.request.Request(url, headers={{"User-Agent": "bibr-colab-validate/1.0"}})
                for attempt in range(3):
                    try:
                        with urllib.request.urlopen(req, timeout=45) as resp:
                            data = resp.read()
                        if b"%PDF-" not in data[:1024]:
                            return (pid, False, "not_pdf")
                        dest.write_bytes(data)
                        return (pid, True, f"{{len(data)}}B")
                    except Exception as e:
                        if attempt == 2:
                            return (pid, False, str(e))
                        time.sleep(1.5 * (attempt + 1))
                return (pid, False, "failed")

            t_dl = time.time()
            ok_dl = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
                for pid, ok, msg in ex.map(_fetch, entries):
                    if ok:
                        ok_dl += 1
                    else:
                        print(f"[DL_FAIL] {{pid}}: {{msg}}", flush=True)
            print(f"[DL] Ready {{ok_dl}}/{{len(entries)}} PDFs in {{time.time()-t_dl:.1f}}s", flush=True)

        pdfs = sorted(IN_DIR.glob("*.pdf"))
        if not pdfs:
            raise RuntimeError("No PDFs found to extract in " + str(IN_DIR))

        env = {{
            **os.environ,
            "HF_HOME": str(WORK / "hf-cache"),
            "XDG_CACHE_HOME": str(WORK / "xdg-cache"),
            "BIBR_ORT_CACHE_DIR": str(WORK / "ort-cache"),
            "CROSSREF_ENRICH": "false",
            "ROR_ENRICH": "false",
            "BIBR_RESOLVER_ENRICH": "false",
            "OCR_MODE": "text-layer",
            "EXTRACT_MODE": "standard",
            **json.loads({extra_env_json!r}),
        }}

        def _reap_gpu_workers():
            subprocess.run(["pkill", "-9", "-f", "bibr serve"], check=False)
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                    text=True,
                )
                for ln in out.splitlines():
                    ps = ln.strip()
                    if ps.isdigit() and int(ps) != os.getpid():
                        try:
                            os.kill(int(ps), signal.SIGKILL)
                        except OSError:
                            pass
            except Exception:
                pass
            time.sleep(1.0)

        ports = [8200 + i for i in range(WORKERS)]
        _reap_gpu_workers()
        procs = []
        t_boot = time.time()
        try:
            for port in ports:
                log_fh = open(LOG_DIR / f"worker_{{port}}.log", "w")
                cmd = [str(BIBR), "serve", "--host", "127.0.0.1", "--port", str(port), "--standard", "--ocr", "text-layer"]
                procs.append((port, subprocess.Popen(cmd, env=env, stdout=log_fh, stderr=subprocess.STDOUT), log_fh))

            # Wait for all workers' /health endpoint
            deadline = time.time() + 240
            ready = set()
            while len(ready) < len(ports) and time.time() < deadline:
                for port in ports:
                    if port in ready:
                        continue
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{{port}}/health", timeout=2) as r:
                            if r.status == 200:
                                ready.add(port)
                    except Exception:
                        pass
                if len(ready) < len(ports):
                    time.sleep(1.0)
            if len(ready) < len(ports):
                raise RuntimeError(f"Only {{len(ready)}}/{{len(ports)}} workers became healthy")
            print(f"[POOL] {{len(ports)}} GPU workers ready in {{time.time()-t_boot:.1f}}s", flush=True)

            # Use requests from the venv? Standard library multipart POST keeps this script zero-dep!
            def _post_pdf(args):
                idx, pdf_path = args
                port = ports[idx % len(ports)]
                out_name = f"{{pdf_path.stem}}.json.gz" if GZIP_OUT else f"{{pdf_path.stem}}.json"
                out_path = OUT_DIR / out_name
                if out_path.is_file() and out_path.stat().st_size > 100:
                    return {{"paper_id": pdf_path.stem, "status": "cached", "wall_s": 0.0}}
                t0 = time.time()
                boundary = "----BibrColabBoundary7MA4YWxkTrZu0gW"
                data = pdf_path.read_bytes()
                body = (
                    f"--{{boundary}}\\r\\n"
                    f'Content-Disposition: form-data; name="file"; filename="{{pdf_path.name}}"\\r\\n'
                    f"Content-Type: application/pdf\\r\\n\\r\\n"
                ).encode("utf-8") + data + f"\\r\\n--{{boundary}}--\\r\\n".encode("utf-8")
                url = f"http://127.0.0.1:{{port}}/papers/extract"
                req = urllib.request.Request(
                    url,
                    data=body,
                    method="POST",
                    headers={{"Content-Type": f"multipart/form-data; boundary={{boundary}}"}},
                )
                try:
                    with urllib.request.urlopen(req, timeout=300) as resp:
                        raw = resp.read()
                    if GZIP_OUT:
                        out_path.write_bytes(gzip.compress(raw))
                    else:
                        out_path.write_bytes(raw)
                    obj = json.loads(raw)
                    warns = [w.get("code") if isinstance(w, dict) else str(w) for w in ((obj.get("extraction") or {{}}).get("warnings") or [])]
                    return {{
                        "paper_id": pdf_path.stem,
                        "status": "ok",
                        "wall_s": round(time.time() - t0, 2),
                        "n_authors": len(obj.get("author") or []),
                        "n_refs": len(obj.get("bib") or []),
                        "warnings": warns,
                    }}
                except Exception as exc:
                    return {{"paper_id": pdf_path.stem, "status": "err", "wall_s": round(time.time() - t0, 2), "error": str(exc)[:300]}}

            t_run = time.time()
            ok = err = 0
            telem_path = OUT_DIR / "telemetry.jsonl"
            with open(telem_path, "w", encoding="utf-8") as tfh:
                with concurrent.futures.ThreadPoolExecutor(max_workers=CONCURRENCY) as ex:
                    for done_i, rec in enumerate(ex.map(_post_pdf, enumerate(pdfs)), start=1):
                        tfh.write(json.dumps(rec) + "\\n")
                        if rec["status"] in ("ok", "cached"):
                            ok += 1
                        else:
                            err += 1
                            print(f"[ERR] {{rec['paper_id']}}: {{rec.get('error')}}", flush=True)
                        if done_i % 10 == 0 or done_i == len(pdfs):
                            el = max(time.time() - t_run, 0.01)
                            print(f"[PROGRESS] {{done_i}}/{{len(pdfs)}} ok={{ok}} err={{err}} rate={{done_i/el:.2f}} p/s", flush=True)
            wall = max(time.time() - t_run, 0.01)
            print(f"[EXTRACT_DONE] ok={{ok}}/{{len(pdfs)}} err={{err}} wall={{wall:.1f}}s ({{ok/wall:.2f}} p/s)", flush=True)
        finally:
            for _port, p, fh in procs:
                try:
                    p.send_signal(signal.SIGTERM)
                    p.wait(timeout=10)
                except Exception:
                    try:
                        p.kill()
                    except Exception:
                        pass
                fh.close()
            _reap_gpu_workers()
        """
    )


def _rsync_ssh_transport(
    *,
    session_name: str,
    config_path: Path,
    ssh_identity: Path,
    prefer_ipv4: bool = True,
) -> str:
    """Build the ``rsync -e`` SSH transport string using ``colab ssh --proxy-mode``."""
    proxy_argv = build_colab_argv(
        ["ssh", "--proxy-mode", "--force", "-i", str(ssh_identity), "-s", session_name],
        config_path=config_path,
        prefer_ipv4=prefer_ipv4,
    )
    proxy_cmd = shlex.join(proxy_argv)
    return (
        f"ssh -i {shlex.quote(str(ssh_identity))} "
        "-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR "
        "-o ServerAliveInterval=15 -o ServerAliveCountMax=3 "
        f"-o ProxyCommand={shlex.quote(proxy_cmd)}"
    )


def upload_pdfs_rsync(
    *,
    session_name: str,
    config_path: Path,
    run_dir: str,
    pdfs: list[Path],
    ssh_identity: Path,
    retries: int,
    prefer_ipv4: bool = True,
) -> bool:
    """Upload *pdfs* at streaming speed via ``rsync`` over ``colab ssh --proxy-mode``."""
    rsync_bin = shutil.which("rsync")
    if not rsync_bin or not pdfs:
        return False
    remote_in = f"{run_dir.rstrip('/')}/in_pdfs"
    transport = _rsync_ssh_transport(
        session_name=session_name,
        config_path=config_path,
        ssh_identity=ssh_identity,
        prefer_ipv4=prefer_ipv4,
    )
    with tempfile.TemporaryDirectory(prefix="bibr-rsync-stage-") as stage_dir:
        stage = Path(stage_dir)
        for p in pdfs:
            link = stage / p.name
            if not link.exists():
                link.symlink_to(p.resolve())
        cmd = [
            rsync_bin,
            "-aL",
            "--partial",
            "--timeout=60",
            f"--rsync-path=mkdir -p {shlex.quote(remote_in)} && rsync",
            "-e",
            transport,
            f"{stage}/",
            f"root@colab:{remote_in}/",
        ]
        for attempt in range(1, max(2, retries // 2) + 1):
            t0 = time.time()
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603 - explicit rsync argv
            if res.returncode == 0:
                total_mb = sum(p.stat().st_size for p in pdfs) / (1024 * 1024)
                print(
                    f"[{session_name}] rsync uploaded {len(pdfs)} PDFs ({total_mb:.1f} MiB) "
                    f"in {time.time() - t0:.1f}s",
                    flush=True,
                )
                return True
            sys.stderr.write(
                f"[{session_name}] rsync upload attempt {attempt} failed (rc={res.returncode}): "
                f"{(res.stderr or res.stdout).strip()[-200:]}\n"
            )
            time.sleep(min(3.0 * attempt, 10.0))
    return False


def download_outputs_rsync(
    *,
    session_name: str,
    config_path: Path,
    run_dir: str,
    output_dir: Path,
    ssh_identity: Path,
    retries: int,
    prefer_ipv4: bool = True,
) -> int | None:
    """Download extracted JSON outputs via ``rsync`` over ``colab ssh --proxy-mode``."""
    rsync_bin = shutil.which("rsync")
    if not rsync_bin:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    remote_out = f"{run_dir.rstrip('/')}/out_json"
    transport = _rsync_ssh_transport(
        session_name=session_name,
        config_path=config_path,
        ssh_identity=ssh_identity,
        prefer_ipv4=prefer_ipv4,
    )
    with tempfile.TemporaryDirectory(prefix="bibr-rsync-dl-") as tmp:
        cmd = [
            rsync_bin,
            "-az",
            "--partial",
            "--timeout=60",
            "-e",
            transport,
            f"root@colab:{remote_out}/",
            f"{tmp}/",
        ]
        for attempt in range(1, max(2, retries // 2) + 1):
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603 - explicit rsync argv
            if res.returncode == 0:
                extracted = 0
                for item in sorted(Path(tmp).iterdir()):
                    if not item.is_file():
                        continue
                    if item.name == "telemetry.jsonl":
                        shutil.copy2(item, output_dir / f"telemetry_{session_name}.jsonl")
                    else:
                        shutil.copy2(item, output_dir / item.name)
                        extracted += 1
                return extracted
            sys.stderr.write(
                f"[{session_name}] rsync download attempt {attempt} failed (rc={res.returncode}): "
                f"{(res.stderr or res.stdout).strip()[-200:]}\n"
            )
            time.sleep(min(3.0 * attempt, 10.0))
    return None


def upload_pdfs_chunked(
    *,
    session_name: str,
    config_path: Path,
    run_dir: str,
    pdfs: list[Path],
    retries: int,
    max_chunk_bytes: int = DEFAULT_CHUNK_BYTES,
) -> None:
    """Upload local PDFs to Colab in bounded <=2 MiB payloads with resume support.

    Oversized single PDFs (e.g. >2 MiB) are split into raw byte parts before
    ``colab upload`` and reassembled remotely so the Colab proxy never hits
    request-size SSL EOFs. Already-present PDFs with matching size are skipped.
    """
    probe_code = textwrap.dedent(
        f"""\
        import glob, json, os, tarfile
        from pathlib import Path
        run_dir = Path({run_dir!r})
        in_dir = run_dir / "in_pdfs"
        in_dir.mkdir(parents=True, exist_ok=True)
        for tf in sorted(run_dir.glob("pdfs_*.tar")):
            try:
                with tarfile.open(tf, "r") as tar:
                    tar.extractall(in_dir)
            except Exception:
                pass
            tf.unlink(missing_ok=True)
        existing = {{p.name: p.stat().st_size for p in in_dir.glob("*.pdf") if p.is_file()}}
        print("EXISTING_PDFS=" + json.dumps(existing), flush=True)
        """
    )
    probe = run_colab_cmd(
        ["exec", "-s", session_name, "--timeout", "180"],
        config_path=config_path,
        stdin_text=probe_code,
        retries=retries,
        label=session_name,
    )
    if probe.returncode != 0:
        raise RuntimeError(f"Probe remote PDFs failed: {(probe.stderr or probe.stdout)[-300:]}")
    existing: dict[str, int] = {}
    for line in probe.stdout.splitlines():
        if line.startswith("EXISTING_PDFS="):
            existing = json.loads(line.split("=", 1)[1])

    missing = [p for p in pdfs if existing.get(p.name) != p.stat().st_size]
    if not missing:
        print(
            f"[{session_name}] All {len(pdfs)} PDF(s) already cached on Colab, skipping upload",
            flush=True,
        )
        return
    if len(missing) < len(pdfs):
        print(
            f"[{session_name}] Resuming upload: {len(missing)}/{len(pdfs)} PDF(s) remaining",
            flush=True,
        )

    chunks = make_tar_chunks(missing, max_chunk_bytes=max_chunk_bytes)

    def _unpack_remote(reassemble_prefix: str | None = None) -> None:
        code = textwrap.dedent(
            f"""\
            import glob, os, tarfile
            from pathlib import Path
            run_dir = Path({run_dir!r})
            in_dir = run_dir / "in_pdfs"
            in_dir.mkdir(parents=True, exist_ok=True)
            prefix = {reassemble_prefix!r}
            if prefix:
                parts = sorted(run_dir.glob(prefix + ".part*"))
                assembled = run_dir / prefix
                with open(assembled, "wb") as out_f:
                    for part in parts:
                        out_f.write(part.read_bytes())
                        part.unlink(missing_ok=True)
            for tf in sorted(run_dir.glob("pdfs_*.tar")):
                with tarfile.open(tf, "r") as tar:
                    tar.extractall(in_dir)
                tf.unlink(missing_ok=True)
            print("UPLOADED_PDFS=", len(list(in_dir.glob("*.pdf"))), flush=True)
            """
        )
        res = run_colab_cmd(
            ["exec", "-s", session_name, "--timeout", "300"],
            config_path=config_path,
            stdin_text=code,
            retries=retries,
            label=session_name,
        )
        if res.returncode != 0:
            raise RuntimeError(f"Unpack PDFs failed: {(res.stderr or res.stdout)[-300:]}")

    with tempfile.TemporaryDirectory(prefix="bibr-colab-up-") as tmp:
        pending_tars = 0
        for idx, chunk_bytes in enumerate(chunks, start=1):
            tar_name = f"pdfs_{idx:03d}.tar"
            if len(chunk_bytes) <= max_chunk_bytes:
                local_tar = Path(tmp) / tar_name
                local_tar.write_bytes(chunk_bytes)
                remote_tar = f"{run_dir}/{tar_name}"
                res = run_colab_cmd(
                    ["upload", str(local_tar), remote_tar, "-s", session_name],
                    config_path=config_path,
                    retries=retries,
                    label=session_name,
                )
                if res.returncode != 0:
                    raise RuntimeError(
                        f"Upload chunk {idx}/{len(chunks)} failed: "
                        f"{(res.stderr or res.stdout)[-300:]}"
                    )
                pending_tars += 1
                if pending_tars >= 5:
                    _unpack_remote()
                    pending_tars = 0
            else:
                parts = split_bytes(chunk_bytes, max_part_bytes=max_chunk_bytes)
                print(
                    f"[{session_name}] Uploading large chunk {idx}/{len(chunks)} "
                    f"({len(chunk_bytes) / (1024 * 1024):.1f} MiB in {len(parts)} parts)...",
                    flush=True,
                )
                for p_idx, part_bytes in enumerate(parts):
                    part_name = f"{tar_name}.part{p_idx:03d}"
                    local_part = Path(tmp) / part_name
                    local_part.write_bytes(part_bytes)
                    remote_part = f"{run_dir}/{part_name}"
                    res = run_colab_cmd(
                        ["upload", str(local_part), remote_part, "-s", session_name],
                        config_path=config_path,
                        retries=retries,
                        label=session_name,
                    )
                    if res.returncode != 0:
                        raise RuntimeError(
                            f"Upload chunk {idx}/{len(chunks)} part {p_idx + 1}/{len(parts)} "
                            f"failed: {(res.stderr or res.stdout)[-300:]}"
                        )
                _unpack_remote(reassemble_prefix=tar_name)
                pending_tars = 0
        if pending_tars > 0:
            _unpack_remote()


def download_outputs_chunked(
    *,
    session_name: str,
    config_path: Path,
    run_dir: str,
    output_dir: Path,
    retries: int,
) -> int:
    """Pack extracted JSON outputs into bounded ``.tar.gz`` chunks and download them."""
    pack_code = textwrap.dedent(
        f"""\
        import glob, json, os, tarfile
        from pathlib import Path
        out_dir = Path({run_dir!r}) / "out_json"
        chunk_dir = Path({run_dir!r}) / "dl_chunks"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        for old in chunk_dir.glob("out_*.tar.gz"):
            old.unlink()
        files = sorted([p for p in out_dir.iterdir() if p.is_file()])
        chunks = []
        idx = 1
        cur = []
        cur_bytes = 0
        limit = {DEFAULT_CHUNK_BYTES * 2}
        for f in files:
            sz = f.stat().st_size
            if cur and cur_bytes + sz > limit:
                cp = chunk_dir / f"out_{{idx:03d}}.tar.gz"
                with tarfile.open(cp, "w:gz") as tar:
                    for item in cur:
                        tar.add(item, arcname=item.name)
                chunks.append(str(cp))
                idx += 1
                cur, cur_bytes = [], 0
            cur.append(f)
            cur_bytes += sz
        if cur:
            cp = chunk_dir / f"out_{{idx:03d}}.tar.gz"
            with tarfile.open(cp, "w:gz") as tar:
                for item in cur:
                    tar.add(item, arcname=item.name)
            chunks.append(str(cp))
        print("DL_CHUNKS=" + json.dumps(chunks), flush=True)
        """
    )
    res = run_colab_cmd(
        ["exec", "-s", session_name, "--timeout", "300"],
        config_path=config_path,
        stdin_text=pack_code,
        retries=retries,
        label=session_name,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Pack outputs failed: {(res.stderr or res.stdout)[-300:]}")
    chunks: list[str] = []
    for line in res.stdout.splitlines():
        if line.startswith("DL_CHUNKS="):
            chunks = json.loads(line.split("=", 1)[1])
    output_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0
    with tempfile.TemporaryDirectory(prefix="bibr-colab-dl-") as tmp:
        for remote_chunk in chunks:
            local_chunk = Path(tmp) / Path(remote_chunk).name
            dl = run_colab_cmd(
                ["download", remote_chunk, str(local_chunk), "-s", session_name],
                config_path=config_path,
                retries=retries,
                label=session_name,
            )
            if dl.returncode != 0:
                raise RuntimeError(
                    f"Download {remote_chunk} failed: {(dl.stderr or dl.stdout)[-300:]}"
                )
            with tarfile.open(local_chunk, "r:gz") as tar:
                for member in tar.getmembers():
                    if not member.isfile():
                        continue
                    name = Path(member.name).name
                    if name == "telemetry.jsonl":
                        target = output_dir / f"telemetry_{session_name}.jsonl"
                    else:
                        target = output_dir / name
                        extracted += 1
                    src_f = tar.extractfile(member)
                    if src_f is not None:
                        target.write_bytes(src_f.read())
    return extracted


def run_shard(
    spec: ShardSpec,
    *,
    args: argparse.Namespace,
    gpus: list[str],
    patch_bundle: dict[str, Any] | None,
    url_map: dict[str, str],
) -> dict[str, Any]:
    """Execute one shard end-to-end on its own Colab GPU session with guaranteed cleanup."""
    t0 = time.time()
    allocated_gpu = ""
    try:
        allocated_gpu = ensure_colab_session(
            session_name=spec.session_name,
            config_path=spec.config_path,
            gpus=gpus,
            retries=args.retries,
        )
        print(
            f"[{spec.session_name}] Connected on GPU={allocated_gpu} ({len(spec.items)} items)",
            flush=True,
        )

        boot_code = build_bootstrap_script(
            repo_url=args.repo_url,
            git_ref=args.git_ref,
            work_dir=args.work_dir,
            patch_bundle=patch_bundle,
            install_native=args.native,
        )
        boot = run_colab_cmd(
            ["exec", "-s", spec.session_name, "--timeout", "900"],
            config_path=spec.config_path,
            stdin_text=boot_code,
            retries=args.retries,
            stream=True,
            label=spec.session_name,
        )
        if boot.returncode != 0 or "BOOTSTRAP_OK" not in boot.stdout:
            raise RuntimeError(f"Bootstrap failed for {spec.session_name}")

        run_name = sanitize_run_name(args.run_name or args.output_dir.name)
        run_dir = f"{args.work_dir.rstrip('/')}/runs/{run_name}"
        ssh_id = detect_ssh_identity(args.ssh_identity)

        if args.drive_mount:
            dm = run_colab_cmd(
                ["drivemount", "/content/drive", "-s", spec.session_name],
                config_path=spec.config_path,
                retries=args.retries,
                label=spec.session_name,
                cmd_timeout=90,
            )
            if dm.returncode != 0:
                print(
                    f"[{spec.session_name}] Warning: drivemount returned rc={dm.returncode}",
                    flush=True,
                )

        if spec.mode == "pdf":
            pdf_paths = [Path(p) for p in spec.items]
            used_rsync = False
            if ssh_id is not None:
                used_rsync = upload_pdfs_rsync(
                    session_name=spec.session_name,
                    config_path=spec.config_path,
                    run_dir=run_dir,
                    pdfs=pdf_paths,
                    ssh_identity=ssh_id,
                    retries=args.retries,
                )
            if not used_rsync:
                upload_pdfs_chunked(
                    session_name=spec.session_name,
                    config_path=spec.config_path,
                    run_dir=run_dir,
                    pdfs=pdf_paths,
                    retries=args.retries,
                )
            url_entries = None
        else:
            url_entries = [(pid, url_map[pid]) for pid in spec.items]

        ext_code = build_remote_extract_script(
            work_dir=args.work_dir,
            run_dir=run_dir,
            mode=spec.mode,
            workers=args.workers,
            concurrency=args.concurrency,
            gzip_out=args.gzip,
            url_entries=url_entries,
            force_reextract=args.force_reextract,
            extra_env=parse_extra_env(args.env),
        )
        ext = run_colab_cmd(
            ["exec", "-s", spec.session_name, "--timeout", str(args.exec_timeout)],
            config_path=spec.config_path,
            stdin_text=ext_code,
            retries=args.retries,
            stream=True,
            label=spec.session_name,
        )
        if ext.returncode != 0 or "[EXTRACT_DONE]" not in ext.stdout:
            raise RuntimeError(f"Extraction failed for {spec.session_name}")

        n_dl = (
            download_outputs_rsync(
                session_name=spec.session_name,
                config_path=spec.config_path,
                run_dir=run_dir,
                output_dir=args.output_dir,
                ssh_identity=ssh_id,
                retries=args.retries,
            )
            if ssh_id is not None
            else None
        )
        if n_dl is None:
            n_dl = download_outputs_chunked(
                session_name=spec.session_name,
                config_path=spec.config_path,
                run_dir=run_dir,
                output_dir=args.output_dir,
                retries=args.retries,
            )
        return {
            "session": spec.session_name,
            "gpu": allocated_gpu,
            "items": len(spec.items),
            "downloaded": n_dl,
            "wall_s": round(time.time() - t0, 1),
        }
    finally:
        if not args.keep_session:
            print(f"[{spec.session_name}] Stopping Colab VM...", flush=True)
            run_colab_cmd(
                ["stop", "-s", spec.session_name],
                config_path=spec.config_path,
                retries=2,
                label=spec.session_name,
            )


def run_local_evaluation(
    *,
    output_dir: Path,
    gold_dir: Path,
    baseline_score: Path | None,
    fail_on_regression: bool,
) -> int:
    """Score extracted JSONs locally via ``evaluation.evaluate`` and optional ``compare_runs``."""
    # Resolve caller-relative paths before running from the repository. The
    # evaluator treats every top-level *.json in output_dir as a prediction.
    output_dir = output_dir.resolve()
    score_json = output_dir / "scores" / "core_v8.json"
    if baseline_score is not None:
        baseline_score = baseline_score.resolve()
        if baseline_score == score_json.resolve():
            raise ValueError("Scoring would overwrite the baseline. Use a separate --output-dir.")
    score_json.parent.mkdir(exist_ok=True)
    eval_cmd = [
        sys.executable,
        "-m",
        "evaluation.evaluate",
        "--results-dir",
        str(output_dir),
        "--gold-dir",
        str(gold_dir.resolve()),
        "--output",
        str(score_json),
    ]
    print("$", shlex.join(eval_cmd), flush=True)
    rc = subprocess.run(eval_cmd, cwd=str(REPO_ROOT), check=False).returncode  # noqa: S603 - local evaluation CLI
    if rc != 0:
        return rc
    if baseline_score is not None:
        cmp_cmd = [
            sys.executable,
            "-m",
            "evaluation.compare_runs",
            str(baseline_score),
            str(score_json),
        ]
        if fail_on_regression:
            cmp_cmd.append("--fail-on-regression")
        print("$", shlex.join(cmp_cmd), flush=True)
        return subprocess.run(cmp_cmd, cwd=str(REPO_ROOT), check=False).returncode  # noqa: S603 - local compare_runs CLI
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    src = p.add_argument_group("Inputs (provide one of --pdf-dir, --manifest, or --url-manifest)")
    src.add_argument("--pdf-dir", type=Path, help="Local directory of PDFs (OA or private/non-OA)")
    src.add_argument("--manifest", type=Path, help="Text file listing one local PDF path per line")
    src.add_argument(
        "--url-manifest",
        type=Path,
        help="TSV/CSV or plain-URL manifest downloaded directly inside Colab for large-scale OA runs",
    )
    src.add_argument("--limit", type=int, help="Cap number of inputs (useful for smoke tests)")
    src.add_argument(
        "--holdout-guard",
        type=Path,
        help="Optional path to holdout_guard.py; verifies inputs contain zero sealed holdout IDs",
    )

    colab_g = p.add_argument_group("Colab GPU orchestration")
    colab_g.add_argument(
        "--gpu", default="L4,T4", help="Comma-separated GPU fallback order (default: L4,T4)"
    )
    colab_g.add_argument(
        "--shards", type=int, default=1, help="Number of parallel Colab GPU sessions"
    )
    colab_g.add_argument(
        "--workers", type=int, default=2, help="bibr serve GPU workers per Colab VM"
    )
    colab_g.add_argument(
        "--concurrency", type=int, default=6, help="Concurrent HTTP requests per Colab VM"
    )
    colab_g.add_argument("--session-prefix", default="bibr-val", help="Colab session name prefix")
    colab_g.add_argument(
        "--work-dir", default=DEFAULT_WORK_DIR, help="Remote working directory in Colab"
    )
    colab_g.add_argument(
        "--repo-url", default=DEFAULT_REPO_URL, help="Git repository URL cloned into Colab"
    )
    colab_g.add_argument(
        "--git-ref", default="main", help="Git branch/tag/commit checked out in Colab"
    )
    colab_g.add_argument(
        "--apply-local-diff",
        action="store_true",
        help="Apply uncommitted local git diff + new files under bibr/ and native/ on top of --git-ref",
    )
    colab_g.add_argument(
        "--native",
        action="store_true",
        help="Build and install optional ./native (bibr-native) Cython accelerators in the Colab venv",
    )
    colab_g.add_argument(
        "--keep-session",
        action="store_true",
        help="Keep Colab VM(s) warm after exit for fast follow-up iterations (remember to stop later!)",
    )
    colab_g.add_argument(
        "--retries", type=int, default=6, help="Retries on transient Colab proxy errors"
    )
    colab_g.add_argument(
        "--run-name",
        default="",
        help="Remote run/cohort subdirectory name under work-dir/runs (defaults to output-dir basename)",
    )
    colab_g.add_argument(
        "--force-reextract",
        action="store_true",
        help="Clear cached remote out_json for this run before extracting (use after hot-patching code)",
    )
    colab_g.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="KEY=VAL",
        help="Extra environment variable passed to bibr serve workers (repeatable)",
    )
    colab_g.add_argument(
        "--ssh-identity",
        type=Path,
        default=None,
        help="SSH private key for fast rsync transfers over colab ssh --proxy-mode (auto-detected if omitted)",
    )
    colab_g.add_argument(
        "--drive-mount",
        action="store_true",
        help="Mount Google Drive at /content/drive before extraction",
    )
    colab_g.add_argument(
        "--exec-timeout", type=int, default=3600, help="Colab exec timeout in seconds"
    )

    out_g = p.add_argument_group("Outputs & evaluation")
    out_g.add_argument(
        "--output-dir", type=Path, required=True, help="Local directory for extracted JSONs"
    )
    out_g.add_argument(
        "--gzip", action="store_true", help="Write .json.gz files for large-scale runs"
    )
    out_g.add_argument(
        "--gold-dir",
        type=Path,
        help="Score against this gold directory and write scores/core_v8.json under --output-dir",
    )
    out_g.add_argument(
        "--baseline-score",
        type=Path,
        help="Optional baseline core_v8.json to run paired evaluation.compare_runs",
    )
    out_g.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit non-zero if paired compare_runs detects a statistically significant regression",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    gpus = parse_gpu_preferences(args.gpu)

    if args.url_manifest is not None and (args.pdf_dir is not None or args.manifest is not None):
        raise SystemExit("Specify either --url-manifest OR --pdf-dir/--manifest, not both.")
    if args.url_manifest is None and args.pdf_dir is None and args.manifest is None:
        raise SystemExit("Provide one of --pdf-dir, --manifest, or --url-manifest.")

    url_map: dict[str, str] = {}
    if args.url_manifest is not None:
        mode = "url"
        entries = parse_url_manifest(args.url_manifest, limit=args.limit)
        url_map = dict(entries)
        raw_items = [pid for pid, _ in entries]
    else:
        mode = "pdf"
        pdfs = collect_local_pdfs(pdf_dir=args.pdf_dir, manifest=args.manifest, limit=args.limit)
        if args.holdout_guard is not None and pdfs:
            guard_cmd = [
                sys.executable,
                str(args.holdout_guard),
                "--mode",
                "run",
                *(str(p) for p in pdfs),
            ]
            subprocess.run(guard_cmd, check=True)  # noqa: S603 - explicit holdout_guard CLI
        raw_items = [str(p) for p in pdfs]

    if not raw_items:
        raise SystemExit("No input PDFs/URLs found.")

    buckets = shard_items(raw_items, args.shards)
    patch_bundle = build_local_patch_bundle(REPO_ROOT) if args.apply_local_diff else None
    config_root = Path(tempfile.gettempdir()) / "bibr-colab-configs"
    config_root.mkdir(parents=True, exist_ok=True)

    specs = [
        ShardSpec(
            index=i,
            session_name=f"{args.session_prefix}-{i + 1}"
            if len(buckets) > 1
            else args.session_prefix,
            config_path=config_root / f"{args.session_prefix}-{i + 1}.json",
            items=tuple(bucket),
            mode=mode,
        )
        for i, bucket in enumerate(buckets)
    ]

    t_all = time.time()
    summaries: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(specs)) as ex:
        futs = [
            ex.submit(
                run_shard, spec, args=args, gpus=gpus, patch_bundle=patch_bundle, url_map=url_map
            )
            for spec in specs
        ]
        for fut in concurrent.futures.as_completed(futs):
            summaries.append(fut.result())

    total_dl = sum(s["downloaded"] for s in summaries)
    print(
        f"\n[SUMMARY] Extracted {total_dl}/{len(raw_items)} paper(s) across {len(specs)} Colab shard(s) "
        f"in {time.time() - t_all:.1f}s -> {args.output_dir}",
        flush=True,
    )
    for s in sorted(summaries, key=lambda x: x["session"]):
        print(
            f"  {s['session']:18s} gpu={s['gpu']:6s} ok={s['downloaded']}/{s['items']} wall={s['wall_s']}s"
        )

    if args.gold_dir is not None:
        if args.gzip:
            print(
                "[WARN] Local evaluation.evaluate expects uncompressed .json; skipping auto-score with --gzip."
            )
            return 0
        return run_local_evaluation(
            output_dir=args.output_dir,
            gold_dir=args.gold_dir,
            baseline_score=args.baseline_score,
            fail_on_regression=args.fail_on_regression,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
