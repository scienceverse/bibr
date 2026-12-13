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
DEFAULT_CHUNK_BYTES = 3 * 1024 * 1024  # 3 MiB chunks avoid Colab proxy SSL EOFs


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
    """Capture uncommitted edits & new files under ``bibr/`` for fast Colab hot-patching."""
    git_bin = shutil.which("git") or "git"
    diff_proc = subprocess.run(  # noqa: S603 - fixed local git diff command
        [git_bin, "-C", str(repo_root), "diff", "HEAD", "--", "bibr/"],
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
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    new_files: dict[str, str] = {}
    for rel in untracked_proc.stdout.splitlines():
        rel = rel.strip()
        if not rel or not rel.endswith(".py"):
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
    retries: int = 3,
    retry_delay: float = 3.0,
    stream: bool = False,
    label: str = "",
) -> subprocess.CompletedProcess[str]:
    """Execute a ``colab`` CLI command with transient SSL/WebSocket retry handling."""
    colab_bin = shutil.which("colab") or "colab"
    cmd = [colab_bin, "--config", str(config_path), *args]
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
                )
            last_proc = res
            if res.returncode == 0:
                return res
            combined = (res.stdout or "") + "\n" + (res.stderr or "")
            transient = any(
                marker in combined
                for marker in (
                    "SSLEOFError",
                    "WebSocketConnectionClosedException",
                    "Connection is already closed",
                    "socket is already closed",
                    "503",
                    "RemoteDisconnected",
                    "Read timed out",
                )
            )
            if not transient or attempt == retries:
                return res
            sys.stderr.write(
                f"[{label or 'colab'}] transient transport error on attempt {attempt}/{retries}, "
                f"retrying in {retry_delay:.0f}s...\n"
            )
            time.sleep(retry_delay * attempt)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt == retries:
                raise
            time.sleep(retry_delay * attempt)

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
                retries=retries,
                label=session_name,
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
            run(["git", "-C", str(SRC), "clean", "-fd", "bibr/"], check=False)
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

        if not PY.exists():
            uv = shutil.which("uv")
            if not uv:
                run([sys.executable, "-m", "pip", "install", "-q", "uv"])
                uv = shutil.which("uv") or "uv"
            run([uv, "venv", "--python", "3.12", str(VENV)])
            run([uv, "pip", "install", "--python", str(PY), "-e", f"{{SRC}}[local,serve]"])
            # Ensure GPU onnxruntime wins over CPU onnxruntime (Colab/pip dependency gotcha).
            run([uv, "pip", "uninstall", "--python", str(PY), "onnxruntime"], check=False)
            run([uv, "pip", "install", "--python", str(PY), "--force-reinstall", "--no-deps", "onnxruntime-gpu"])

        out = subprocess.check_output(
            [str(PY), "-c", "import onnxruntime as ort; print('ORT_PROVIDERS=', ort.get_available_providers())"],
            text=True,
        ).strip()
        print(out, flush=True)
        if "CUDAExecutionProvider" not in out:
            raise RuntimeError(f"CUDAExecutionProvider missing in Colab venv: {{out}}")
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
) -> str:
    """Generate the remote multi-worker ``bibr serve`` extraction script."""
    entries_json = json.dumps(url_entries or [])
    return textwrap.dedent(
        f"""\
        import concurrent.futures, gzip, json, os, signal, subprocess, sys, time, urllib.request
        from pathlib import Path

        WORK = Path({work_dir!r})
        PY = WORK / ".venv" / "bin" / "python"
        BIBR = WORK / ".venv" / "bin" / "bibr"
        IN_DIR = WORK / "in_pdfs"
        OUT_DIR = WORK / "out_json"
        LOG_DIR = WORK / "logs"
        OUT_DIR.mkdir(parents=True, exist_ok=True)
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
        }}

        ports = [8200 + i for i in range(WORKERS)]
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
                url = f"http://127.0.0.1:{{port}}/papers/extract?standard=true&ocr_mode=text-layer&use_crossref=false&pair_pdf=false"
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
        """
    )


def upload_pdfs_chunked(
    *,
    session_name: str,
    config_path: Path,
    work_dir: str,
    pdfs: list[Path],
    retries: int,
) -> None:
    """Upload local PDFs to Colab in bounded tar chunks to avoid proxy SSL EOFs."""
    chunks = make_tar_chunks(pdfs)
    with tempfile.TemporaryDirectory(prefix="bibr-colab-up-") as tmp:
        for idx, chunk_bytes in enumerate(chunks, start=1):
            local_tar = Path(tmp) / f"pdfs_{idx:03d}.tar"
            local_tar.write_bytes(chunk_bytes)
            remote_tar = f"{work_dir}/pdfs_{idx:03d}.tar"
            res = run_colab_cmd(
                ["upload", str(local_tar), remote_tar, "-s", session_name],
                config_path=config_path,
                retries=retries,
                label=session_name,
            )
            if res.returncode != 0:
                raise RuntimeError(
                    f"Upload chunk {idx}/{len(chunks)} failed: {(res.stderr or res.stdout)[-300:]}"
                )
    unpack_code = textwrap.dedent(
        f"""\
        import glob, os, tarfile
        in_dir = {work_dir!r} + "/in_pdfs"
        os.makedirs(in_dir, exist_ok=True)
        for tf in sorted(glob.glob({work_dir!r} + "/pdfs_*.tar")):
            with tarfile.open(tf, "r") as tar:
                tar.extractall(in_dir)
            os.remove(tf)
        print("UPLOADED_PDFS=", len(glob.glob(in_dir + "/*.pdf")), flush=True)
        """
    )
    res = run_colab_cmd(
        ["exec", "-s", session_name, "--timeout", "180"],
        config_path=config_path,
        stdin_text=unpack_code,
        retries=retries,
        label=session_name,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Unpack PDFs failed: {(res.stderr or res.stdout)[-300:]}")


def download_outputs_chunked(
    *,
    session_name: str,
    config_path: Path,
    work_dir: str,
    output_dir: Path,
    retries: int,
) -> int:
    """Pack extracted JSON outputs into bounded ``.tar.gz`` chunks and download them."""
    pack_code = textwrap.dedent(
        f"""\
        import glob, json, os, tarfile
        from pathlib import Path
        out_dir = Path({work_dir!r}) / "out_json"
        chunk_dir = Path({work_dir!r}) / "dl_chunks"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        for old in chunk_dir.glob("out_*.tar.gz"):
            old.unlink()
        files = sorted([p for p in out_dir.iterdir() if p.is_file()])
        chunks = []
        idx = 1
        cur = []
        cur_bytes = 0
        limit = {DEFAULT_CHUNK_BYTES * 3}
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

        if spec.mode == "pdf":
            upload_pdfs_chunked(
                session_name=spec.session_name,
                config_path=spec.config_path,
                work_dir=args.work_dir,
                pdfs=[Path(p) for p in spec.items],
                retries=args.retries,
            )
            url_entries = None
        else:
            url_entries = [(pid, url_map[pid]) for pid in spec.items]

        ext_code = build_remote_extract_script(
            work_dir=args.work_dir,
            mode=spec.mode,
            workers=args.workers,
            concurrency=args.concurrency,
            gzip_out=args.gzip,
            url_entries=url_entries,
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

        n_dl = download_outputs_chunked(
            session_name=spec.session_name,
            config_path=spec.config_path,
            work_dir=args.work_dir,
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
    score_json = output_dir / "_eval_core_v8.json"
    eval_cmd = [
        sys.executable,
        "-m",
        "evaluation.evaluate",
        "--extracted-dir",
        str(output_dir),
        "--gold-dir",
        str(gold_dir),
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
        help="Apply uncommitted local git diff + new files under bibr/ on top of --git-ref",
    )
    colab_g.add_argument(
        "--keep-session",
        action="store_true",
        help="Keep Colab VM(s) warm after exit for fast follow-up iterations (remember to stop later!)",
    )
    colab_g.add_argument(
        "--retries", type=int, default=3, help="Retries on transient Colab proxy errors"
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
        "--gold-dir", type=Path, help="Optional gold directory to run evaluation.evaluate"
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
