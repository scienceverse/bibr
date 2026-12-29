"""Unit tests for bibr release gating: attestation verifier, workflow wiring,
and Metacheck contract script (including EXTENDED_PAPER_MODULES coverage)."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

from scripts import verify_release_attestation as vra

REPO_ROOT = Path(__file__).resolve().parents[1]
RELEASE_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "release.yml"
METACHECK_CONTRACT_SCRIPT = REPO_ROOT / "scripts" / "check-metacheck-contract.sh"

CORE_METACHECK_MODULES = (
    "power",
    "marginal",
    "stat_check",
    "stat_effect_size",
    "stat_p_exact",
    "stat_p_nonsig",
)
EXTENDED_PAPER_MODULES = (
    "all_p_values",
    "coi_check",
    "open_practices",
    "ethics_check",
    "funding_check",
    "prereg_check",
)
ALL_CONTRACT_MODULES = CORE_METACHECK_MODULES + EXTENDED_PAPER_MODULES


class _ActionsLoader(yaml.SafeLoader):
    """YAML loader that keeps GitHub Actions' ``on`` key as a string."""


for _first_char, _resolvers in list(_ActionsLoader.yaml_implicit_resolvers.items()):
    _ActionsLoader.yaml_implicit_resolvers[_first_char] = [
        r for r in _resolvers if r[0] != "tag:yaml.org,2002:bool"
    ]


def _make_valid_attestation(
    *,
    signing_key: str | None = None,
    wheel_sha256: str | None = None,
    bibr_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    live = vra.read_live_repo_pins(bibr_root)
    commit = live["commit"] or ("a" * 40)
    payload: dict[str, Any] = {
        "schema_version": 1,
        "kind": "bibr_release_lockfile",
        "release": f"v{live['version'] or '0.10.0'}",
        "generated_at": "2026-12-28T00:00:00Z",
        "bibr": {
            "commit": commit,
            "git_tree_sha": live["git_tree_sha"] or ("e" * 40),
            "dirty": False,
            "version": live["version"] or "0.10.0",
            "source_sha256": live["source_sha256"] or ("1" * 64),
            "wheel_sha256": wheel_sha256,
            "cache_format_version": live["cache_format_version"],
            "tsr_normalizer_version": live["tsr_normalizer_version"],
        },
        "evaluator": {
            "eval_code_sha256": live["eval_code_sha256"] or ("2" * 64),
            "metrics_version": live["metrics_version"],
            "jats_metrics_version": live["jats_metrics_version"],
            "table_metrics_version": live["table_metrics_version"],
            "validation_commit": "b" * 40,
            "validation_wrapper_sha256": "3" * 64,
        },
        "models": [],
        "runtime": {
            "cpu_isa": {"isa": "avx512", "arch": "x86_64", "simd_flags": ["avx2", "avx512f"]},
            "python_version": "3.13.5",
            "platform": "Linux-x86_64",
            "xl_repetitions": {
                "count": 3,
                "min_required": 3,
                "noise_bands": {
                    "table_p_count_spread_max": 35.0,
                    "pass_rate_band": 0.015,
                    "ref_matching_f1_band": 0.005,
                },
            },
        },
        "schema": live["schema"],
        "gold": {
            "gold_manifest_sha256": "4" * 64,
            "cohorts": [
                {
                    "cohort_id": "expansion_v2_val120",
                    "tier": "locked_validation",
                    "status": "active",
                    "unseen_validation_allowed": True,
                    "gold_provenance_tier": "llm_adjudicated_spotchecked",
                }
            ],
            "anti_leakage": {
                "status": "clean",
                "cross_tier_overlaps": 0,
            },
        },
        "engines": {
            "pytacheck": {"commit": "c" * 40, "version": "0.6.1.24"},
            "metacheck": {"commit": "d" * 40, "version": "0.6.1.34"},
        },
        "release_check": {
            "verdict": "PASS",
            "reader_check": {
                "status": "pass",
                "passed": True,
                "exit_code": 0,
                "candidate_commit": commit,
                "schema_version": "13.0",
                "semantic_correctness": {
                    "text_p_comparator_flips": {},
                    "table_p_comparator_flips": {},
                    "furniture_urls_lost": {},
                    "url_where_dropped": {},
                },
            },
            "determinism_canary": {
                "status": "pass",
                "passed": True,
                "commit": commit,
                "isas_tested": ["avx2", "avx512"],
                "within_tolerance": True,
                "sentence_boundary_diff_rate": 0.0005,
                "max_sentence_boundary_diff_rate": 0.0025,
                "runs": {
                    "avx2": {"status": "pass", "passed": True},
                    "avx512": {"status": "pass", "passed": True},
                },
            },
        },
    }
    return vra.sign_attestation(payload, signing_key=signing_key)


def test_valid_attestation_passes_content_hash_and_hmac_signature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(vra, "verify_offline_model_contracts", lambda _root: [])

    wheel = tmp_path / "bibr-0.10.0-py3-none-any.whl"
    wheel.write_bytes(b"wheel-bytes")
    wheel_sha = vra.sha256_file(wheel)

    # Content-hashed attestation passes when signature is not required.
    hashed = _make_valid_attestation(wheel_sha256=wheel_sha)
    assert (
        vra.verify_release_attestation(
            hashed,
            bibr_root=REPO_ROOT,
            wheel_path=wheel,
            verify_source_tree=True,
            verify_model_contracts=True,
        )
        == []
    )

    # Signed HMAC-SHA256 attestation passes with matching key and fails with wrong key.
    signed = _make_valid_attestation(signing_key="top-secret-key", wheel_sha256=wheel_sha)
    assert (
        vra.verify_release_attestation(
            signed,
            bibr_root=REPO_ROOT,
            wheel_path=wheel,
            signing_key="top-secret-key",
            require_signature=True,
            verify_source_tree=True,
            verify_model_contracts=True,
        )
        == []
    )
    bad_sig_errors = vra.verify_release_attestation(
        signed,
        bibr_root=REPO_ROOT,
        signing_key="wrong-key",
        require_signature=True,
        verify_model_contracts=False,
    )
    assert any("HMAC-SHA256 signature verification failed" in err for err in bad_sig_errors)


def test_tampered_manifest_is_rejected() -> None:
    att = _make_valid_attestation()
    att["release"] = "v9.9.9"
    errors = vra.verify_release_attestation(att, bibr_root=REPO_ROOT, verify_model_contracts=False)
    assert any("integrity tamper detected" in err for err in errors)


def test_mismatched_commit_and_version_constants_are_rejected() -> None:
    base = _make_valid_attestation()
    live = vra.read_live_repo_pins(REPO_ROOT)

    # Mismatched commit SHA
    bad_commit = copy.deepcopy(base)
    bad_commit["bibr"]["commit"] = "f" * 40
    bad_commit["release_check"]["reader_check"]["candidate_commit"] = "f" * 40
    bad_commit["release_check"]["determinism_canary"]["commit"] = "f" * 40
    bad_commit = vra.sign_attestation(bad_commit)
    errs = vra.verify_release_attestation(
        bad_commit,
        bibr_root=REPO_ROOT,
        expected_commit="e" * 40,
        verify_model_contracts=False,
    )
    assert any("bibr.commit" in e for e in errs)

    # Mismatched _CACHE_FORMAT_VERSION, TSR_NORMALIZER_VERSION, METRICS_VERSION
    bad_vers = copy.deepcopy(base)
    bad_vers["bibr"]["cache_format_version"] = int(live["cache_format_version"]) - 1
    bad_vers["bibr"]["tsr_normalizer_version"] = "ae3-tl-v2"
    bad_vers["evaluator"]["metrics_version"] = int(live["metrics_version"]) - 1
    bad_vers = vra.sign_attestation(bad_vers)
    errs = vra.verify_release_attestation(
        bad_vers, bibr_root=REPO_ROOT, verify_model_contracts=False
    )
    assert any("_CACHE_FORMAT_VERSION" in e for e in errs)
    assert any("TSR_NORMALIZER_VERSION" in e for e in errs)
    assert any("METRICS_VERSION" in e for e in errs)


def test_mismatched_schema_digest_and_wheel_digest_are_rejected(tmp_path: Path) -> None:
    wheel = tmp_path / "bibr-0.10.0-py3-none-any.whl"
    wheel.write_bytes(b"actual-wheel")

    att = _make_valid_attestation(wheel_sha256="9" * 64)
    att["schema"]["bundle_sha256"] = "0" * 64
    att = vra.sign_attestation(att)

    errors = vra.verify_release_attestation(
        att,
        bibr_root=REPO_ROOT,
        wheel_path=wheel,
        verify_model_contracts=False,
    )
    assert any("schema.bundle_sha256" in e for e in errors)
    assert any("bibr.wheel_sha256" in e for e in errors)


def test_missing_or_single_isa_determinism_canary_is_rejected() -> None:
    # Missing determinism_canary entirely
    no_canary = _make_valid_attestation()
    del no_canary["release_check"]["determinism_canary"]
    no_canary = vra.sign_attestation(no_canary)
    errs = vra.verify_release_attestation(
        no_canary, bibr_root=REPO_ROOT, verify_model_contracts=False
    )
    assert any("missing dual-ISA determinism_canary" in e for e in errs)

    # Single-ISA canary (avx2 only — missing avx512)
    single_isa = _make_valid_attestation()
    canary = single_isa["release_check"]["determinism_canary"]
    canary["isas_tested"] = ["avx2"]
    canary["runs"] = {"avx2": {"status": "pass", "passed": True}}
    single_isa = vra.sign_attestation(single_isa)
    errs = vra.verify_release_attestation(
        single_isa, bibr_root=REPO_ROOT, verify_model_contracts=False
    )
    assert any("missing required dual-ISA coverage" in e and "avx512" in e for e in errs)

    # Canary exceeding drift tolerance
    drifted = _make_valid_attestation()
    drifted["release_check"]["determinism_canary"]["sentence_boundary_diff_rate"] = 0.05
    drifted = vra.sign_attestation(drifted)
    errs = vra.verify_release_attestation(
        drifted, bibr_root=REPO_ROOT, verify_model_contracts=False
    )
    assert any("exceeds tolerance" in e for e in errs)


def test_failed_reader_check_and_semantic_regressions_are_rejected() -> None:
    # Explicit reader_check failure
    failed = _make_valid_attestation()
    failed["release_check"]["reader_check"]["status"] = "fail"
    failed["release_check"]["reader_check"]["passed"] = False
    failed["release_check"]["reader_check"]["exit_code"] = 1
    failed = vra.sign_attestation(failed)
    errs = vra.verify_release_attestation(failed, bibr_root=REPO_ROOT, verify_model_contracts=False)
    assert any("reader_check did not pass" in e for e in errs)

    # Semantic comparator flip + lost furniture URL despite status="pass"
    semantic_bad = _make_valid_attestation()
    sem = semantic_bad["release_check"]["reader_check"]["semantic_correctness"]
    sem["table_p_comparator_flips"] = {
        "paper_001": [{"value": "0.05", "base": "<", "candidate": ">"}]
    }
    sem["furniture_urls_lost"] = {"paper_002": ["https://example.org/header"]}
    semantic_bad = vra.sign_attestation(semantic_bad)
    errs = vra.verify_release_attestation(
        semantic_bad, bibr_root=REPO_ROOT, verify_model_contracts=False
    )
    assert any("table_p_comparator_flips" in e for e in errs)
    assert any("furniture_urls_lost" in e for e in errs)

    # Omitted semantic_correctness block cannot vacuously pass
    omitted_sem = _make_valid_attestation()
    del omitted_sem["release_check"]["reader_check"]["semantic_correctness"]
    omitted_sem = vra.sign_attestation(omitted_sem)
    errs = vra.verify_release_attestation(
        omitted_sem, bibr_root=REPO_ROOT, verify_model_contracts=False
    )
    assert any("missing required semantic_correctness" in e for e in errs)


def test_offline_model_contract_failure_blocks_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    att = _make_valid_attestation()
    att_path = tmp_path / "attestation.json"
    att_path.write_text(json.dumps(att), encoding="utf-8")

    monkeypatch.setattr(
        vra,
        "verify_offline_model_contracts",
        lambda _root: ["offline model contract verification failed: sha256 mismatch"],
    )
    rc = vra.main([str(att_path), "--bibr-root", str(REPO_ROOT)])
    assert rc == 1

    monkeypatch.setattr(vra, "verify_offline_model_contracts", lambda _root: [])
    rc_ok = vra.main([str(att_path), "--bibr-root", str(REPO_ROOT)])
    assert rc_ok == 0


def test_release_workflow_yaml_validity_and_pre_publish_gating() -> None:
    raw = RELEASE_WORKFLOW.read_text(encoding="utf-8")
    loaded = yaml.load(
        raw,
        Loader=_ActionsLoader,  # noqa: S506 - _ActionsLoader subclasses SafeLoader
    )
    assert isinstance(loaded, dict)

    # Existing triggers preserved, plus non-circular workflow_dispatch attestation inputs.
    assert loaded["on"]["push"]["tags"] == ["v*"]
    assert "workflow_dispatch" in loaded["on"]
    dispatch_inputs = loaded["on"]["workflow_dispatch"]["inputs"]
    assert "attestation_path" in dispatch_inputs
    assert "attestation_url" in dispatch_inputs

    # Never default to a self-referential checked-in ci/release-attestation.json.
    assert "ci/release-attestation.json" not in raw

    jobs = loaded["jobs"]
    assert "release-attestation" in jobs
    gate_job = jobs["release-attestation"]
    gate_dump = yaml.dump(gate_job)
    assert "scripts/verify_release_attestation.py" in gate_dump
    assert "scripts/check_model_contracts.py" in gate_dump
    assert "test_v13_boundary_conformance.py" in gate_dump
    assert "test_release_gates.py" in gate_dump
    assert "gh release download" in gate_dump
    assert "REQUIRE_SIGNED_ATTESTATION" in gate_dump
    assert "release-attestation-${{ github.sha }}" in gate_dump
    assert "attestation_acquired" in gate_job.get("outputs", {})

    # Enforced tag release steps MUST require --require-signature unconditionally (no key-based bypass).
    gate_verify_steps = [
        s for s in gate_job["steps"] if "scripts/verify_release_attestation.py" in s.get("run", "")
    ]
    assert len(gate_verify_steps) == 1
    tag_branch = gate_verify_steps[0]["run"].split("elif")[0]
    assert "--require-signature" in tag_branch
    assert 'if [[ -n "$RELEASE_ATTESTATION_KEY"' not in tag_branch

    build_verify_steps = [
        s
        for s in jobs["build-dist"]["steps"]
        if "scripts/verify_release_attestation.py" in s.get("run", "")
    ]
    assert len(build_verify_steps) == 1
    assert "--require-signature" in build_verify_steps[0]["run"]
    assert "--wheel" in build_verify_steps[0]["run"]
    assert "REQUIRE_SIGNED_ATTESTATION" in build_verify_steps[0]["if"]
    assert 'if [[ -n "$RELEASE_ATTESTATION_KEY"' not in build_verify_steps[0]["run"]

    # release-attestation strictly gates build-dist, which gates publish-pypi & publish-container.
    build_needs = set(jobs["build-dist"]["needs"])
    assert "release-attestation" in build_needs
    assert "build-dist" in set(jobs["publish-pypi"]["needs"])
    assert "build-dist" in set(jobs["publish-container"]["needs"])
    assert "release-attestation-${{ github.sha }}" in yaml.dump(jobs["build-dist"])


def test_fail_closed_cli_rejects_all_six_missing_evidence_holes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every missing-evidence hole from Round 2 Astra B3 MUST exit 1 via CLI."""
    monkeypatch.setattr(vra, "verify_offline_model_contracts", lambda _root: [])
    monkeypatch.delenv("RELEASE_ATTESTATION_KEY", raising=False)

    wheel = tmp_path / "bibr-0.10.0-py3-none-any.whl"
    wheel.write_bytes(b"built-wheel-bytes")
    wheel_sha = vra.sha256_file(wheel)

    def _run_cli(att: dict[str, Any], *extra_args: str) -> tuple[int, str]:
        path = tmp_path / "att.json"
        path.write_text(json.dumps(att), encoding="utf-8")
        rc = vra.main([str(path), "--bibr-root", str(REPO_ROOT), *extra_args])
        captured = capsys.readouterr()
        return rc, captured.err

    # 1. Missing signature or missing signing key when --require-signature is enforced
    unsigned = _make_valid_attestation(wheel_sha256=wheel_sha)
    rc, err = _run_cli(unsigned, "--require-signature")
    assert rc == 1
    assert "signature required" in err

    signed = _make_valid_attestation(signing_key="release-secret", wheel_sha256=wheel_sha)
    rc, err = _run_cli(signed, "--require-signature")
    assert rc == 1
    assert "no signing key was provided" in err

    monkeypatch.setenv("RELEASE_ATTESTATION_KEY", "release-secret")
    rc_ok, _ = _run_cli(signed, "--require-signature", "--wheel", str(wheel))
    assert rc_ok == 0
    monkeypatch.delenv("RELEASE_ATTESTATION_KEY", raising=False)

    # 2. --wheel supplied while manifest omits bibr.wheel_sha256 -> MUST FAIL (never skip!)
    no_wheel_sha = _make_valid_attestation(wheel_sha256=None)
    rc, err = _run_cli(no_wheel_sha, "--wheel", str(wheel))
    assert rc == 1
    assert "bibr.wheel_sha256 is missing or invalid" in err

    # 3. Missing release_check, missing release_check.verdict, or non-PASS verdict -> MUST FAIL
    missing_verdict = _make_valid_attestation(wheel_sha256=wheel_sha)
    del missing_verdict["release_check"]["verdict"]
    missing_verdict = vra.sign_attestation(missing_verdict)
    rc, err = _run_cli(missing_verdict)
    assert rc == 1
    assert "release_check.verdict must be 'PASS'" in err

    non_pass_verdict = _make_valid_attestation(wheel_sha256=wheel_sha)
    non_pass_verdict["release_check"]["verdict"] = "ok"
    non_pass_verdict = vra.sign_attestation(non_pass_verdict)
    rc, err = _run_cli(non_pass_verdict)
    assert rc == 1
    assert "release_check.verdict must be 'PASS'" in err

    # 4. Missing reader_check.candidate_commit or missing reader_check.schema_version -> MUST FAIL
    no_reader_commit = _make_valid_attestation(wheel_sha256=wheel_sha)
    del no_reader_commit["release_check"]["reader_check"]["candidate_commit"]
    no_reader_commit = vra.sign_attestation(no_reader_commit)
    rc, err = _run_cli(no_reader_commit)
    assert rc == 1
    assert "reader_check.candidate_commit is required" in err

    no_reader_schema = _make_valid_attestation(wheel_sha256=wheel_sha)
    del no_reader_schema["release_check"]["reader_check"]["schema_version"]
    no_reader_schema = vra.sign_attestation(no_reader_schema)
    rc, err = _run_cli(no_reader_schema)
    assert rc == 1
    assert "reader_check.schema_version is required" in err

    # 5. Label-only dual-ISA determinism canary (no runs, no measured drift bounds) -> MUST FAIL
    label_only_canary = _make_valid_attestation(wheel_sha256=wheel_sha)
    live = vra.read_live_repo_pins(REPO_ROOT)
    label_only_canary["release_check"]["determinism_canary"] = {
        "status": "pass",
        "passed": True,
        "commit": live["commit"] or ("a" * 40),
        "isas_tested": ["avx2", "avx512"],
    }
    label_only_canary = vra.sign_attestation(label_only_canary)
    rc, err = _run_cli(label_only_canary)
    assert rc == 1
    assert "determinism_canary.runs is required" in err
    assert "missing measured drift and tolerance bounds" in err
    assert "determinism_canary.within_tolerance must be True" in err

    # 6. Dual-ISA runs present but measured drift/tolerance bounds omitted -> MUST FAIL
    no_drift_bounds = _make_valid_attestation(wheel_sha256=wheel_sha)
    del no_drift_bounds["release_check"]["determinism_canary"]["sentence_boundary_diff_rate"]
    del no_drift_bounds["release_check"]["determinism_canary"]["max_sentence_boundary_diff_rate"]
    no_drift_bounds = vra.sign_attestation(no_drift_bounds)
    rc, err = _run_cli(no_drift_bounds)
    assert rc == 1
    assert "missing measured drift and tolerance bounds" in err

    # Bonus: mismatched git_tree_sha fails closed!
    bad_tree = _make_valid_attestation(wheel_sha256=wheel_sha)
    bad_tree["bibr"]["git_tree_sha"] = "0" * 40
    bad_tree = vra.sign_attestation(bad_tree)
    rc, err = _run_cli(bad_tree)
    assert rc == 1
    assert "bibr.git_tree_sha" in err


def test_metacheck_contract_script_covers_extended_paper_modules(tmp_path: Path) -> None:
    bash_bin = shutil.which("bash")
    assert bash_bin is not None
    assert METACHECK_CONTRACT_SCRIPT.is_file()

    # Default module list includes BOTH core METACHECK_MODULES and EXTENDED_PAPER_MODULES.
    listed = subprocess.run(
        [bash_bin, str(METACHECK_CONTRACT_SCRIPT), "--print-modules"],
        capture_output=True,
        text=True,
        check=True,
    )
    modules = [line.strip() for line in listed.stdout.splitlines() if line.strip()]
    assert tuple(modules) == ALL_CONTRACT_MODULES
    for ext_mod in EXTENDED_PAPER_MODULES:
        assert ext_mod in modules

    # Valid 12-module response passes and emits JSON attestation flagging extended coverage.
    good_resp: dict[str, Any] = {
        "metacheck_version": "0.6.1.34",
        "modules_run": list(ALL_CONTRACT_MODULES),
        "results": {mod: {"report": "OK"} for mod in ALL_CONTRACT_MODULES},
    }
    good_file = tmp_path / "good_response.json"
    good_file.write_text(json.dumps(good_resp), encoding="utf-8")
    ok = subprocess.run(
        [
            bash_bin,
            str(METACHECK_CONTRACT_SCRIPT),
            "--validate-response",
            str(good_file),
            "--source-revision",
            "a" * 40,
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0, ok.stderr
    attestation = json.loads(ok.stdout)
    assert attestation["modules_run"] == list(ALL_CONTRACT_MODULES)
    assert attestation["includes_extended_paper_modules"] is True
    assert attestation["metacheck_git_sha"] == "a" * 40

    # Core-only 6-module response MUST be rejected by default (missing EXTENDED_PAPER_MODULES).
    core_only_resp = {
        "metacheck_version": "0.6.1.34",
        "modules_run": list(CORE_METACHECK_MODULES),
        "results": {mod: {"report": "OK"} for mod in CORE_METACHECK_MODULES},
    }
    core_only_file = tmp_path / "core_only_response.json"
    core_only_file.write_text(json.dumps(core_only_resp), encoding="utf-8")
    rejected = subprocess.run(
        [
            bash_bin,
            str(METACHECK_CONTRACT_SCRIPT),
            "--validate-response",
            str(core_only_file),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert rejected.returncode != 0
    assert "missing=" in rejected.stderr
    for ext_mod in EXTENDED_PAPER_MODULES:
        assert ext_mod in rejected.stderr

    # Module runtime error inside an extended module MUST be rejected.
    errored_resp = copy.deepcopy(good_resp)
    errored_resp["results"]["prereg_check"] = {"report": "Error running module prereg_check"}
    errored_file = tmp_path / "errored_response.json"
    errored_file.write_text(json.dumps(errored_resp), encoding="utf-8")
    err_run = subprocess.run(
        [
            bash_bin,
            str(METACHECK_CONTRACT_SCRIPT),
            "--validate-response",
            str(errored_file),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert err_run.returncode != 0
    assert "prereg_check" in err_run.stderr
