"""Machine-enforced tests for FeatureMaturity gating and public exposure hygiene."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from bibr.config_cli import render_env_example
from bibr.config_introspect import iter_setting_docs
from bibr.maturity import (
    CAPABILITY_REGISTRY,
    PUBLIC_VALIDATION_MODULE_IDS,
    SETTING_MATURITY,
    FeatureMaturity,
    public_capabilities,
    validation_module_ids,
)


def _load_docs_ref_core():
    path = Path(__file__).resolve().parents[1] / "scripts" / "docs_ref_core.py"
    spec = importlib.util.spec_from_file_location("docs_ref_core", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_every_maturity_entry_names_a_real_setting():
    """Renamed or removed settings must never leave stale keys in SETTING_MATURITY."""
    live_names = {d.env_name for d in iter_setting_docs(include_internal=True)}
    stale = sorted(name for name in SETTING_MATURITY if name not in live_names)
    assert not stale, f"SETTING_MATURITY contains unknown settings: {stale}"


def test_internal_settings_are_excluded_from_public_docs_and_default_env_example():
    core = _load_docs_ref_core()
    settings_md = core.render_settings_md()
    env_full = render_env_example(full=True, include_internal=False)
    env_all = render_env_example(full=True, include_internal=True)

    internal_names = [
        name for name, tier in SETTING_MATURITY.items() if tier is FeatureMaturity.INTERNAL
    ]
    assert internal_names, "expected at least one INTERNAL setting"

    for name in internal_names:
        assert f"| `{name}` |" not in settings_md, (
            f"INTERNAL setting {name} leaked into public settings reference"
        )
        assert f"# {name}=" not in env_full, (
            f"INTERNAL setting {name} leaked into default `bibr config example --full`"
        )
        assert f"# {name}=" in env_all, (
            f"INTERNAL setting {name} missing from `--include-internal` output"
        )


def test_unimplemented_figure_section_hidden_from_public_docs():
    core = _load_docs_ref_core()
    settings_md = core.render_settings_md()
    assert "## Figure extraction" not in settings_md
    assert "FIG_EXTRACT" not in settings_md


def test_experimental_settings_are_badged_in_public_docs():
    core = _load_docs_ref_core()
    settings_md = core.render_settings_md()
    for name, tier in SETTING_MATURITY.items():
        if tier is FeatureMaturity.EXPERIMENTAL:
            row = next(
                (line for line in settings_md.splitlines() if line.startswith(f"| `{name}` |")),
                None,
            )
            assert row is not None, f"EXPERIMENTAL setting {name} missing from docs"
            assert "experimental" in row.lower(), (
                f"EXPERIMENTAL setting {name} is not badged in public docs: {row}"
            )


def test_capability_registry_pairs_simple_and_advanced_metrics_for_every_public_capability():
    seen: set[str] = set()
    for cap in CAPABILITY_REGISTRY:
        assert cap.id not in seen
        seen.add(cap.id)
        if cap.public_surface:
            assert cap.validation_module_id, f"public capability {cap.id} has no validation module"
            assert cap.simple_metrics, f"public capability {cap.id} lacks simple metrics"
            assert cap.advanced_metrics, f"public capability {cap.id} lacks advanced metrics"
        else:
            assert cap.maturity is FeatureMaturity.INTERNAL

    # Unimplemented figure analysis must stay off the public surface
    assert all(cap.id != "figure_analysis" for cap in public_capabilities())


def test_validation_module_ids_are_canonical_unique_and_arm_free():
    """bibr owns canonical bibr.* IDs; standard/xl arms live in `system`, not IDs."""
    ids = validation_module_ids()
    assert ids == PUBLIC_VALIDATION_MODULE_IDS
    assert len(ids) == len(set(ids)), f"duplicate validation_module_id in {ids}"
    assert set(ids) == {
        "bibr.paper",
        "bibr.front",
        "bibr.references",
        "bibr.sections",
        "bibr.tables",
        "bibr.equations",
        "bibr.statements",
        "bibr.xref",
        "bibr.urls",
        "bibr.affiliations",
        "bibr.scans",
        "bibr.inputs",
    }
    for mid in ids:
        assert mid.startswith("bibr.")
        assert not mid.endswith((".full", ".lite", ".fast", ".standard", ".xl")), (
            f"arm suffix baked into {mid}"
        )
    by_mid = {cap.validation_module_id: cap for cap in public_capabilities()}
    assert set(by_mid["bibr.paper"].supported_systems) == {"standard", "xl"}
    assert set(by_mid["bibr.front"].supported_systems) == {"standard", "xl"}
