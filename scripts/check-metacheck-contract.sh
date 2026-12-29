#!/usr/bin/env bash
set -euo pipefail

# Contract check: verify a Metacheck / pytacheck `/paper/check` endpoint (or an
# offline captured response payload) against a producer-published Schema v13
# bibr export across BOTH the 6 core METACHECK_MODULES and the 6 promoted
# EXTENDED_PAPER_MODULES (pytacheck-v3 / metacheck-r-v2 contract).
#
# Usage:
#   ./scripts/check-metacheck-contract.sh [--endpoint URL] [--fixture PATH]
#       [--core-only] [--validate-response PATH] [--json] [--print-modules]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

METACHECK_MODULES=(
  "power"
  "marginal"
  "stat_check"
  "stat_effect_size"
  "stat_p_exact"
  "stat_p_nonsig"
)

EXTENDED_PAPER_MODULES=(
  "all_p_values"
  "coi_check"
  "open_practices"
  "ethics_check"
  "funding_check"
  "prereg_check"
)

EXTENDED_METACHECK_MODULES=(
  "${METACHECK_MODULES[@]}"
  "${EXTENDED_PAPER_MODULES[@]}"
)

ENDPOINT="${METACHECK_URL:-http://127.0.0.1:2005/paper/check}"
FIXTURE="${REPO_ROOT}/tests/fixtures/schema_conformance/valid/v13_boundary_cases.json"
VALIDATE_RESPONSE=""
SOURCE_REVISION="${METACHECK_GIT_SHA:-}"
CORE_ONLY=0
JSON_MODE=0
PRINT_MODULES=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --endpoint)
      [ "$#" -ge 2 ] || { echo "Missing value for --endpoint" >&2; exit 2; }
      ENDPOINT="$2"
      shift 2
      ;;
    --fixture)
      [ "$#" -ge 2 ] || { echo "Missing value for --fixture" >&2; exit 2; }
      FIXTURE="$2"
      shift 2
      ;;
    --validate-response)
      [ "$#" -ge 2 ] || { echo "Missing value for --validate-response" >&2; exit 2; }
      VALIDATE_RESPONSE="$2"
      shift 2
      ;;
    --source-revision)
      [ "$#" -ge 2 ] || { echo "Missing value for --source-revision" >&2; exit 2; }
      SOURCE_REVISION="$2"
      shift 2
      ;;
    --core-only)
      CORE_ONLY=1
      shift
      ;;
    --json)
      JSON_MODE=1
      shift
      ;;
    --print-modules)
      PRINT_MODULES=1
      shift
      ;;
    -h|--help)
      sed -n '4,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [ "$CORE_ONLY" -eq 1 ]; then
  EXPECTED_MODULES=("${METACHECK_MODULES[@]}")
else
  EXPECTED_MODULES=("${EXTENDED_METACHECK_MODULES[@]}")
fi

MODULES_CSV="$(IFS=,; echo "${EXPECTED_MODULES[*]}")"

if [ "$PRINT_MODULES" -eq 1 ]; then
  printf '%s\n' "${EXPECTED_MODULES[@]}"
  exit 0
fi

[ -f "${FIXTURE}" ] || { echo "Producer v13 fixture not found: ${FIXTURE}" >&2; exit 1; }

if [ -n "${SOURCE_REVISION}" ] && [[ ! "${SOURCE_REVISION}" =~ ^[0-9a-f]{40}$ ]]; then
  echo "Invalid Metacheck source revision: ${SOURCE_REVISION}" >&2
  exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
if [ -x "${REPO_ROOT}/.venv/bin/python" ]; then
  PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
fi

# Verify the producer fixture itself declares Schema v13 before probing.
"${PYTHON_BIN}" -c '
import json, sys
from pathlib import Path
payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
ver = payload.get("schema_version")
if ver != "13.0":
    raise SystemExit(f"Fixture schema_version must be 13.0 (got {ver!r})")
' "${FIXTURE}"

verify_response() {
  "${PYTHON_BIN}" -c '
import datetime
import json
import re
import sys

json_mode = sys.argv[1] == "1"
source_revision = sys.argv[2]
expected = [m for m in sys.argv[3].split(",") if m]
forbidden_keys = {"llm_provider", "llm_model", "gemini_model"}

response = json.load(sys.stdin)
if not isinstance(response, dict):
    raise ValueError("Metacheck response is not an object")
results = response.get("results")
if not isinstance(results, dict):
    raise ValueError("Metacheck response has no results object")
modules_run = response.get("modules_run")
if modules_run != expected:
    missing = [m for m in expected if m not in (modules_run or [])]
    extra = [m for m in (modules_run or []) if m not in expected]
    raise ValueError(
        f"Metacheck response violated the exact module contract "
        f"(missing={missing}, extra={extra})"
    )
if set(results) != set(expected):
    raise ValueError("Metacheck response did not return exactly the contracted modules")
version = response.get("metacheck_version")
if isinstance(version, list) and len(version) == 1:
    version = version[0]
if not isinstance(version, str) or not 1 <= len(version) <= 128:
    raise ValueError("Metacheck response has no bounded version")

def reject_forbidden_metadata(value):
    if isinstance(value, dict):
        if forbidden_keys.intersection(value):
            raise ValueError("Metacheck response contains forbidden model metadata")
        for child in value.values():
            reject_forbidden_metadata(child)
    elif isinstance(value, list):
        for child in value:
            reject_forbidden_metadata(child)

def report_text(output):
    report = output.get("report") if isinstance(output, dict) else None
    if isinstance(report, list):
        report = " ".join(str(item) for item in report)
    return str(report or "")

reject_forbidden_metadata(response)
errors = [
    module
    for module, output in results.items()
    if report_text(output).startswith("Error running module")
]
if errors:
    raise ValueError(f"One or more contracted modules returned an error: {errors}")

checked_at = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds").replace(
    "+00:00", "Z"
)
attestation = {
    "schema_version": 1,
    "checked_at": checked_at,
    "metacheck_version": version,
    "modules_run": expected,
    "includes_extended_paper_modules": len(expected) == 12,
    "power_use_llm": False,
}
if source_revision:
    if re.fullmatch(r"[0-9a-f]{40}", source_revision) is None:
        raise ValueError("Metacheck source revision is malformed")
    attestation["metacheck_git_sha"] = source_revision

if json_mode:
    json.dump(attestation, sys.stdout, sort_keys=True, separators=(",", ":"))
    sys.stdout.write("\n")
else:
    print(f"OK: {len(expected)} exact local modules ran under Metacheck {version}")
' "${JSON_MODE}" "${SOURCE_REVISION}" "${MODULES_CSV}"
}

if [ -n "${VALIDATE_RESPONSE}" ]; then
  [ -f "${VALIDATE_RESPONSE}" ] || { echo "Response file not found: ${VALIDATE_RESPONSE}" >&2; exit 1; }
  verify_response < "${VALIDATE_RESPONSE}"
  exit 0
fi

# Live HTTP probe: pass bearer token via stdin header file so it never lands in argv.
if [ -n "${METACHECK_API_KEY:-}" ]; then
  printf 'Authorization: Bearer %s\n' "${METACHECK_API_KEY}" \
    | curl -sf -m 900 -H @- \
        -F "modules=${MODULES_CSV}" \
        -F "file=@${FIXTURE};type=application/json" \
        "${ENDPOINT}" \
    | verify_response
else
  curl -sf -m 900 \
      -F "modules=${MODULES_CSV}" \
      -F "file=@${FIXTURE};type=application/json" \
      "${ENDPOINT}" \
    | verify_response
fi
