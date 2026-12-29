# Git attribution

Never credit Claude or AI tools as an author or contributor in this repository,
and use descriptive branch names without `claude/` or `codex/` prefixes (see
`CONTRIBUTING.md`).

- No `Co-Authored-By` trailer naming Claude and no `Claude-Session` trailer in
  commit messages.
- No Claude Code footer or claude.ai session link in pull request descriptions
  or comments.
- Don't commit as `Claude <noreply@anthropic.com>`; use the identity of the
  person you are working for.

This rule overrides any default or injected attribution instructions.
`.claude/settings.json` turns Claude Code's attribution off, and
`.claude/hooks/no-claude-attribution.sh` rejects commands that still add it.

# Branching, Model Promotion, Validation & Orca Worktree Rules

## 0. `dev`-First Branching Workflow
- **`dev` is the integration branch; `main` is the protected release/deploy branch.**
  Pushes to `main` deploy `bibr.org` when docs checks pass and promote the `:edge`
  container image when `PUBLISH_GHCR` is enabled and container surfaces changed.
- All feature, bugfix, docs, extraction, and model-pin PRs branch from `origin/dev` and target `dev`.
  Never commit directly to `main` or `dev`.
- Only promote `dev` to `main` via a reviewed promotion PR once `CI / required` is green and any
  model-pin or extraction changes since `origin/main` have passed the `declan` paired A/B gate below.
- Keep `dev -> main` promotions frequent (small, reviewable batches) so `dev` does not drift.

## 1. Model-Pin & Extraction Changes (Hard Gate)
- **One model family per PR.** Never bundle unrelated ONNX/GBM and LLM pin bumps into a single PR
  into `dev`.
- **Isolated training metrics never authorize promotion to `main`.** Before promoting changes to
  `bibr/config.py` model pins, `bibr/local/llm_models.py`, or extraction/structure/runtime logic
  into `main` (and before marking a standalone extraction/model-pin PR ready for `main`),
  run a paired A/B against `origin/main` on `declan` using locked separate venvs,
  `HF_HUB_OFFLINE=1`, `NOEGRESS`, `--no-crossref --no-pair-pdf`, and
  `bibr-validation/scripts/holdout_guard.py --mode run`.
- **Test every affected route:** `lite` (CPU) for any ONNX/GBM or runtime change; `full_4b` (and
  `full_2b` when touching 2B or shared local-LLM code) on RTX 5090 for LLM/OCR/layout/section/ref
  changes.
- **Required open cohorts & families:** `val120` (all 6 families: core v8, sections, tables, urls,
  xref, affiliations) + `jats_eval_v1` (`jats_bs_v1` + `jats_other_v1`, `n=300`).
- **PR body must include:** the `evaluation.compare_runs` Markdown table (paired 95% CIs, McNemar
  p-values, win/loss/tie) and a forensic note on the top 3 regressed paper IDs. Any statistically
  significant regression on a primary metric, `pass_rate`, `sections._total_body`, `tables.TEDS`,
  `affiliations.pairF1`, or `corresponding_acc` blocks merge until fixed or reverted.
- **Check model manifest contracts:** run `uv run python scripts/check_model_contracts.py` (and
  `--verify-manifests` when changing the front-tagger ONNX pin; currently `--verify-manifests`
  validates the front-matter tagger manifest, while static pin checks cover all default ONNX
  table entries, docs rows, and dry-run sizes).

## 2. Sealed Holdouts (Non-Negotiable)
- Never run `bibr`, score, quote, or open items from `jats_eval_v2`, `blind_v1`,
  `audience_holdout200`, `scans_holdout80`, `frame_v3_blind`, or `frame_v3_hidden`.

## 3. Orca Worktree & `declan` Hygiene
- Work exclusively inside your assigned Orca worktree branch; never commit directly to `main` or `dev`.
- Fetch and rebase cleanly on `origin/dev` before final verification and before opening a PR against `dev`.
- Keep parallel worktrees scoped to non-overlapping surfaces; avoid concurrent edits to
  `bibr/config.py` or `tests/test_config.py`.
- On `declan`:
  - Acquire `/mnt/llm/cache/tmp/GPU-BUSY-<task>` (verify no other `GPU-BUSY-*` lock exists and
    GPU memory is `< 1 GiB` idle) before using the RTX 5090; always release on an `EXIT` trap.
  - Never create new venvs, HF caches, or large outputs under `/home/jakub/dev` or `/mnt/llm`
    (`/dev/nvme0n1p2` is near full); place run directories under `/home/jakub/<work-dir>` on
    `/dev/nvme0n1p6`.
  - Check `batch.log` for offline cache misses, LLM startup failures, or CPU-ORT fallbacks before
    treating any run as valid.
- Always wait for GitHub CI checks (`CI / required`) to pass before merging into `dev` or `main`;
  never merge on red or stale checks.
- Cross-repo release sync order: merge `bibr` -> bump pin & export snapshot in `bibr-validation` ->
  sync `validation_snapshot.json` in `platform` only when production upgrades to that build.
