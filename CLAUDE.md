# CLAUDE.md — MF Analysis

Guidance for Claude Code working in this repo. (User-global rules in `~/.claude/CLAUDE.md` also apply.)

**Cross-repo tracker:** HK `docs/ROADMAP_2026-11.md` §0 (`satyamx/money-manager-app` on `master`; locally `C:/Users/Satyam/Projects/MoneyManagerApp/Hisaab Kitaab`). Read it when picking up queued work or when your work changes an item; a session that cannot PR there ends its PR body with `§0 change: <row> → <new text>`. Cloud sessions do not load `~/.claude/CLAUDE.md`, so this line is their only pointer.

Data sources, hosts and secrets: `docs/DATA_SOURCES.md`. **This repo is PUBLIC** — nothing personal and no key is ever committed.

## What this is
A **NAV-only Indian mutual-fund analysis pipeline** — a Python batch that fetches free public data, computes honest quant/compliance facts per fund, and emits a screen + recommendation. The intended consumer is the **Hisaab Kitaab** Flutter app (separate repo) via a batch-artifact handoff (versioned JSON → Drift/SQLite). Python does not run in the app.

**It is a measurement / screening tool, NOT a skill-verified buy engine.** NAV data cannot see inside a fund's holdings.

## THE HONESTY INVARIANT (read before changing any scoring/output)
This is the load-bearing constraint of the whole project:
- **Never surface fabricated accuracy or a laundered composite.** The only out-of-sample validated signal is the within-cohort `cohort_q1` model — as of `phase_b_v5` (565-fund fit, 2026-08-06) **holdout AUC 0.537, lift 1.44x, on an effective n of ~138: weak.** Successive retrains bought coverage, never skill; each fit is measured on a different population, so never read a moving headline AUC as the model improving or degrading (history: `docs/STATUS.md`, "The 2026-08-06 retrains").
- **Never turn missing data into a number that looks like a measurement.** `INSUFFICIENT_HISTORY` refuses any fund with under 1y of NAV (`has_1y == 0`) — such rows average 76.8% imputed features vs 22.4% for the rest. Everything above that threshold ships `n_imputed`/`imputed_fraction` so the app can see how much of a score is real. AUCs from different fits are not comparable (`docs/STATUS.md`, "The 2026-08-05 retrain"). Everything else (the old utility composite) measured at/below chance.
- **Never turn missing data into a positive verdict.** Absence of evidence is a coverage flag, never a pass. HOLD is the honest default under thin evidence; a hard compliance breach forces SELL.
- **Never invent facts** — no fabricated holdings/TER/AUM/manager. Missing = `null` / "NOT AVAILABLE".
- **Never manufacture the target** by loosening a label or leaking. Report true OOS metrics (AUC / lift / precision), not raw accuracy on an imbalanced label.
- The current user-facing verdict (🟢BUY/🔵HOLD/🔴SELL) is an **explainable RULE over colour-coded metrics + hard compliance gates**, not a weighted black box. Keep it that way.

## Architecture
Module map + data flow: `docs/architecture.md`. Orientation for a human rather than a
module map: **`docs/what_this_is.md`** (what this honestly does and does not claim),
`docs/retrospective.md` (what the build learned), `docs/integration_plan.md` (the app
handoff). Four things the code won't tell you:
- `mf_overrides.py` / `overrides/` are **INPUTS ONLY** — never write scores back into them.
- `mf_sentinel.py`'s `_NEVER_HIGH` structurally bars non-regulatory alert bases from HIGH.
- `mf_holdings.py` is **never an ML feature** (unbacktestable); it reaches the verdict only via the SEBI single-issuer compliance rule.
- Forecast horizons (1m/3m/6m/1y/3y): **`docs/horizons.md`** — the menu, the bar a horizon's signal must clear, and the evaluate-once rule.
- The live orchestrator does **NOT** use `mf_pipeline.py`'s `ScoringEngine` — its FACTOR_MAP composite is being retired into Sentinel alert thresholds. `mf_pipeline.py` is research-only.

## Environment & running
- **Python: venv only** — `./.venv/Scripts/python.exe`. The bare `python`/`python3`/`pip` on PATH are broken Windows-Store stubs; never use them. (Base interpreter: `C:\Python314\python.exe`.)
- **Always set `PYTHONIOENCODING=utf-8`** when running anything that prints ₹ or emoji (cp1252 crash otherwise).
- Common commands: `docs/commands.md`.
- `mf_cache/` is **gitignored** — fetched data and the Phase-B *research* outputs (features/labels parquets, CPCV results, reports) are generated and never committed. Regenerate as needed.
- **Three exceptions live outside it, and each is there because it is unbackfillable, not for convenience** — losing any of them cannot be undone by re-running anything:
  - `ledger/` — predictions are unrealizable once lost; they must survive as repo history. Append-only: a model is retired by naming it in `ledger/superseded_models.json` (readers skip it), **never** by deleting its rows.
  - `overrides/` — the hand-curated universe manifest + category/sector overrides no free source publishes.
  - `benchmarks/` — index series and a partly hand-annotated availability sheet; **no script in this repo rebuilds them**.
  - `model/` — the **shipped** `model_artifact_cohort.json` + its `psi_reference.json`. This is the frozen, holdout-validated payload that actually scores funds, and `mf_ledger` stamps its version as the `model_id` on every prediction. It is versioned rather than generated so a 2029 outcome ties back to the exact model that made the call. **Never retrain it on a schedule** — the holdout AUC belongs to one specific fit; regenerate deliberately via `python mf_model.py --stage cohort` and commit that as a model change, **bumping `mf_model.MODEL_VERSION`** so the ledger can tell the two apart (it stamps that string as `model_id`, and `mf_eval` segments outcomes by it).

## Conventions
- **`git pull` before you start, and again before you commit — CI WRITES TO `master`.** The nightly workflow commits the appended prediction ledger back to the repo (`nightly: append prediction ledger <date> [skip ci]`), so `origin/master` moves with no human pushing anything. A local commit made against a stale base turns a one-line push into a merge conflict on `ledger/predictions.jsonl` — an append-only file that must never be resolved by picking a side. This has cost this project two sessions already; it is not a hypothetical.
- **Commit per logical step.** Pushing (also the CI deploy path) stays an explicit, separate step: don't push unless asked. Co-Author trailer required. Reviews follow global G2, triggered by what the diff touches: `/code-review` medium only for scoring, ledger, label, feature, leakage or artifact-format changes; `/security-review` only for network, secrets or publish (workflow / release) changes; none for docs-only diffs. The gitleaks hook runs on every commit.
- Surgical edits; match the existing dense, comment-rich style. New modules are pure, injected-dependency, and ship a `--selftest`.

## Current status & roadmap
`docs/STATUS.md`, newest section first — read the top section and the one your task names, never the whole file (91 KB). Local sessions also have project memory `resume-point.md`; cloud sessions cannot see memory. Phase B design detail: `docs/phase_b_design.md`.
