# Common commands

Moved out of `CLAUDE.md` on 2026-12-05 (each also answers `--help`). Run with the venv's python and
`PYTHONIOENCODING=utf-8` (CLAUDE.md, Environment).

- `python bootstrap.py --funds "Parag Parikh Flexi Cap" ...` — fetch/refresh real data into `mf_cache/`.
- `python mf_model.py --stage cohort` — (re)train + write the cohort model artifacts.
- `python mf_model.py --stage cohort --horizon <key>` — fit + score one horizon (`docs/horizons.md`); **evaluate-once: refuses a second run**.
- `python mf_infer.py --selftest` — verify numpy inference == sklearn (bit-exact).
- `python mf_features.py --selftest` / `python mf_cv.py --selftest` — anti-lookahead / leakage checks.
- `python mf_overrides.py --propose --out overrides/_sector_proposals.csv` — SUGGEST sectors for the blocked funds (review surface; never auto-applied).
- `python mf_managers.py --template --out mf_cache/managers_template.csv` — blank skeleton for the hand-sourced manager history; `--validate` a filled one.
- `python mf_agent_orchestrator.py` — mock demo (interactive profile prompts; pass `profile_config=` in code to skip).
- Live scoring: `MasterOrchestrator(live=True).evaluate("<fund name or ISIN>", profile_config={...})`.
