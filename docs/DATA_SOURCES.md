# Data sources — mutual-fund-pipeline (PUBLIC repo)

Cross-repo summary, cloud checklist and costs: Hisaab Kitaab `docs/MARKET_DATA.md`
(`satyamx/money-manager-app`, private). Audited 2026-12-05. **No new source**; everything is keyless.

| Data | Host | Code |
|---|---|---|
| Daily NAV for every scheme | `www.amfiindia.com` (`/spages/NAVAll.txt`) | `mf_datasources.py` `AMFI_NAVALL` |
| Market-cap categorisation page + XLSX | `www.amfiindia.com`, fallback `portal.amfiindia.com` | `mf_datasources.py` `AMFI_CAPLIST_PAGE`, `XLSX_BASE`, `XLSX_BASE_ALT`, `ALLOWED_HOSTS` |
| NAV history per scheme | `api.mfapi.in` | `mf_datasources.py` `MFAPI_BASE` |
| Optional: Agent D sentiment | `api.anthropic.com` — needs `ANTHROPIC_API_KEY`, returns NEUTRAL without it | `mf_datasources.py`, `mf_agent_orchestrator.py`; **not used by the nightly run** |
| Optional: stock / sector prices | Yahoo via `yfinance` (hosts inside the library) | `mf_realstore.py` `stock_prices`, called from the orchestrator's top-10 path |
| CI only | `github.com`, `api.github.com` (ledger commit, release publish) | `.github/workflows/nightly.yml` |

`mfdata.in` appears only in description strings of the mock source table; nothing fetches it.

## Cloud allowlist (shared Python environment)
`www.amfiindia.com`, `portal.amfiindia.com`, `api.mfapi.in`. Add the Yahoo hosts (`query1.finance.yahoo.com`,
`query2.finance.yahoo.com`, `fc.yahoo.com`) **only if** a cloud run logs a yfinance failure — it is unverified
whether the nightly path reaches the stock-price call. Leave `api.anthropic.com` out (it would need a key in
the environment).

## Rules
- **Public repo:** nothing personal (holdings, CAS, PAN, folios) and no key is ever committed. The committer
  email is public (`docs/ci.md`).
- `.env` gitignored; `.env.example` lists names only. Never print a key (the code prints only the variable
  name and an `sk-ant-...` placeholder).
- `.githooks/pre-commit` runs gitleaks on every commit (enable per clone: `git config core.hooksPath .githooks`).
- Full-history gitleaks on 2026-12-05: **0 findings over 203 commits** — no history rewrite needed.
- Never add Tapetide or any market-data MCP to `.mcp.json`; no MCP runs in the batch.
