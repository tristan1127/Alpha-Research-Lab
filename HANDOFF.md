# Alpha Research Lab handoff — 2026-11-21

- `feat/web-glass-ui-v2` is based on `main` at `37df57a`. The FastAPI console has six bilingual Liquid Glass workspaces, persistent appearance settings, real local outputs, and preserved training, backtest, and notification controls.
- `web/static/` contains the new frontend. The Web API offers redacted console configuration, and saved realtime watches restore paused. Native picker, research algorithms, accounting, Holdout protocol, and root license are outside the change.
- Chrome and WebKit browser tests, loopback FastAPI smoke, and 14 focused Python tests passed. The safe suite recorded 329 passed, 19 historical failures, and 4 exclusions. Failure IDs match the isolated main baseline.
- [Verification report and four screenshots](docs/ui-v4/verification.md). Existing APIs cover local job and artifact state. Full research registry, dataset inventory and lineage ledger lack Web integrations.
- PR #5 follow-up adds the alpha favicon and launcher name. Audit separates live connectivity from log history, and the log API returns allowlisted request summaries while preserving raw local files.
- Follow-up verification passed 15 focused Python tests, the Chrome and WebKit mock suites, and the isolated FastAPI favicon and Audit smoke check. The macOS picker regression confirmed `/usr/bin/osascript` without a Tkinter fallback.
- Next step is visual review of [PR #5](https://github.com/tristan1127/Alpha-Research-Lab/pull/5) against the V4 reference.
