# Alpha Research Lab handoff — 2026-11-21

- Branch `refactor/v2-foundation`, based on `42baf41`. Phase 1 organizes 37 Python files into `tools/` and `legacy/` and archives 5 historical notes in `docs/archive/`. The [structure report](docs/repository_structure.md) maps every root Python file and explains why 31 remain.
- The four research and Web entry points, protocol source hash inputs, core packages, license and attribution are preserved. Local research artifacts were checked by metadata only. No training, external accounts, real Final Holdout or trading were used in verification.
- Safe pytest scope before and after: **317 passed, 19 failed, 3 deselected, 2 warnings**. Same failing IDs and normalized messages. CLI behavior matched baseline. FastAPI home and three static assets returned HTTP 200 without startup or business endpoints.
- Debt: old Windows paths and unsafe import side effects, two legacy backtests with a missing `metals_comm` group, and suspected committed TqSdk/Tushare credentials. See the report for affected paths and the exact test selection.
- Stop at the local commit for manual review. README v2 and Liquid Glass Web UI are later phases.
