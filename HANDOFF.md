# Alpha Research Lab handoff — 2026-11-21

- Final Phase 3 review on PR #6, based on main `5cae397`. Existing PR #3 remains Draft pending Phase 3 merge.
- All in-repo MT5 initializers now require explicit credentials. Web settings replace atomically with POSIX `0600` on write. Default localhost origins, AI URL protection, and provider/log redaction were reviewed and verified with fixtures.
- Offline regression is 364 passed / 1 historical failure / 4 deselected. Chrome, WebKit and IPv4/IPv6 loopback FastAPI passed. The exact macOS chooser script compiled and picker unit tests passed. Native GUI selection was unavailable without system keyboard access.
- The `Config.INPUT_DIM` compatibility defect remains visible. Original artifact metadata and research/formula code were verified unchanged. Merge approval requires owner confirmation of TqSdk password and Tushare token rotation.
- [Final Phase 3 audit, 18-test review, and verification](docs/phase3_stabilization.md).
