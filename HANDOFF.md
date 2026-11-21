# Alpha Research Lab handoff — 2026-11-21

- Phase 3 is based on `main` at `5cae397`, with the bilingual V4 console from PR #5. PR #3 has a `HANDOFF.md` merge conflict. Its credential cleanup and import guards were adapted at existing paths.
- TqSdk/Tushare require environment credentials. Web settings responses omit secrets, new request diagnostics omit raw exceptions and inputs, and the local console enforces a loopback Host and same-origin requests. V4 static assets and research core are unchanged.
- Offline Python comparison moved from 330 passed / 19 failed / 4 deselected to 357 passed / 1 failed / 4 deselected. Chrome, WebKit and the loopback FastAPI smoke check passed.
- The remaining failure is the stale legacy `Config.INPUT_DIM` and zero fallback schema. Next steps are provider-side credential rotation, fixing that compatibility path, and piloting the offline CI plan.
- [Phase 3 review, test comparison and CI proposal](docs/phase3_stabilization.md).
