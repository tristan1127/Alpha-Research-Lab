# Alpha Research Lab handoff — 2026-11-21

- Branch `chore/legacy-security-cleanup` starts at `cb6fa416f111` on `main`. Two local commits separate credential cleanup from legacy migration and test fixes. Phase 2 moved 13 root scripts and retained 18 with documented reasons. [Structure and verification](docs/repository_structure.md)
- TqSdk now requires `TQSDK_USER` and `TQSDK_PASSWORD`. Tushare requires `TUSHARE_TOKEN` for uncached data. Rotate both services manually because six earlier commits contain the old values. [Redacted risk report](docs/security_credentials.md)
- Safe suite: 328 passed / 19 failed → 339 passed / 13 failed. Three training or synthetic final-evaluation tests stayed deselected. No new failures. Eleven macOS picker tests, 17 CLI checks, 22 imports and isolated Web startup passed.
- Research math, experiment protocol, licenses, local settings and protected artifacts were preserved. Pending work is manual review and credential rotation. Keep legacy Windows paths and the old metals group diagnosis as documented.
- Historical records: [Phase 1 structure and baseline](docs/archive/repository_structure_phase1.md) and [Quant Research Audit](docs/research_audit_final_report.md).
