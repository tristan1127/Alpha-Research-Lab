# V1.0 source release · 2026-12-05

This is an independent source snapshot prepared for owner approval. It includes the completed V1.0 synthetic platform, refined bilingual dashboard and the already present Phase 5B-1 diagnostic code/tests and Phase 5B-2 design-only configuration. No new historical experiment is authorized by this release.

## Publication boundary

The previous `codex/research-platform-clean` root contains personal machine paths and historical screenshots. A descendant would retain them. This candidate therefore starts a new root under `codex/v1-release-clean`; it neither merges nor rewrites existing history. The existing GitHub legacy history still contains old credential literals. Their revocation/rotation and remote-history remediation require a separate owner decision; publishing this branch cannot repair other branches or pull-request references.

Included: source, tests, synthetic generation, safe configuration templates, dependency manifests, AGPL license, vendored chart licenses and reviewed narrative documentation. Excluded: market rows, raw downloads, saved models, full private experiment reports, protocol instances, account settings, logs, old screenshots and internal planning notes. Older narrative reports are clearly marked as historical; they are not current acceptance claims. Publication copies normalize local paths and repair stale links. Original reports, hashes, preregistrations and private protocols remain unchanged in the research checkout and archives. The four hash-bound Phase 4B preregistrations are byte-identical; three original relative links inside them require the corresponding historical checkout.

The source modules that determine frozen joint/anatomy/diversity fingerprints and Final Holdout gates are byte-identical to the research workspace. Four optional legacy helper defaults use the current user's home directory instead of a specific Windows username; no download/import helper was executed. Synthetic test paths and dummy credential fixtures remain intentionally present.

## Reproduction and verification

Follow [README](../README.md) to create a Python 3.11 environment and run the fixed-seed synthetic demo in a new directory. The dependency manifests use version ranges; the demo saves actual Python/NumPy/pandas versions and source hashes and rejects incompatible resume. Cross-version bit-for-bit reproduction is not promised. Historical protocols require their recorded original checkout and environment.

Release validation results will be recorded here before approval. The candidate contains no private dataset fixtures. No live broker acceptance or profitability claim is made.

## Documentation map

- [Architecture and methodology](V1_METHODOLOGY.md), [contracts](V1_CONTRACTS.md), [verified evidence and negative findings](V1_VERIFICATION.md).
- [Data sources and restrictions](DATA_CATALOG.md), [research index](RESEARCH_INDEX.md), [retention and recovery](STORAGE_POLICY.md), [roadmap](ROADMAP.md).
- Detailed private reports, archive proposals and the local security audit stay with the owner; they are not publication assets.

No push, history rewrite, branch/worktree removal or research artifact deletion has been performed. Approval must name this exact candidate and destination. Do not merge legacy ancestry, force-push, push all branches, mirror, or push all tags.
