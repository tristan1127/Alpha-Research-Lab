@/Users/daphnischloe/.codex/RTK.md

## Development

- Use one Codex chat per focused task. Read `HANDOFF.md` once when starting a chat.
- Prefer targeted searches and exclude dependencies, caches, generated results and datasets. Bound terminal output and rerun successful checks only when the inputs or the concern change.
- Make the smallest change that preserves callers, provenance and existing strategy semantics. Run focused checks first and the full relevant suite when shared interfaces or safety boundaries change.
- Update `HANDOFF.md` at the end with the changed files, verification, open issues and next task.

## Experiments

- Use the Coding Agent for code, architecture, bug fixes, data adapters, tests, CLI and experiment tooling, Git and maintenance.
- The owner runs formal large-scale training, formula search and backtests in a local Terminal. Provide copyable commands and a frozen configuration, verified with small synthetic smoke tests when feasible. Automated regression tests may exercise the complete protocol on temporary synthetic data.
- Add experiment controls as the runners evolve. Prioritize parameterized configs, explicit inputs and outputs, fixed seeds, saved logs and progress, checkpoint/resume support and concise machine-readable results.
- Keep SPY Final Holdout from 2024-01-01 sealed. During maintenance, leave WRDS downloads, restricted source data and the AlphaMaster checkout and virtual environment untouched.
- Use the private run and archive directories in the [storage policy](docs/STORAGE_POLICY.md). Before removing an old worktree, verify its durable refs, bundle, clean status and any unique ignored files. Inspect outgoing Git history for restricted data, artifacts and credentials.
