# Separate clean distribution repository recommendation

**Proposal only. No repository creation, push, visibility change, default-branch change or GitHub Release has been performed.**

Create a separate, owner-approved repository such as **Alpha-Research-Lab-Distribution**, with default branch **`main`**. Keep the existing research repository and its branches/worktrees/private archives intact. Do not fork or merge its credential-bearing legacy history into the new repository.

Use the audited V1.0 baseline `48e610a4dfe5386822168d6cc8270735ed86c861` and its sanitized independent ancestors, followed only by the reviewed V1.0.1 distribution commits. Review every object reachable from the exact proposed tip. This distribution history has no connection to the old research ancestry; commit strings in historical documentation are references, not Git parents.

Recommended sequence after owner approval:

1. Agree on the new repository name, account/organization and intended visibility. Create it empty, without generated README/license commits. Set its default branch to `main` after pushing the exact approved candidate as `main`.
2. Run the included GitHub Actions matrix on the new repository. Review actual hosted-runner results; local/container tests do not prove hosted CI succeeded.
3. Tag the approved commit **`v1.0.1`** and create a formal GitHub Release using the reviewed release notes. Attach the sanitized source archive and SHA-256 checksums if desired. No wheels, private protocols, datasets, checkpoints or experiment outputs should be attached.
4. Keep publication explicit. This candidate adds no workflow that auto-publishes, pushes tags or changes repository settings. Avoid `--force`, `--all`, `--mirror` and bulk tag pushes.

The new distribution repository does not revoke old credentials or remove existing remote history, pull refs, caches or forks. Credential rotation/revocation and remediation of the old repository remain separate owner decisions. Do not claim that the old remote is safe because the new repository is clean.

The AGPL license and upstream attribution remain. Vendored chart-library MIT notices remain. Third-party market-data rights are separate from source licensing. All release screenshots must come from the isolated synthetic demo and be checked for account information, private paths and real market payloads before inclusion.
