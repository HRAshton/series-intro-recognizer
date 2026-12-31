# Release process

Renovate proposes dependency updates on Monday. Patch and minor updates may
automerge after required checks pass and the configured release age has elapsed.
Major updates and security alerts require review.

Pull requests must have Conventional Commit titles. Use squash merges with
the PR title as the commit subject so the release planner can read it.
Configure branch protection on `master` to require the PR checks and enable
GitHub auto-merge. Renovate's schedule controls when it proposes updates;
an eligible PR can merge later.

Pushes to `master` run checks. The PyPI workflow runs on Thursdays at 09:17 UTC
or manually from `master` in GitHub Actions. The GitHub Tag Action calculates
the next version from the repository's latest stable `vX.Y.Z` tag. The workflow
verifies that tag is reachable from `master`. A `feat` bumps minor, `fix` and `perf`
bump patch, and a `!` or `BREAKING CHANGE:` footer on a conventional commit
bumps major. Other types do not trigger a release by themselves. Dependency
changes are included in the next release that is triggered.

The workflow tests the selected commit, builds and checks the distributions,
pushes the version tag, publishes the built files with PyPI Trusted Publishing,
and creates a GitHub release with generated notes. If there are no release
commits, it exits without publishing.

If publishing fails after the tag is pushed, use **Re-run failed jobs** on
the original GitHub Actions run. It retains the original commit and build
artifact. Before uploading, the publish job verifies the SHA-256 of each
existing PyPI file against that artifact and uploads only missing files.
A mismatch fails the job. If PyPI already accepted the files, rerun the failed
GitHub release job only. Avoid rerunning all jobs after a tag has been created.

The PyPI trusted publisher must point to `release.yml` and the GitHub
environment `release`. The CUDA checks require a suitable self-hosted runner.
