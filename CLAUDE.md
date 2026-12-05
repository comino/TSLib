# TSLib (comino/TSLib)

A public, AI-driven fork of thuml/Time-Series-Library that aims to include modern models and to provide modern tools and benchmark datasets. Everything here is public: no private paths or data in code, commits or pull requests.

## Release path
Branch → pull request on **comino/TSLib** → CI green → merge to `main`. There is no deployment; `main` is the release. Nothing is posted to thuml/Time-Series-Library: in a fork `gh pr create` targets the parent, so pass `-R comino/TSLib`.

Taking in an upstream pull request: fetch it (`git fetch upstream pull/<n>/head:pr-<n>`), write a test that fails on `main`, merge it with `git -c merge.directoryRenames=true merge pr-<n>` so its author stays the commit author and its files land under `tslib/` (upstream's `models/`, `layers/`, `utils/`, `data_provider/` and `exp/` live there), add a line to `CHANGELOG.md` with the PR number and author. Git cannot place two things: a change to `run.py` belongs in `tslib/cli.py`, and imports in new files need the `tslib.` prefix. A change that alters results against upstream is marked as such there.

## What is live
`main` on GitHub; `CHANGELOG.md` lists what differs from upstream. A push to `main` publishes `docs/` to https://comino.github.io/TSLib/ (workflow `docs`).

## Required gates
The `tests` workflow (`.github/workflows/tests.yml`): the three lines of its `test` job give the same result locally; its `install` job installs the package and uses it from another folder. Its `docs` job builds the documentation site (`docs/`, `zensical.toml`) and fails on a broken link; `docs/reference/models.md` and `cli.md` are generated (`python -m tools.gen_docs`). Every change of behaviour comes with a test that is red without it.

## Exercise path
The tests build their inputs in memory or in a temp folder; none downloads a dataset. One trains for an epoch: the documentation's CSV example.

## Error signature
A red `tests` workflow run.

## Conventions
- AI-written commits end with an `AI-written: Claude` trailer.
- Model code stays numerically equal to upstream unless `CHANGELOG.md` says otherwise.
- A test marked `known_deviation` (`tests/known.py`) pins a confirmed bug that stays: fixing it would move a model's numbers, which is the owner's decision.
