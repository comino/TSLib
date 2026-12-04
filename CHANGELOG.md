# Changelog

What this fork changes against [thuml/Time-Series-Library](https://github.com/thuml/Time-Series-Library),
newest first. The fork started from upstream `4e938a1` (2026-04-18).

## Unreleased

Bug fixes taken from open upstream pull requests, each with a test:

- **Changes results:** UEA classification normalises the test split with the training split's statistics, no longer with its own. Classification numbers differ from upstream's. ([#858](https://github.com/thuml/Time-Series-Library/pull/858), Weiping Yan)
- Classification validation no longer fails when a batch holds one sample. ([#863](https://github.com/thuml/Time-Series-Library/pull/863), sushan5140)
- M4 series of unequal length load on NumPy 1.24 and later. ([#857](https://github.com/thuml/Time-Series-Library/pull/857), kiwoong)
- DLinear honours `--individual`; before, the flag was ignored. ([#856](https://github.com/thuml/Time-Series-Library/pull/856), HeyZiy)
- `--freq` values such as `15min` or `3h` no longer raise a KeyError in `TimeFeatureEmbedding`. ([#261](https://github.com/thuml/Time-Series-Library/pull/261), guntherxing; reworked)
- Typo `require_grad` in two embeddings; no change in behaviour. ([#743](https://github.com/thuml/Time-Series-Library/pull/743), anasashb)

Not taken: [#813](https://github.com/thuml/Time-Series-Library/pull/813) fixes the M4 loading error by padding or cutting every series, which changes the training data; #857 fixes it without.

- Tests: a `tests/` folder run by pytest, `requirements-test.txt` and a GitHub Actions workflow.
