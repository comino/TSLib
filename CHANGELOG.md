# Changelog

What this fork changes against [thuml/Time-Series-Library](https://github.com/thuml/Time-Series-Library),
newest first. The fork started from upstream `4e938a1` (2026-04-18).

## Unreleased

Bug fixes taken from open upstream pull requests. Each has a test that fails without it, except the typo fix, which changes no behaviour:

- **Changes results:** UEA classification normalises the test split with the training split's statistics, no longer with its own. Classification numbers differ from upstream's. ([#858](https://github.com/thuml/Time-Series-Library/pull/858), Weiping Yan)
- Classification validation no longer fails when a batch holds one sample. ([#863](https://github.com/thuml/Time-Series-Library/pull/863), sushan5140)
- M4 runs on NumPy 1.24 and later: series of unequal length load, validate and are scored by `M4Summary`. ([#857](https://github.com/thuml/Time-Series-Library/pull/857), kiwoong; extended to validation and `utils/m4_summary.py`)
- DLinear honours `--individual`; before, the flag was ignored. ([#856](https://github.com/thuml/Time-Series-Library/pull/856), HeyZiy)
- `--freq` values such as `15min` or `3h` no longer raise a KeyError in `TimeFeatureEmbedding`, TiDE and TemporalFusionTransformer. ([#261](https://github.com/thuml/Time-Series-Library/pull/261), guntherxing; reworked into one shared table)
- Typo `require_grad` in two embeddings; no change in behaviour. ([#743](https://github.com/thuml/Time-Series-Library/pull/743), anasashb)

Not taken: [#813](https://github.com/thuml/Time-Series-Library/pull/813) fixes the M4 loading error by padding or cutting every series, which changes the training data; #857 fixes it without.

- Tests: a `tests/` folder run by pytest, `requirements-test.txt` and a GitHub Actions workflow.
