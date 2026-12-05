# Contributing

Changes are welcome: a bug fix, a model, a dataset, a better page of the documentation. Open a pull request at [comino/TSLib](https://github.com/comino/TSLib/pulls); for a question or an idea, open an [issue](https://github.com/comino/TSLib/issues).

## What a pull request needs

- **A test that fails without your change.** `python -m pytest` runs the suite on a CPU in a few minutes; the tests build their inputs themselves and download nothing.
- **A line in `CHANGELOG.md`.** If the change alters the numbers of a model or dataset, say so there: model code stays numerically equal to the original library unless the changelog names the difference.

## Adding a model

The documentation walks through it: [Add your model](https://comino.github.io/TSLib/research/own-model/). In short: the model file in `tslib/models/`, an entry in `tslib/registry.py` with the tasks it offers, a line in `tools/papers.csv`, and one script in `scripts/` that reproduces a number of the paper. Then run `python -m tools.gen_docs` to update the model table.

## Where this code comes from

This library is a fork of [Time-Series-Library](https://github.com/thuml/Time-Series-Library) by the THUML group at Tsinghua University. Its authors are not involved in this fork; please send changes for the fork here, not to them.
