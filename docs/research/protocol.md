# What the Numbers Mean

The experiments keep upstream's protocol, so numbers stay comparable with upstream's, except for imputation (below) and where a fix corrected a model or a loader; [CHANGELOG.md](../reference/changelog.md) marks those as changing results. Six of the protocol's choices are worth knowing before you quote a number:

- **Classification** selects the checkpoint on the test split, so the reported accuracy is an upper bound ([#366](https://github.com/thuml/Time-Series-Library/issues/366)).
- **M4** validates on the test horizons, following N-BEATS ([#207](https://github.com/thuml/Time-Series-Library/issues/207)).
- **Anomaly detection** validates on rows the model is trained on ([#664](https://github.com/thuml/Time-Series-Library/issues/664)).
- **Anomaly detection** scores overlapping test windows on PSM, MSL, SMAP and SWaT, so a point counts many times ([#320](https://github.com/thuml/Time-Series-Library/issues/320), [#561](https://github.com/thuml/Time-Series-Library/issues/561)).
- **TimesNet and MSGNet** take their periods from the batch's mean spectrum, so a forecast depends on the other windows of its batch ([#62](https://github.com/thuml/Time-Series-Library/issues/62)).
- **Validation loss** is the mean of the batch means, so the windows of a smaller last batch weigh more.

Bugs this fork knows of and does not fix, because the authors' code has them too and the published numbers were measured with them: [CHANGELOG.md](../reference/changelog.md), "Known deviations".

One choice of upstream's this fork changed: **imputation** scores the rows of its own split only. Upstream's loaders put the `--seq_len` rows before a split into its first windows, as a forecast needs them for its history; imputation masked and scored them too, so its validation and test errors counted values of the earlier splits, the training split among them. Every model's imputation numbers differ from upstream's for that reason. The windows of validation and test cover their whole split, whatever `--pred_len` is; upstream leaves out the last `--pred_len` rows, which imputation does not use. The training windows are upstream's and still leave them out. A split shorter than a window is refused.

## Two notes of the original authors

- **Classification:** the accuracy on a single dataset may fluctuate between runs; the average over the datasets can be reproduced. Their reproduced checkpoints are linked in [#494](https://github.com/thuml/Time-Series-Library/issues/494).
- **Anomaly detection:** the point adjustment used in the scores corresponds to an event-level metric; the discussion is [here](https://github.com/thuml/Anomaly-Transformer/issues/14).
