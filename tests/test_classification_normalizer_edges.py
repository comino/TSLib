"""Edges of the classification normaliser once the test split uses the training statistics."""
from types import SimpleNamespace

import pandas as pd
import pytest

from tslib.data_provider.uea import Normalizer
from tslib.exp.exp_classification import Exp_Classification

HEADER = "@problemName Synthetic\n@timestamps false\n@univariate true\n@classLabel true a b\n@data\n"


def test_feature_constant_in_training_stays_in_scale():
    norm = Normalizer()
    norm.normalize(pd.DataFrame({"flat": [5.0, 5.0, 5.0], "x": [1.0, 2.0, 3.0]}))
    out = norm.normalize(pd.DataFrame({"flat": [5.0, 6.0], "x": [2.0, 3.0]}))
    assert out["flat"].tolist() == pytest.approx([0.0, 1.0])  # was 0 and 4.5e15
    assert out["x"].tolist() == pytest.approx([0.0, 1.0])


def test_real_constructor_leaves_the_training_normalizer_for_later_splits(tmp_path):
    (tmp_path / "Synthetic_TRAIN.ts").write_text(HEADER + "1,2:a\n3,4:b\n", encoding="utf-8")
    (tmp_path / "Synthetic_TEST.ts").write_text(HEADER + "101,102:a\n103,104:b\n", encoding="utf-8")
    args = SimpleNamespace(data="UEA", embed="timeF", batch_size=2, freq="h", task_name="classification",
                           root_path=str(tmp_path), num_workers=0, seq_len=2, model_id="Synthetic",
                           augmentation_ratio=0, model="DLinear", moving_avg=1,
                           use_gpu=False, gpu_type="cuda", use_multi_gpu=False)
    experiment = Exp_Classification(args)  # the other tests skip the constructor
    assert experiment.normalizer.mean.tolist() == [2.5]
    test_data, _ = experiment._get_data("TEST")
    assert test_data.normalizer is experiment.normalizer
    assert test_data.feature_df.iloc[0, 0] == pytest.approx((101 - 2.5) / (5 / 3) ** 0.5)
