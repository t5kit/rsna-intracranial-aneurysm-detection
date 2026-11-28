import numpy as np
import pandas as pd
import pytest

from rsna_aneurysm.evaluation import per_label_auc, weighted_multilabel_auc

PRESENCE = "Aneurysm Present"
LOCS = [f"loc{i}" for i in range(13)]


def _random_frame(n: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    cols = [PRESENCE, *LOCS]
    y_true = pd.DataFrame(rng.integers(0, 2, size=(n, len(cols))), columns=cols)
    y_pred = pd.DataFrame(rng.random(size=(n, len(cols))), columns=cols)
    return y_true, y_pred


def _score(y_true, y_pred):
    return weighted_multilabel_auc(y_true, y_pred, presence_label=PRESENCE, location_labels=LOCS)


def test_perfect_prediction_is_one():
    y_true, _ = _random_frame(200, 0)
    assert _score(y_true, y_true.astype(float)) == pytest.approx(1.0)


def test_equals_half_presence_plus_half_mean_locations():
    y_true, y_pred = _random_frame(300, 1)
    aucs = per_label_auc(y_true, y_pred, [PRESENCE, *LOCS])
    expected = 0.5 * (aucs[PRESENCE] + np.mean([aucs[c] for c in LOCS]))
    assert _score(y_true, y_pred) == pytest.approx(expected)


def test_single_class_label_is_skipped():
    y_true, y_pred = _random_frame(100, 2)
    y_true["loc0"] = 0
    assert 0.0 <= _score(y_true, y_pred) <= 1.0


def test_length_mismatch_raises():
    y_true, y_pred = _random_frame(50, 3)
    with pytest.raises(ValueError):
        _score(y_true, y_pred.iloc[:10])
