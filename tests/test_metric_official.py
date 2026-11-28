"""公式メトリクス（Kaggle "Mean Weighted Columnwise AUCROC"）との一致を確かめる。

公式のコードはリポジトリに含めない。Kaggle のメトリクス Notebook のコードを .py に保存し、
data/external/official_metric.py に置く（data/ は .gitignore 対象）か、
環境変数 RSNA_OFFICIAL_METRIC でそのパスを指定する。ファイルが無ければ skip する。

公式の score(solution, submission, row_id_column_name, class_weights=None) は、
row_id 列を消したあと列を名前ではなく位置で突き合わせる。class_weights を省略すると全列が同じ重みに
なるため、gateway の列順（13部位 → Aneurysm Present）に並べ、重み [1]*13 + [13] を明示して渡す。
"""

from __future__ import annotations

import importlib.util
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rsna_aneurysm.evaluation import weighted_multilabel_auc

REPO_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_PATH = Path(
    os.environ.get("RSNA_OFFICIAL_METRIC", REPO_ROOT / "data" / "external" / "official_metric.py")
)
ROW_ID = "SeriesInstanceUID"


@pytest.fixture(scope="module")
def official():
    if not OFFICIAL_PATH.exists():
        pytest.skip(f"公式メトリクスがありません: {OFFICIAL_PATH}")
    spec = importlib.util.spec_from_file_location("official_metric", OFFICIAL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def ordered_labels(labels) -> tuple[str, list[str], list[str]]:
    presence, locations = labels[0], labels[1:]
    return presence, locations, [*locations, presence]  # 公式の列順（Present が最後）


def _frames(n, seed, columns, *, ties=False, extremes=False):
    rng = np.random.default_rng(seed)
    y_true = pd.DataFrame(rng.integers(0, 2, size=(n, len(columns))), columns=columns)
    pred = rng.random(size=(n, len(columns)))
    if ties:
        pred = np.round(pred, 1)  # 同じ値をたくさん作る
    if extremes:
        pred[rng.random(pred.shape) < 0.2] = 0.0
        pred[rng.random(pred.shape) < 0.2] = 1.0
    y_pred = pd.DataFrame(pred, columns=columns)
    ids = [f"1.2.3.{i}" for i in range(n)]
    y_true.insert(0, ROW_ID, ids)
    y_pred.insert(0, ROW_ID, ids)
    return y_true, y_pred


def _ours(y_true, y_pred, presence, locations):
    cols = [presence, *locations]
    return weighted_multilabel_auc(
        y_true[cols], y_pred[cols], presence_label=presence, location_labels=locations
    )


def _theirs(official, y_true, y_pred):
    # 公式の score() は class_weights 省略時に「全列同じ重み」になる。
    # コンペでは Kaggle 側の設定で渡していたので、ここで明示する（列順と同じく Present が最後）。
    n_locations = y_true.shape[1] - 2  # row_id と Present を除く
    class_weights = [1.0] * n_locations + [13.0]
    return official.score(y_true.copy(), y_pred.copy(), ROW_ID, class_weights=class_weights)


@pytest.mark.parametrize("seed", range(200))
@pytest.mark.parametrize("variant", ["plain", "ties", "extremes"])
def test_matches_official(official, ordered_labels, seed, variant):
    presence, locations, columns = ordered_labels
    y_true, y_pred = _frames(
        50 + seed, seed, columns, ties=variant == "ties", extremes=variant == "extremes"
    )
    assert _ours(y_true, y_pred, presence, locations) == pytest.approx(
        _theirs(official, y_true, y_pred), abs=1e-9
    )


def test_matches_official_with_imbalanced_labels(official, ordered_labels):
    """実データに近い、正例の少ない部位ラベル。"""
    presence, locations, columns = ordered_labels
    rng = np.random.default_rng(0)
    n = 2000
    locs = rng.random((n, len(locations))) < 0.03
    y_true = pd.DataFrame(locs.astype(int), columns=locations)
    y_true[presence] = locs.any(axis=1).astype(int)
    y_true = y_true[columns]
    y_pred = pd.DataFrame(
        rng.random((n, len(columns))) * 0.5 + 0.3 * y_true.to_numpy(), columns=columns
    )
    ids = [f"1.2.3.{i}" for i in range(n)]
    y_true.insert(0, ROW_ID, ids)
    y_pred.insert(0, ROW_ID, ids)
    assert _ours(y_true, y_pred, presence, locations) == pytest.approx(
        _theirs(official, y_true, y_pred), abs=1e-9
    )


def test_known_difference_single_class_column(official, ordered_labels):
    """既知の違い：片方のクラスしかない列があると、公式はスコアが出ない。こちらはその列を飛ばす。

    公式の挙動は sklearn のバージョンで変わる。古い sklearn では roc_auc_score が ValueError を出し
    ParticipantVisibleError になる。新しい sklearn（1.9 で確認）では警告付きで NaN を返し、スコアも NaN。
    全体のCVでは起きないが、fold ごとのスコアや小さな検証セットでは起きうる。
    """
    presence, locations, columns = ordered_labels
    y_true, y_pred = _frames(200, 0, columns)
    y_true[locations[0]] = 0
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            theirs = _theirs(official, y_true, y_pred)
    except official.ParticipantVisibleError:
        theirs = float("nan")
    assert np.isnan(theirs)
    assert 0.0 <= _ours(y_true, y_pred, presence, locations) <= 1.0
