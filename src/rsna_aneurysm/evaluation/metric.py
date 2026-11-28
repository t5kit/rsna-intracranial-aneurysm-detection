"""評価指標：重み付きマルチラベルAUC。

14ラベル（動脈瘤の有無 + 13部位）それぞれのROC AUCを計算し、
有無に presence_weight（=13）、各部位に1の重みを付けて加重平均する。
= 0.5 * (AUC_presence + mean(AUC_locations)) と同じ値になる。

※ 公式の実装と一致するかは、コンペの Evaluation ページ / 公式メトリクスで要確認。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

if TYPE_CHECKING:
    from rsna_aneurysm.config import Config


def per_label_auc(
    y_true: pd.DataFrame, y_pred: pd.DataFrame, labels: Sequence[str]
) -> dict[str, float]:
    """ラベルごとのAUC。正例または負例しか無いラベルは NaN。"""
    out: dict[str, float] = {}
    for label in labels:
        t = y_true[label].to_numpy()
        p = y_pred[label].to_numpy()
        out[label] = float("nan") if len(np.unique(t)) < 2 else float(roc_auc_score(t, p))
    return out


def weighted_multilabel_auc(
    y_true: pd.DataFrame,
    y_pred: pd.DataFrame,
    *,
    presence_label: str,
    location_labels: Sequence[str],
    presence_weight: float = 13.0,
) -> float:
    """y_true / y_pred は同じ行順・同じ列名のDataFrame（行=シリーズ）。"""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true と y_pred の行数が一致しません")
    labels = [presence_label, *location_labels]
    aucs = per_label_auc(y_true, y_pred, labels)
    weights = {label: 1.0 for label in location_labels}
    weights[presence_label] = float(presence_weight)

    valid = [label for label in labels if not np.isnan(aucs[label])]
    if not valid:
        raise ValueError("AUCを計算できるラベルがありません（全ラベルが単一クラス）")
    total_w = sum(weights[label] for label in valid)
    return float(sum(weights[label] * aucs[label] for label in valid) / total_w)


def score(y_true: pd.DataFrame, y_pred: pd.DataFrame, cfg: Config) -> float:
    """設定に書かれたラベルと重みで評価する。"""
    return weighted_multilabel_auc(
        y_true,
        y_pred,
        presence_label=cfg.presence_label,
        location_labels=cfg.location_labels,
        presence_weight=cfg["metric"].get("presence_weight", 13),
    )
