"""CVの分割。

- グループ単位で分割し、同じグループが学習と検証にまたがらないようにする
- 「動脈瘤の有無」で層化する
- 一度作った folds.csv は使い回す（毎回作り直さない）
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def make_folds(
    df: pd.DataFrame,
    *,
    id_column: str,
    group_column: str,
    stratify_on: str,
    n_splits: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """id_column と fold 列だけのDataFrameを返す。"""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = pd.Series(-1, index=df.index, dtype=int)
    for fold, (_, valid_idx) in enumerate(sgkf.split(df, df[stratify_on], groups=df[group_column])):
        folds.iloc[valid_idx] = fold
    if (folds < 0).any():
        raise RuntimeError("foldが割り当てられていない行があります")
    return pd.DataFrame({id_column: df[id_column].to_numpy(), "fold": folds.to_numpy()})


def check_no_group_leak(
    df: pd.DataFrame, folds: pd.DataFrame, *, id_column: str, group_column: str
) -> None:
    """同じグループが複数のfoldにまたがっていないか検査する。"""
    cols = list(dict.fromkeys([id_column, group_column]))  # 同じ列名のときの重複を避ける
    merged = df[cols].merge(folds, on=id_column)
    n_folds_per_group = merged.groupby(group_column)["fold"].nunique()
    leaked = n_folds_per_group[n_folds_per_group > 1]
    if len(leaked):
        raise AssertionError(f"グループが複数foldにまたがっています: {list(leaked.index[:5])}")
