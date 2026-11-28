"""train.csv と folds.csv の読み込み。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from rsna_aneurysm.config import Config


def find_data_root(cfg: Config) -> Path:
    """設定の data_root に train.csv が無ければ、/kaggle/input の下を探す（Kaggle対策）。"""
    if cfg.train_csv.exists():
        return cfg.data_root
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        name = cfg["competition"]["train_csv"]
        for pattern in [f"*/{name}", f"*/*/{name}"]:
            hits = sorted(kaggle_input.glob(pattern))
            if hits:
                return hits[0].parent
    raise FileNotFoundError(
        f"train.csv が見つかりません: {cfg.train_csv}\n"
        "`rsna-aneurysm download` でデータを取得するか、--paths / RSNA_DATA_ROOT で場所を指定してください"
    )


def load_train(cfg: Config) -> pd.DataFrame:
    df = pd.read_csv(find_data_root(cfg) / cfg["competition"]["train_csv"])
    missing = [c for c in [cfg.id_column, *cfg.all_labels] if c not in df.columns]
    if missing:
        raise ValueError(f"train.csv に必要な列がありません: {missing}")
    if df[cfg.id_column].duplicated().any():
        raise ValueError(f"{cfg.id_column} に重複があります")
    return df


def load_train_with_folds(cfg: Config) -> pd.DataFrame:
    if not cfg.folds_csv.exists():
        raise FileNotFoundError(
            f"folds.csv がありません: {cfg.folds_csv}\n先に `rsna-aneurysm split` を実行してください"
        )
    df = load_train(cfg)
    folds = pd.read_csv(cfg.folds_csv)
    merged = df.merge(folds, on=cfg.id_column, how="left")
    if merged["fold"].isna().any():
        raise ValueError(
            "folds.csv に含まれないシリーズがあります（train.csv と folds.csv が対応していません）"
        )
    merged["fold"] = merged["fold"].astype(int)
    return merged
