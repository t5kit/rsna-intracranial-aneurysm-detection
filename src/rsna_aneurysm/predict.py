"""推論（Kaggle提出用）。

TODO:
  - このコンペはコード提出型で、テストデータは Kaggle の評価用APIからシリーズ単位で渡される。
    API の形式（入力: シリーズのDICOMフォルダ、出力: 14ラベルの確率）を確認して実装する
  - 学習済みの重みは Kaggle Dataset / Kaggle Models として渡す（インターネットなしで動くこと）
  - ローカルでは、train の一部を擬似テストとして同じ関数で推論できるようにしておく
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from rsna_aneurysm.config import Config


def predict_series(series_dir: Path, cfg: Config) -> pd.Series:
    """1シリーズ分の DICOM フォルダから、14ラベルの確率を返す。"""
    raise NotImplementedError("推論は未実装です（モジュールの TODO を参照）")
