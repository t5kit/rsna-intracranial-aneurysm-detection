"""モデル。model.type で選ぶ。

torch が必要なモデルは "モジュール:クラス名" の文字列で登録し、使うときにだけ import する
（メタデータのベースラインは torch なしで動くように）。
"""

from __future__ import annotations

import importlib

from rsna_aneurysm.models.metadata import MetadataLogReg

MODELS = {
    "metadata_logreg": MetadataLogReg,
    "cnn25d": "rsna_aneurysm.models.cnn25d:CNN25D",
}


def _resolve(entry):
    if isinstance(entry, str):
        module_name, class_name = entry.split(":")
        try:
            module = importlib.import_module(module_name)
        except ImportError as e:
            raise ImportError(
                f"{module_name} の読み込みに失敗しました（{e}）。"
                "画像モデルには `uv sync --extra train` が必要です"
            ) from e
        return getattr(module, class_name)
    return entry


def build_model(model_cfg: dict, cfg=None):
    """cfg（Config 全体）を渡すと、from_config を持つモデルはそれで作る（データの場所などを渡すため）。"""
    model_type = model_cfg["type"]
    if model_type not in MODELS:
        raise ValueError(f"未知のモデル: {model_type}（候補: {list(MODELS)}）")
    cls = _resolve(MODELS[model_type])
    if cfg is not None and hasattr(cls, "from_config"):
        return cls.from_config(cfg)
    return cls(**model_cfg.get("params", {}))
