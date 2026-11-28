"""モデル。model.type で選ぶ。"""

from rsna_aneurysm.models.metadata import MetadataLogReg

MODELS = {
    "metadata_logreg": MetadataLogReg,
}


def build_model(model_cfg: dict):
    model_type = model_cfg["type"]
    if model_type not in MODELS:
        raise ValueError(f"未知のモデル: {model_type}（候補: {list(MODELS)}）")
    return MODELS[model_type](**model_cfg.get("params", {}))
