"""メタデータ（年齢・性別・モダリティ）だけで14ラベルを予測するベースライン。"""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LogisticRegression

AGE, SEX, MODALITY = "PatientAge", "PatientSex", "Modality"


def build_features(df: pd.DataFrame, modalities: list[str] | None = None) -> pd.DataFrame:
    feats = pd.DataFrame(index=df.index)
    if AGE in df:
        age = pd.to_numeric(df[AGE].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
        feats["age"] = age.fillna(age.median()) / 100.0
    if SEX in df:
        feats["sex_m"] = df[SEX].astype(str).str.upper().str.startswith("M").astype(int)
    if MODALITY in df:
        cats = modalities if modalities is not None else sorted(df[MODALITY].dropna().unique())
        for m in cats:
            feats[f"mod_{m}"] = (df[MODALITY] == m).astype(int)
    if feats.shape[1] == 0:
        feats["bias"] = 1.0
    return feats


class MetadataLogReg:
    def __init__(self, max_iter: int = 1000, C: float = 1.0):
        self.max_iter = max_iter
        self.C = C
        self.models: dict[str, LogisticRegression | float] = {}
        self.modalities: list[str] | None = None

    def fit(self, df: pd.DataFrame, labels: list[str]) -> MetadataLogReg:
        self.modalities = sorted(df[MODALITY].dropna().unique()) if MODALITY in df else None
        X = build_features(df, self.modalities)
        for label in labels:
            y = df[label]
            if y.nunique() < 2:
                self.models[label] = float(y.mean())  # 単一クラスなら定数予測
                continue
            m = LogisticRegression(max_iter=self.max_iter, C=self.C)
            self.models[label] = m.fit(X, y)
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        X = build_features(df, self.modalities)
        out = pd.DataFrame(index=df.index)
        for label, m in self.models.items():
            out[label] = m if isinstance(m, float) else m.predict_proba(X)[:, 1]
        return out
