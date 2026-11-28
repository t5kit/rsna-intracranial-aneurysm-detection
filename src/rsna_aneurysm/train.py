"""CVで学習・評価し、OOF予測を保存して結果を記録する。

設定の train.folds で回す fold を選べる（例: [0]）。省略すると全 fold。
一部の fold だけのときは、CV スコアもその fold の行だけで計算する。
モデルの fit が valid を受け取れるなら、その fold の検証データを渡す（エポックごとの記録用）。
"""

from __future__ import annotations

import inspect
import json
import time
from typing import Any

import pandas as pd

from rsna_aneurysm.config import Config
from rsna_aneurysm.dataio.tables import load_train_with_folds
from rsna_aneurysm.evaluation import per_label_auc, score
from rsna_aneurysm.models import build_model
from rsna_aneurysm.tracking import log_result


def folds_to_run(cfg: Config, available: list[int]) -> list[int]:
    requested = (cfg.get("train", {}) or {}).get("folds")
    if requested is None:
        return available
    unknown = sorted(set(requested) - set(available))
    if unknown:
        raise ValueError(f"存在しない fold が指定されています: {unknown}（候補: {available}）")
    return sorted(set(requested))


def run_cv(cfg: Config, *, log: bool = True) -> dict[str, Any]:
    start = time.monotonic()
    labels = cfg.all_labels
    df = load_train_with_folds(cfg)
    folds = folds_to_run(cfg, sorted(int(f) for f in df["fold"].unique()))
    out_dir = cfg.output_root / cfg.experiment_name
    out_dir.mkdir(parents=True, exist_ok=True)

    oof = pd.DataFrame(0.0, index=df.index, columns=labels)
    fold_scores: list[float] = []
    history: dict[str, list] = {}
    for fold in folds:
        tr, va = df["fold"] != fold, df["fold"] == fold
        model = build_model(cfg["model"], cfg)
        if "valid" in inspect.signature(model.fit).parameters:
            model.fit(
                df[tr],
                labels,
                valid=df[va],
                score_fn=lambda yt, yp: score(yt, yp, cfg),
            )
        else:
            model.fit(df[tr], labels)
        if getattr(model, "history", None):
            history[str(fold)] = model.history
        if hasattr(model, "save"):
            model.save(out_dir / f"fold{fold}.pt")
        oof.loc[va, labels] = model.predict(df[va])[labels].to_numpy()
        fold_scores.append(score(df.loc[va, labels], oof.loc[va, labels], cfg))
        print(f"fold {fold}: {fold_scores[-1]:.5f}")

    used = df["fold"].isin(folds)
    cv = score(df.loc[used, labels], oof.loc[used, labels], cfg)
    aucs = per_label_auc(df.loc[used, labels], oof.loc[used, labels], labels)
    print(
        f"CV: {cv:.5f}" + ("" if len(folds) == df["fold"].nunique() else f"（fold {folds} のみ）")
    )

    oof = oof.loc[used]
    oof.insert(0, cfg.id_column, df.loc[used, cfg.id_column].to_numpy())
    oof.insert(1, "fold", df.loc[used, "fold"].to_numpy())
    oof.to_csv(out_dir / "oof.csv", index=False)

    result = {
        "experiment": cfg.experiment_name,
        "cv_score": cv,
        "fold_scores": [float(s) for s in fold_scores],
        "label_aucs": aucs,
        "runtime_sec": time.monotonic() - start,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps({**result, "folds": folds, "history": history}, ensure_ascii=False, indent=2)
    )
    if log:
        partial = len(folds) != df["fold"].nunique()
        log_result(
            **result,
            config={k: cfg.raw.get(k) for k in ("experiment", "model", "volume", "train")},
            notes=f"fold {folds} のみ" if partial else "",
        )
    return result
