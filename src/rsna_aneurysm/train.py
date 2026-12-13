"""CVで学習・評価し、OOF予測を保存して結果を記録する。

設定の train.folds で回す fold を選べる（例: [0]）。省略すると全 fold。
一部の fold だけのときは、CV スコアもその fold の行だけで計算する。
モデルの fit が valid を受け取れるなら、その fold の検証データを渡す（エポックごとの記録用）。
"""

from __future__ import annotations

import inspect
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd

from rsna_aneurysm.config import Config
from rsna_aneurysm.dataio.tables import load_train_with_folds
from rsna_aneurysm.evaluation import per_label_auc, score
from rsna_aneurysm.models import build_model
from rsna_aneurysm.tracking import log_result


def folds_to_run(cfg: Config, available: list[int], override: list[int] | None = None) -> list[int]:
    requested = override if override is not None else (cfg.get("train", {}) or {}).get("folds")
    if requested is None:
        return available
    unknown = sorted(set(requested) - set(available))
    if unknown:
        raise ValueError(f"存在しない fold が指定されています: {unknown}（候補: {available}）")
    return sorted(set(requested))


def _save_oof(df, oof, cfg: Config, labels: list[str], folds: list[int], path) -> None:
    used = df["fold"].isin(folds)
    out = oof.loc[used].copy()
    out.insert(0, cfg.id_column, df.loc[used, cfg.id_column].to_numpy())
    out.insert(1, "fold", df.loc[used, "fold"].to_numpy())
    out.to_csv(path, index=False)


def fold_specific(model: Any, fold: int, output_root: str | Path | None = None) -> Any:
    """モデルの init_encoder_from の {fold} と {output_root} を置き換える（2段階の学習のため）。

    {fold} は学習する fold の番号、{output_root} は設定の paths.output_root（学習の成果物の場所）。
    1段目の重みを outputs/<1段目の実験名>/fold{fold}.pt と書けば、手元でも Kaggle でもそのまま動く。
    """
    path = str(getattr(model, "init_encoder_from", "") or "")
    if path:
        path = path.replace("{fold}", str(fold))
        if output_root is not None:
            path = path.replace("{output_root}", str(output_root))
        model.init_encoder_from = path
    return model


def run_cv(cfg: Config, *, log: bool = True, folds: list[int] | None = None) -> dict[str, Any]:
    """folds を渡すと、設定の train.folds より優先する。"""
    start = time.monotonic()
    labels = cfg.all_labels
    df = load_train_with_folds(cfg)
    folds = folds_to_run(cfg, sorted(int(f) for f in df["fold"].unique()), folds)
    out_dir = cfg.output_root / cfg.experiment_name
    out_dir.mkdir(parents=True, exist_ok=True)

    oof = pd.DataFrame(0.0, index=df.index, columns=labels)
    fold_scores: list[float] = []
    history: dict[str, list] = {}
    for fold in folds:
        tr, va = df["fold"] != fold, df["fold"] == fold
        model = fold_specific(build_model(cfg["model"], cfg), fold, cfg.output_root)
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
        print(f"fold {fold}: {fold_scores[-1]:.5f}", flush=True)
        # 途中で止まっても終わった fold の結果が残るように、fold ごとに書き出す
        done = folds[: len(fold_scores)]
        _save_oof(df, oof, cfg, labels, done, out_dir / "oof.csv")
        # fold ごとのファイルも残す（fold を別々のプロセスで回すと oof.csv は後の fold で上書きされるため）
        _save_oof(df, oof, cfg, labels, [fold], out_dir / f"oof_fold{fold}.csv")
        (out_dir / "progress.json").write_text(
            json.dumps(
                {"folds_done": done, "fold_scores": fold_scores, "history": history},
                ensure_ascii=False,
                indent=2,
            )
        )

    used = df["fold"].isin(folds)
    cv = score(df.loc[used, labels], oof.loc[used, labels], cfg)
    aucs = per_label_auc(df.loc[used, labels], oof.loc[used, labels], labels)
    print(
        f"CV: {cv:.5f}" + ("" if len(folds) == df["fold"].nunique() else f"（fold {folds} のみ）")
    )

    _save_oof(df, oof, cfg, labels, folds, out_dir / "oof.csv")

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


def merge_oof(cfg: Config, paths: list, *, log: bool = True, notes: str = "") -> dict[str, Any]:
    """別々のジョブで回した fold の oof.csv をまとめ、正解と突き合わせて CV を出す。

    同じ fold が複数のファイルにあれば、後に渡したファイルのものを使う。
    """
    labels = cfg.all_labels
    df = load_train_with_folds(cfg)
    parts = [pd.read_csv(p) for p in paths]
    merged = pd.concat(parts, ignore_index=True)
    merged = merged.drop_duplicates(subset=[cfg.id_column], keep="last")
    folds_in_file = merged.groupby(cfg.id_column)["fold"].first()
    truth = df.set_index(cfg.id_column)
    unknown = set(merged[cfg.id_column]) - set(truth.index)
    if unknown:
        raise ValueError(f"train.csv に無いシリーズが OOF にあります: {len(unknown)} 件")
    mismatch = (truth.loc[folds_in_file.index, "fold"] != folds_in_file).sum()
    if mismatch:
        raise ValueError(f"OOF の fold が folds.csv と違うシリーズがあります: {mismatch} 件")
    folds = sorted(int(f) for f in merged["fold"].unique())
    expected = truth.index[truth["fold"].isin(folds)]
    missing = set(expected) - set(merged[cfg.id_column])
    if missing:
        raise ValueError(f"fold {folds} のうち OOF に無いシリーズがあります: {len(missing)} 件")

    pred = merged.set_index(cfg.id_column).loc[expected, labels]
    y = truth.loc[expected, labels]
    fold_of = truth.loc[expected, "fold"]
    fold_scores = [float(score(y[fold_of == f], pred[fold_of == f], cfg)) for f in folds]
    cv = float(score(y, pred, cfg))
    aucs = per_label_auc(y, pred, labels)
    print("  ".join(f"fold {f}: {s:.5f}" for f, s in zip(folds, fold_scores, strict=True)))
    print(f"CV: {cv:.5f}（fold {folds}、{len(expected)} シリーズ）")
    result = {
        "experiment": cfg.experiment_name,
        "cv_score": cv,
        "fold_scores": fold_scores,
        "label_aucs": aucs,
        "runtime_sec": None,
    }
    if log:
        partial = len(folds) != df["fold"].nunique()
        note = f"merge-oof（{len(paths)} ファイル）" + (f"、fold {folds} のみ" if partial else "")
        log_result(
            **result,
            config={k: cfg.raw.get(k) for k in ("experiment", "model", "volume", "train")},
            notes=note + (f"。{notes}" if notes else ""),
        )
    return result
