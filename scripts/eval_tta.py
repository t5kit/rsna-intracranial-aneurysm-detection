"""左右反転の TTA が効くかを、ある fold の検証データで確かめる（Kaggle の上で実行する開発用。スコアだけを出す）。

  python scripts/eval_tta.py <exp.yaml> <paths.yaml> <重み foldK.pt> [fold] [シリーズ数]

前処理済みのボリューム（npz）と series_geometry.csv（左右の軸）を使う。
「そのまま」「反転だけ」「平均（TTA）」の3通りのスコアとラベルごとの AUC を出し、
CNN25D.predict_volumes(..., lr_axes=...) の結果が、ここで組み立てた平均と同じかも確かめる。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from rsna_aneurysm.config import load_config
from rsna_aneurysm.dataio.tables import load_train_with_folds
from rsna_aneurysm.evaluation import per_label_auc, score
from rsna_aneurysm.geometry import series_geometry_path
from rsna_aneurysm.models.cnn25d import CNN25D, FLIP_DIM, lr_swap_index
from rsna_aneurysm.preprocess import volume_dir


def main() -> None:
    exp, paths, ckpt = sys.argv[1:4]
    fold = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    limit = int(sys.argv[5]) if len(sys.argv) > 5 else None
    cfg = load_config(exp, paths=paths)
    df = load_train_with_folds(cfg)
    va = df[df["fold"] == fold].reset_index(drop=True)
    if limit is not None:
        va = va.iloc[:limit]
    geo = pd.read_csv(series_geometry_path(cfg), keep_default_na=False)
    axis_of = dict(zip(geo["SeriesInstanceUID"], geo["lr_axis"], strict=True))
    axes = [axis_of.get(u, "") for u in va[cfg.id_column]]
    vdir = volume_dir(cfg)
    model = CNN25D.load(ckpt)
    labels = model.labels
    swap = lr_swap_index(labels)
    print(f"device {model.device}、fold {fold}、{len(va)} シリーズ、ボリューム {vdir}", flush=True)
    print(f"左右の軸: {pd.Series(axes).replace('', '不明').value_counts().to_dict()}", flush=True)

    plain = np.tile(model.prior, (len(va), 1))
    flipped = plain.copy()  # 反転だけの予測（軸が不明・ボリュームが無いものはそのまま）
    n_missing, checked = 0, False
    start = time.monotonic()
    step = 16
    for s in range(0, len(va), step):
        idx = list(range(s, min(s + step, len(va))))
        have = [i for i in idx if (vdir / f"{va.at[i, cfg.id_column]}.npz").exists()]
        n_missing += len(idx) - len(have)
        if not have:
            continue
        vols = np.stack([np.load(vdir / f"{va.at[i, cfg.id_column]}.npz")["vol"] for i in have])
        p = model.predict_volumes(vols)
        f = p.copy()
        for axis, dim in FLIP_DIM.items():
            j = [k for k, i in enumerate(have) if axes[i] == axis]
            if j:
                vf = np.ascontiguousarray(np.flip(vols[j], dim + 1))
                f[j] = model.predict_volumes(vf)[:, swap]
        plain[have], flipped[have] = p, f
        if not checked:  # 1回目だけ、モデルの TTA と同じ結果か確かめる
            api = model.predict_volumes(vols, lr_axes=[axes[i] for i in have])
            diff = float(np.abs(api - (p + f) / 2).max())
            print(f"predict_volumes(lr_axes=...) との差の最大: {diff:.2e}", flush=True)
            checked = True
        done = idx[-1] + 1
        if done % 160 < step or done == len(va):
            el = time.monotonic() - start
            print(
                f"  {done}/{len(va)}（{el:.0f}秒、残り約 {el / done * (len(va) - done):.0f}秒）",
                flush=True,
            )
    if n_missing:
        print(f"ボリュームが無いシリーズ（陽性率で埋めた）: {n_missing} 件")

    y = va[labels]
    preds = {
        "そのまま": plain,
        "反転だけ": flipped,
        "平均（TTA）": (plain + flipped) / 2,
    }
    results = {}
    for name, pr in preds.items():
        pdf = pd.DataFrame(pr, columns=labels)
        results[name] = {"score": score(y, pdf, cfg), "label_aucs": per_label_auc(y, pdf, labels)}
        print(f"{name:<8} スコア {results[name]['score']:.5f}")
    base, tta = results["そのまま"]["label_aucs"], results["平均（TTA）"]["label_aucs"]
    print("ラベルごとの AUC（そのまま → TTA）")
    for k in labels:
        print(f"  {k:<45} {base[k]:.3f} -> {tta[k]:.3f}  {tta[k] - base[k]:+.3f}")
    out = Path("outputs") / "eval_tta.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"fold": fold, "n": len(va), "results": results}, ensure_ascii=False, indent=1)
    )
    print(f"書き出しました: {out}（{time.monotonic() - start:.0f}秒）")


if __name__ == "__main__":
    main()
