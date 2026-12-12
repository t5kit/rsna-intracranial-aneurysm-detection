"""拡大・縮小の TTA が効くかを、ある fold の検証データで確かめる（Kaggle の上で実行する開発用）。

  python scripts/eval_tta_zoom.py <exp.yaml> <paths.yaml> <重み foldK.pt> <出力 csv> [fold] [倍率,...]

前処理済みのボリューム（npz）と series_geometry.csv（左右の軸）を使う。倍率ごとに、画像の面内を
拡大（1 より大きい：真ん中を切り出して広げる）・縮小（1 より小さい：縮めて周りを 0 で埋める）してから、
今の提出と同じ「そのまま ＋ 左右反転」の平均で予測する。倍率 1.0 が今の提出と同じ予測。

出力の csv は 1 行 1 シリーズ × 倍率（列：scale, SeriesInstanceUID, ラベル...）。
組み合わせ（どの倍率を平均するか、モデルどうしの平均）のスコアは手元で計算する。
予測はデータ由来なのでコミットしない。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from rsna_aneurysm.config import load_config
from rsna_aneurysm.dataio.tables import load_train_with_folds
from rsna_aneurysm.evaluation import score
from rsna_aneurysm.geometry import series_geometry_path
from rsna_aneurysm.models.cnn25d import CNN25D
from rsna_aneurysm.preprocess import volume_dir


def zoom(vols: np.ndarray, s: float) -> np.ndarray:
    """(B, Z, H, W) の uint8 を面内で s 倍にする（大きさは同じまま）。"""
    if s == 1.0:
        return vols
    b, z, h, w = vols.shape
    x = torch.from_numpy(vols).float()
    if s > 1:
        ch, cw = round(h / s), round(w / s)
        y0, x0 = (h - ch) // 2, (w - cw) // 2
        x = x[..., y0 : y0 + ch, x0 : x0 + cw]
        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
    else:
        nh, nw = round(h * s), round(w * s)
        small = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)
        x = torch.zeros(b, z, h, w)
        y0, x0 = (h - nh) // 2, (w - nw) // 2
        x[..., y0 : y0 + nh, x0 : x0 + nw] = small
    return x.round().clamp(0, 255).to(torch.uint8).numpy()


def main() -> None:
    exp, paths, ckpt, out_csv = sys.argv[1:5]
    fold = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    scales = [float(v) for v in sys.argv[6].split(",")] if len(sys.argv) > 6 else [1.0, 0.9, 1.1]
    cfg = load_config(exp, paths=paths)
    df = load_train_with_folds(cfg)
    va = df[df["fold"] == fold].reset_index(drop=True)
    geo = pd.read_csv(series_geometry_path(cfg), keep_default_na=False)
    axis_of = dict(zip(geo["SeriesInstanceUID"], geo["lr_axis"], strict=True))
    uids = va[cfg.id_column].tolist()
    axes = [axis_of.get(u, "") for u in uids]
    vdir = volume_dir(cfg)
    model = CNN25D.load(ckpt)
    labels = model.labels
    print(
        f"{ckpt}: device {model.device}、fold {fold}、{len(va)} シリーズ、倍率 {scales}", flush=True
    )

    preds = {s: np.tile(model.prior, (len(va), 1)) for s in scales}
    n_missing = 0
    start = time.monotonic()
    step = 16
    for b in range(0, len(va), step):
        idx = list(range(b, min(b + step, len(va))))
        have = [i for i in idx if (vdir / f"{uids[i]}.npz").exists()]
        n_missing += len(idx) - len(have)
        if not have:
            continue
        vols = np.stack([np.load(vdir / f"{uids[i]}.npz")["vol"] for i in have])
        for s in scales:
            preds[s][have] = model.predict_volumes(zoom(vols, s), lr_axes=[axes[i] for i in have])
        done = idx[-1] + 1
        if done % 160 < step or done == len(va):
            el = time.monotonic() - start
            print(
                f"  {done}/{len(va)}（{el:.0f}秒、残り約 {el / done * (len(va) - done):.0f}秒）",
                flush=True,
            )
    if n_missing:
        print(f"ボリュームが無いシリーズ（陽性率で埋めた）: {n_missing} 件")
    if model.n_fp32_retries:
        print(f"半精度で NaN になり単精度で計算し直したバッチ: {model.n_fp32_retries}")

    y = va[labels]
    frames = []
    for s in scales:
        pdf = pd.DataFrame(preds[s], columns=labels)
        print(f"倍率 {s:<4} スコア {score(y, pdf, cfg):.5f}", flush=True)
        frames.append(pdf.assign(scale=s, **{cfg.id_column: uids}))
    if len(scales) > 1:
        avg = pd.DataFrame(np.mean([preds[s] for s in scales], axis=0), columns=labels)
        print(f"全部の倍率の平均 スコア {score(y, avg, cfg):.5f}", flush=True)
    out = Path(out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames)[["scale", cfg.id_column, *labels]].to_csv(out, index=False)
    print(f"書き出しました: {out}（{time.monotonic() - start:.0f}秒）")


if __name__ == "__main__":
    main()
