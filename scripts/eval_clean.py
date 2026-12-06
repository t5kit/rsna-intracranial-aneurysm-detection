"""スライスの掃除（volume.clean_slices）で予測が変わるかを、影響のあるシリーズだけで確かめる（Kaggle の上で実行する開発用）。

  python scripts/eval_clean.py <exp.yaml> <paths.yaml>

series_audit.csv で mixed_orientation / duplicate_position のシリーズを選び、そのシリーズを検証に使った fold の重みで
「そのまま」「掃除あり」の2通りに DICOM から予測する（TTA なし。OOF と同じ条件）。
結果は /kaggle/working/eval_clean.csv（予測はデータ由来なのでコミットしない）。
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pandas as pd

from rsna_aneurysm.config import load_config
from rsna_aneurysm.dataio.tables import find_data_root, load_train_with_folds
from rsna_aneurysm.dataio.volume import load_volume
from rsna_aneurysm.predict import load_models
from rsna_aneurysm.preprocess import volume_crop, volume_crop_mode, volume_params

TARGET_FLAGS = {"mixed_orientation", "duplicate_position"}


def find_files(name: str, skip: str) -> list[str]:
    hits = []
    for root, dirs, files in os.walk("/kaggle/input"):
        dirs[:] = sorted(d for d in dirs if d != skip)
        hits += [os.path.join(root, f) for f in files if f == name]
    return hits


def main() -> None:
    exp, paths = sys.argv[1:3]
    cfg = load_config(exp, paths=paths)
    data_root = find_data_root(cfg)
    skip = data_root.name  # コンペのデータの下は大きいので入らない
    audit = pd.read_csv(find_files("series_audit.csv", skip)[0], keep_default_na=False)
    flagged = audit[audit["flags"].map(lambda s: bool(TARGET_FLAGS & set(s.split("|"))))]
    folds = load_train_with_folds(cfg).set_index(cfg.id_column)["fold"]
    ckpts: dict[int, Path] = {}
    for root, dirs, files in os.walk("/kaggle/input"):
        dirs[:] = sorted(d for d in dirs if d != skip)
        if os.path.basename(root) == cfg.experiment_name:
            for f in files:
                if f.startswith("fold") and f.endswith(".pt"):
                    ckpts[int(f[4:-3])] = Path(root) / f
    print(f"対象 {len(flagged)} シリーズ、重み {sorted(ckpts)}", flush=True)
    n_slices, image_size = volume_params(cfg)
    crop, crop_mode = volume_crop(cfg), volume_crop_mode(cfg)
    models = {}
    rows = []
    start = time.monotonic()
    for uid, flags in zip(flagged["SeriesInstanceUID"], flagged["flags"], strict=True):
        fold = int(folds[uid])
        if fold not in models:
            models[fold] = load_models(cfg, [ckpts[fold]])[0]
        model = models[fold]
        for clean in (False, True):
            vol, info = load_volume(
                data_root / "series" / uid,
                n_slices=n_slices,
                image_size=image_size,
                n_workers=4,
                crop=crop,
                crop_mode=crop_mode,
                clean=clean,
            )
            probs = model.predict_volumes(vol[None])[0]
            row = {
                "SeriesInstanceUID": uid,
                "fold": fold,
                "clean": int(clean),
                "flags": flags,
                "n_frames": info["n_frames"],
                "n_dropped": info.get("n_dropped", 0),
            }
            row.update(dict(zip(model.labels, probs, strict=True)))
            rows.append(row)
        print(
            f"{len(rows) // 2}/{len(flagged)} fold {fold} 除いた {info['n_dropped']} 枚"
            f"（{time.monotonic() - start:.0f}秒）",
            flush=True,
        )
    pd.DataFrame(rows).to_csv("/kaggle/working/eval_clean.csv", index=False)
    print("保存: /kaggle/working/eval_clean.csv")


if __name__ == "__main__":
    main()
