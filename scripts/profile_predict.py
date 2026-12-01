"""推論の工程ごとの時間を測る（Kaggle の上で実行する開発用。画像は出さず、時間と件数だけを出す）。

  python scripts/profile_predict.py <exp.yaml> <paths.yaml> <重み fold0.pt> [シリーズ数]

工程：ヘッダーの読み込み（list_frames）→ 並べ替え → 画素の読み込み（read_frames）→ リサイズ → 正規化 → モデル
"""

from __future__ import annotations

import sys
import time

import numpy as np

from rsna_aneurysm.config import load_config
from rsna_aneurysm.dataio.tables import find_data_root, load_train
from rsna_aneurysm.dataio.volume import (
    list_frames,
    normalize_uint8,
    read_frames,
    resize_slices,
    select_indices,
    sort_frames,
)
from rsna_aneurysm.models.cnn25d import CNN25D
from rsna_aneurysm.preprocess import volume_params


def main() -> None:
    exp, paths, ckpt = sys.argv[1:4]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 30
    cfg = load_config(exp, paths=paths)
    n_slices, size = volume_params(cfg)
    root = find_data_root(cfg) / "series"
    uids = load_train(cfg)[cfg.id_column].sample(n, random_state=0).tolist()
    model = CNN25D.load(ckpt)
    print(f"device {model.device}、{n} シリーズ", flush=True)

    stages = ["headers", "sort", "pixels", "resize", "normalize", "model"]
    times = {k: [] for k in stages}
    n_files = []
    for i, uid in enumerate(uids):
        t = [time.perf_counter()]
        frames, _ = list_frames(root / uid)
        t.append(time.perf_counter())
        frames = sort_frames(frames)
        t.append(time.perf_counter())
        chosen = [frames[j] for j in select_indices(len(frames), n_slices)]
        slices = read_frames(chosen)
        t.append(time.perf_counter())
        vol = resize_slices(slices, size)
        t.append(time.perf_counter())
        vol = normalize_uint8(vol)
        t.append(time.perf_counter())
        model.predict_volumes(vol[None])
        t.append(time.perf_counter())
        for k, a, b in zip(stages, t[:-1], t[1:], strict=True):
            times[k].append(b - a)
        n_files.append(len({f.path for f in frames}))
        if i == 0:
            print("（1件目はモデルの準備を含む）", flush=True)

    total = sum(np.sum(v[1:]) for v in times.values())
    print(f"ファイル数: 中央値 {int(np.median(n_files))}、最大 {max(n_files)}")
    for k in stages:
        v = np.array(times[k][1:])  # 1件目は除く
        print(
            f"  {k:<10} 平均 {v.mean():6.2f}秒  最大 {v.max():6.2f}秒  （{v.sum() / total:5.1%}）"
        )
    print(f"  1シリーズ平均 {total / (n - 1):.2f}秒")
    # ファイル数とヘッダーの時間の関係（1ファイルあたり）
    per_file = np.array(times["headers"][1:]) / np.array(n_files[1:])
    print(f"ヘッダー 1ファイルあたり 平均 {per_file.mean() * 1000:.1f}ms")


if __name__ == "__main__":
    main()
