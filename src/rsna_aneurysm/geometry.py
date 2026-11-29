"""シリーズごとに「患者の左右が、前処理済みボリュームのどの軸か」を調べる。

左右反転のデータ拡張で使う。患者座標（LPS）の x 軸（右→左）に一番近い軸を選ぶ:
- "w"：画像の横方向（行の向き ImageOrientationPatient[:3] の x 成分が最大。軸位断・冠状断）
- "h"：画像の縦方向（列の向き [3:] の x 成分が最大）
- "z"：スライスの並び方向（法線の x 成分が最大。矢状断）
向きが読めなければ ""（そのシリーズは反転しない）。

最初に読めた DICOM ファイルのヘッダーだけを読む。全データが必要なので Kaggle の CPU Notebook で実行する:
  rsna-aneurysm series-geometry --exp <yaml> --paths configs/paths/kaggle.yaml
出力: <processed_root>/series_geometry.csv（向きの数字だけ。画像は含まない）
"""

from __future__ import annotations

import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom

from rsna_aneurysm.config import Config
from rsna_aneurysm.dataio.tables import find_data_root, load_train
from rsna_aneurysm.dataio.volume import _float_array, _per_frame_geometry

FIELDS = ["SeriesInstanceUID", "lr_axis", "row_x", "col_x", "normal_x", "status", "error"]


def series_geometry_path(cfg: Config) -> Path:
    return cfg.processed_root / "series_geometry.csv"


def lr_axis_from_orientation(ori: np.ndarray | None) -> tuple[str, float, float, float]:
    """ImageOrientationPatient（6要素）から、左右に一番近い軸と各軸の x 成分を返す。"""
    if ori is None:
        return "", np.nan, np.nan, np.nan
    row, col = np.asarray(ori[:3], float), np.asarray(ori[3:], float)
    normal = np.cross(row, col)
    xs = {"w": abs(row[0]), "h": abs(col[0]), "z": abs(normal[0])}
    return max(xs, key=xs.get), float(row[0]), float(col[0]), float(normal[0])


def geometry_one(args: tuple[str, Path]) -> dict:
    uid, series_dir = args
    out = {k: "" for k in FIELDS}
    out["SeriesInstanceUID"] = uid
    try:
        files = sorted(p for p in Path(series_dir).iterdir() if p.suffix.lower() == ".dcm")
        ori = None
        for path in files:
            try:
                ds = pydicom.dcmread(path, stop_before_pixels=True)
            except Exception:
                continue
            ori = _float_array(getattr(ds, "ImageOrientationPatient", None), 6)
            if ori is None and int(getattr(ds, "NumberOfFrames", 1) or 1) > 1:
                ori = _per_frame_geometry(ds, 0)[1]
            break
        axis, rx, cx, nx = lr_axis_from_orientation(ori)
        out.update(lr_axis=axis, row_x=rx, col_x=cx, normal_x=nx)
        out.update(status="ok" if axis else "error", error="" if axis else "向きが読めない")
    except Exception as e:
        out.update(status="error", error=f"{type(e).__name__}: {e}"[:200])
    return out


def run_series_geometry(cfg: Config, *, n_jobs: int = 1, limit: int | None = None) -> int:
    series_root = find_data_root(cfg) / "series"
    if not series_root.is_dir():
        raise FileNotFoundError(f"series フォルダがありません: {series_root}")
    uids = load_train(cfg)[cfg.id_column].tolist()
    if limit is not None:
        uids = uids[:limit]
    tasks = [(uid, series_root / uid) for uid in uids]
    start = time.monotonic()
    if n_jobs > 1:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_jobs, mp_context=ctx) as ex:
            rows = list(ex.map(geometry_one, tasks, chunksize=16))
    else:
        rows = [geometry_one(t) for t in tasks]
    out = pd.DataFrame(rows)[FIELDS]
    path = series_geometry_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    n_err = int((out["status"] != "ok").sum())
    print(
        f"保存しました: {path}（{len(out)} シリーズ、失敗 {n_err}、{time.monotonic() - start:.0f}秒）"
    )
    print(f"  左右の軸の内訳: {out['lr_axis'].replace('', '不明').value_counts().to_dict()}")
    return n_err
