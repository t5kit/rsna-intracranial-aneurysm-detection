"""localizer（動脈瘤のあるスライス）を、前処理と同じ並び順のスライス番号に直す。

train_localizers.csv は SOPInstanceUID（マルチフレームならフレーム番号 f も）で場所を示す。
前処理（dataio.volume.load_volume）と同じ list_frames → sort_frames で並べ、
その中で何番目か（slice_index）と全スライス数（n_frames）を記録する。
ヘッダーだけを読むので画素は読まない。全データが必要なので Kaggle の CPU Notebook で実行する:
  rsna-aneurysm localize-slices --exp configs/exp/exp003_....yaml --paths configs/paths/kaggle.yaml

出力: <processed_root>/localizer_slices.csv（スライス番号などの数字だけ。画像は含まない）
"""

from __future__ import annotations

import ast
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from rsna_aneurysm.config import Config
from rsna_aneurysm.dataio.tables import find_data_root
from rsna_aneurysm.dataio.volume import list_frames, sort_frames

FIELDS = [
    "SeriesInstanceUID",
    "SOPInstanceUID",
    "location",
    "frame",
    "x",
    "y",
    "slice_index",
    "n_frames",
    "status",
    "error",
]


def localizer_slices_path(cfg: Config) -> Path:
    return cfg.processed_root / "localizer_slices.csv"


def map_series(args: tuple[str, Path, list[dict]]) -> list[dict]:
    """1シリーズ分の localizer の行に slice_index と n_frames を付ける。"""
    uid, series_dir, rows = args
    out = [dict(r) for r in rows]
    try:
        frames, _ = list_frames(series_dir)
        if not frames:
            raise ValueError("読めるスライスがありません")
        frames = sort_frames(frames)
        pos = {(f.sop_uid, f.frame_index): i for i, f in enumerate(frames)}
        for r in out:
            frame = None if r["frame"] == "" else int(r["frame"])
            key = (r["SOPInstanceUID"], frame)
            if key not in pos and frame is None:  # 1フレームだけのマルチフレームなど
                key = (r["SOPInstanceUID"], 0)
            if key in pos:
                r.update(slice_index=pos[key], n_frames=len(frames), status="ok", error="")
            else:
                r.update(n_frames=len(frames), status="error", error="SOPInstanceUID が無い")
    except Exception as e:  # 1シリーズの失敗で全体を止めない
        for r in out:
            r.update(status="error", error=f"{type(e).__name__}: {e}"[:200])
    return out


def load_localizers(cfg: Config) -> pd.DataFrame:
    path = find_data_root(cfg) / cfg["competition"]["localizers_csv"]
    df = pd.read_csv(path)
    coords = df["coordinates"].map(ast.literal_eval)
    df["x"] = coords.map(lambda d: d.get("x"))
    df["y"] = coords.map(lambda d: d.get("y"))
    df["frame"] = coords.map(lambda d: "" if d.get("f") is None else int(d["f"]))
    return df.drop(columns=["coordinates"])


def run_localize_slices(cfg: Config, *, n_jobs: int = 1, limit: int | None = None) -> int:
    """対応表を作り、対応が取れなかった行の数を返す。"""
    series_root = find_data_root(cfg) / "series"
    if not series_root.is_dir():
        raise FileNotFoundError(f"series フォルダがありません: {series_root}")
    loc = load_localizers(cfg)
    groups = list(loc.groupby("SeriesInstanceUID", sort=False))
    if limit is not None:
        groups = groups[:limit]
    tasks = [
        (
            uid,
            series_root / uid,
            g.assign(slice_index="", n_frames="", status="", error="").to_dict("records"),
        )
        for uid, g in groups
    ]
    print(f"localizer {sum(len(t[2]) for t in tasks)} 行（{len(tasks)} シリーズ）")
    start = time.monotonic()
    rows: list[dict] = []
    if n_jobs > 1:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_jobs, mp_context=ctx) as ex:
            results = ex.map(map_series, tasks, chunksize=4)
            for i, r in enumerate(results, 1):
                rows.extend(r)
                if i % 200 == 0 or i == len(tasks):
                    print(
                        f"  {i}/{len(tasks)}（経過 {time.monotonic() - start:.0f}秒）", flush=True
                    )
    else:
        for t in tasks:
            rows.extend(map_series(t))
    out = pd.DataFrame(rows)[FIELDS]
    path = localizer_slices_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    ok = out[out["status"] == "ok"]
    n_err = int((out["status"] != "ok").sum())
    print(f"保存しました: {path}（対応あり {len(ok)} 行、失敗 {n_err} 行）")
    if len(ok):
        rel = ok["slice_index"].astype(float) / (ok["n_frames"].astype(float) - 1).clip(lower=1)
        print(f"  位置（0=先頭, 1=末尾）の分布: {rel.describe().round(3).to_dict()}")
    if n_err:
        print(out.loc[out["status"] != "ok", "error"].value_counts().head(10).to_string())
    return n_err
