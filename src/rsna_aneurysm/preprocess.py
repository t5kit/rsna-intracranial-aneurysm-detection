"""前処理：各シリーズの DICOM を (Z, S, S) の uint8 ボリュームにして npz で保存する。

保存先: <processed_root>/volumes_z{n_slices}_s{image_size}/<SeriesInstanceUID>.npz（キーは "vol"）
結果の一覧: 同じフォルダの index.csv（status=ok / error、元のスライス数、元の画像サイズ、エラー内容）

全データが必要なので、通常は Kaggle の CPU Notebook で実行する（GPU の時間を使わない）:
  rsna-aneurysm preprocess --exp configs/exp/exp001_cnn25d_baseline.yaml --paths configs/paths/kaggle.yaml
すでにある npz は飛ばすので、途中で止まっても同じコマンドで続きから再開できる。
"""

from __future__ import annotations

import csv
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from rsna_aneurysm.config import Config
from rsna_aneurysm.dataio.tables import find_data_root, load_train
from rsna_aneurysm.dataio.volume import load_volume

DEFAULT_N_SLICES = 64
DEFAULT_IMAGE_SIZE = 256
INDEX_FIELDS = [
    "SeriesInstanceUID",
    "status",
    "n_frames",
    "n_bad_files",
    "orig_h",
    "orig_w",
    "npz_bytes",
    "mean",
    "frac_zero",
    "seconds",
    "error",
]


def volume_params(cfg: Config) -> tuple[int, int]:
    vcfg = cfg.get("volume", {}) or {}
    return int(vcfg.get("n_slices", DEFAULT_N_SLICES)), int(
        vcfg.get("image_size", DEFAULT_IMAGE_SIZE)
    )


def volume_dir(cfg: Config) -> Path:
    n_slices, image_size = volume_params(cfg)
    return cfg.processed_root / f"volumes_z{n_slices}_s{image_size}"


def preprocess_one(args: tuple[str, Path, Path, int, int]) -> dict:
    uid, series_dir, out_path, n_slices, image_size = args
    start = time.monotonic()
    row = {k: "" for k in INDEX_FIELDS}
    row["SeriesInstanceUID"] = uid
    try:
        vol, info = load_volume(series_dir, n_slices=n_slices, image_size=image_size)
        tmp = out_path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, vol=vol)
        tmp.replace(out_path)  # 途中で止まっても壊れた npz が残らないように
        row.update(status="ok", **{k: str(v) for k, v in info.items()})
        # 中身の確認用の数字（画像そのものではなく、容量と明るさの要約だけ）
        row.update(
            npz_bytes=str(out_path.stat().st_size),
            mean=f"{vol.mean():.2f}",
            frac_zero=f"{(vol == 0).mean():.4f}",
        )
    except Exception as e:  # 1シリーズの失敗で全体を止めない
        row.update(status="error", error=f"{type(e).__name__}: {e}"[:300])
    row["seconds"] = f"{time.monotonic() - start:.2f}"
    return row


def run_preprocess(
    cfg: Config, *, limit: int | None = None, n_jobs: int = 1, overwrite: bool = False
) -> int:
    """前処理を実行し、失敗したシリーズの件数を返す。"""
    n_slices, image_size = volume_params(cfg)
    series_root = find_data_root(cfg) / "series"
    if not series_root.is_dir():
        raise FileNotFoundError(f"series フォルダがありません: {series_root}")
    out_dir = volume_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)

    uids = load_train(cfg)[cfg.id_column].tolist()
    if limit is not None:
        uids = uids[:limit]
    tasks = []
    for uid in uids:
        out_path = out_dir / f"{uid}.npz"
        if out_path.exists() and not overwrite:
            continue
        tasks.append((uid, series_root / uid, out_path, n_slices, image_size))
    print(
        f"対象 {len(uids)} シリーズ（処理 {len(tasks)}、既存のため飛ばす {len(uids) - len(tasks)}）"
    )
    print(f"保存先: {out_dir}（{n_slices}スライス × {image_size}px）")

    index_path = out_dir / "index.csv"
    new_file = not index_path.exists()
    n_err = 0
    start = time.monotonic()
    with index_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
        if new_file:
            writer.writeheader()
        if n_jobs > 1:
            # fork はスレッドのあるプロセスから使うと止まることがあるので spawn にする
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=n_jobs, mp_context=ctx) as ex:
                rows = ex.map(preprocess_one, tasks, chunksize=4)
                n_err = _write_rows(writer, f, rows, len(tasks), start)
        else:
            n_err = _write_rows(writer, f, map(preprocess_one, tasks), len(tasks), start)
    total = sum(p.stat().st_size for p in out_dir.glob("*.npz"))
    n_npz = len(list(out_dir.glob("*.npz")))
    print(f"完了：失敗 {n_err} 件（詳細は {index_path}）")
    print(
        f"npz の合計: {n_npz} 件、{total / 1e9:.2f} GB（1件平均 {total / max(n_npz, 1) / 1e6:.2f} MB）"
    )
    return n_err


def _write_rows(writer, f, rows, total: int, start: float) -> int:
    n_err = 0
    for i, row in enumerate(rows, 1):
        writer.writerow(row)
        n_err += row["status"] != "ok"
        if i % 100 == 0 or i == total:
            f.flush()
            print(f"  {i}/{total}（失敗 {n_err}、経過 {time.monotonic() - start:.0f}秒）")
    return n_err
