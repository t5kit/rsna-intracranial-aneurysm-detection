"""前処理：各シリーズの DICOM を (Z, S, S) の uint8 ボリュームにして npz で保存する。

保存先: <processed_root>/volumes_z{n_slices}_s{image_size}[_c{切り出し}]/<SeriesInstanceUID>.npz（キーは "vol"）
volume.crop: [上, 下, 左, 右]（割合）を設定すると、各スライスを切り出してからリサイズする（フォルダ名に入る）。
volume.crop_mode: head なら、シリーズごとに頭の外枠を見つけ、crop をその外枠に対する割合として使う
（フォルダ名に _head が入る。外枠は index.csv の head_* 列）。
volume.clean_slices: true なら、向きが多数派と違うスライスと位置が重なったスライスを除いてから選ぶ
（フォルダ名に _clean が入る。除いた枚数は index.csv の n_dropped 列）。
結果の一覧: 同じフォルダの index.csv（status=ok / error、元のスライス数、元の画像サイズ、エラー内容）

全データが必要なので、通常は Kaggle の CPU Notebook で実行する（GPU の時間を使わない）:
  rsna-aneurysm preprocess --exp configs/exp/exp001_cnn25d_baseline.yaml --paths configs/paths/kaggle.yaml
すでにある npz は飛ばすので、途中で止まっても同じコマンドで続きから再開できる。
"""

from __future__ import annotations

import csv
import multiprocessing
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from rsna_aneurysm.config import Config
from rsna_aneurysm.dataio.tables import find_data_root, load_train
from rsna_aneurysm.dataio.volume import CROP_MODES, Crop, load_volume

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
    "head_y0",
    "head_y1",
    "head_x0",
    "head_x1",
    "n_dropped",
]


def volume_params(cfg: Config) -> tuple[int, int]:
    vcfg = cfg.get("volume", {}) or {}
    return int(vcfg.get("n_slices", DEFAULT_N_SLICES)), int(
        vcfg.get("image_size", DEFAULT_IMAGE_SIZE)
    )


def volume_crop_mode(cfg: Config) -> str:
    """volume.crop_mode（image：画像に対する割合、head：頭の外枠に対する割合）。無ければ image。"""
    mode = str((cfg.get("volume", {}) or {}).get("crop_mode") or "image")
    if mode not in CROP_MODES:
        raise ValueError(f"volume.crop_mode は {CROP_MODES} のどれかにしてください: {mode}")
    return mode


def volume_clean(cfg: Config) -> bool:
    """volume.clean_slices（向きが多数派と違うスライス・重なったスライスを除く）。無ければ False。"""
    return bool((cfg.get("volume", {}) or {}).get("clean_slices", False))


def volume_crop(cfg: Config) -> Crop | None:
    """volume.crop（[上, 下, 左, 右] の割合）。無ければ None（切り出さない／head なら外枠そのもの）。

    crop_mode が head のときは外枠に対する割合なので、外枠の外へ広げる -0.5〜1.5 も使える。
    """
    crop = (cfg.get("volume", {}) or {}).get("crop")
    if crop is None:
        return None
    y0, y1, x0, x1 = (float(v) for v in crop)
    lo, hi = (-0.5, 1.5) if volume_crop_mode(cfg) == "head" else (0.0, 1.0)
    if not (lo <= y0 < y1 <= hi and lo <= x0 < x1 <= hi):
        raise ValueError(
            f"volume.crop は {lo} <= 上 < 下 <= {hi}、{lo} <= 左 < 右 <= {hi} にしてください: {crop}"
        )
    return (y0, y1, x0, x1)


def volume_dir(cfg: Config) -> Path:
    n_slices, image_size = volume_params(cfg)
    name = f"volumes_z{n_slices}_s{image_size}"
    crop = volume_crop(cfg)
    if volume_crop_mode(cfg) == "head":
        name += "_head"
    if volume_clean(cfg):
        name += "_clean"
    if crop is not None:
        name += "_c" + "-".join(f"{round(v * 100):d}" for v in crop)
    return cfg.processed_root / name


def preprocess_one(args: tuple) -> dict:
    uid, series_dir, out_path, n_slices, image_size, crop, crop_mode, clean = args
    start = time.monotonic()
    row = {k: "" for k in INDEX_FIELDS}
    row["SeriesInstanceUID"] = uid
    try:
        vol, info = load_volume(
            series_dir,
            n_slices=n_slices,
            image_size=image_size,
            crop=crop,
            crop_mode=crop_mode,
            clean=clean,
        )
        tmp = out_path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, vol=vol)
        tmp.replace(out_path)  # 途中で止まっても壊れた npz が残らないように
        info.pop(
            "lr_axis", None
        )  # 前処理の一覧の列は変えない（左右の軸は series_geometry.csv にある）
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


def parse_shard(text: str | None) -> tuple[int, int] | None:
    """「K/N」→ (K, N)。N 個に分けたうちの K 番目（0 から）。"""
    if not text:
        return None
    m = re.fullmatch(r"(\d+)/(\d+)", text.strip())
    if not m or int(m.group(2)) < 1 or int(m.group(1)) >= int(m.group(2)):
        raise ValueError(f"--shard は K/N（0 <= K < N）の形で指定してください: {text}")
    return int(m.group(1)), int(m.group(2))


def run_preprocess(
    cfg: Config,
    *,
    limit: int | None = None,
    n_jobs: int = 1,
    overwrite: bool = False,
    shard: tuple[int, int] | None = None,
) -> int:
    """前処理を実行し、失敗したシリーズの件数を返す。

    shard=(K, N) なら、シリーズを N 個に分けた K 番目だけを処理する（1つのジョブの出力の上限 20GB を超えるとき、
    複数のジョブに分けるため。どれも同じ名前のフォルダに書き、使うときにまとめる）。
    """
    n_slices, image_size = volume_params(cfg)
    crop = volume_crop(cfg)
    crop_mode = volume_crop_mode(cfg)
    clean = volume_clean(cfg)
    series_root = find_data_root(cfg) / "series"
    if not series_root.is_dir():
        raise FileNotFoundError(f"series フォルダがありません: {series_root}")
    out_dir = volume_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)

    uids = load_train(cfg)[cfg.id_column].tolist()
    if shard is not None:
        k, n = shard
        uids = uids[k::n]
    if limit is not None:
        uids = uids[:limit]
    tasks = []
    for uid in uids:
        out_path = out_dir / f"{uid}.npz"
        if out_path.exists() and not overwrite:
            continue
        tasks.append(
            (uid, series_root / uid, out_path, n_slices, image_size, crop, crop_mode, clean)
        )
    print(
        f"対象 {len(uids)} シリーズ（処理 {len(tasks)}、既存のため飛ばす {len(uids) - len(tasks)}）"
    )
    print(
        f"保存先: {out_dir}（{n_slices}スライス × {image_size}px、切り出し {crop}、{crop_mode}、clean={clean}）"
    )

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
