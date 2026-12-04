"""シリーズの中に「他と違うスライス」が混ざっていないかを、DICOM のヘッダーだけで調べる（画素は読まない）。

上位解法の指摘（docs/top_solutions/）：
- 1位：品質不良の約60シリーズを除外。シリーズ内で多数派の Rows×Cols / PixelSpacing のスライスだけ残し、外れたスライス間隔も除去
- 7位：完全に空の画像など重度の不良10件を除外
- 15位：axial / coronal / sagittal が混在し、方向余弦が誤っている volume もある

全データが必要なので Kaggle の CPU Notebook で実行する:
  python -m rsna_aneurysm.audit --exp <yaml> --paths configs/paths/kaggle.yaml [--n-jobs 4] [--limit N]
出力: <processed_root>/series_audit.csv（シリーズごとの件数・割合・間隔の数字だけ。画像は含まない）
"""

from __future__ import annotations

import argparse
import multiprocessing
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom

from rsna_aneurysm.config import load_config
from rsna_aneurysm.dataio.tables import find_data_root, load_train
from rsna_aneurysm.dataio.volume import _float_array, _per_frame_geometry

FIELDS = [
    "SeriesInstanceUID",
    "n_files",
    "n_read_errors",
    "n_frames",
    "n_multiframe_files",
    "modality_tag",
    "n_shapes",
    "major_shape_frac",
    "n_pixel_spacings",
    "n_orientations",
    "major_orientation_frac",
    "n_no_position",
    "n_no_orientation",
    "n_localizer",
    "slice_gap_median",
    "slice_gap_max_ratio",
    "n_big_gaps",
    "n_duplicate_positions",
    "extent_mm",
    "flags",
]


def _ori_key(ori: np.ndarray | None) -> str:
    """向きをまとめる鍵（法線の向きを 0.1 刻みで丸める。符号の違いは同じ面とみなす）。"""
    if ori is None:
        return ""
    normal = np.cross(ori[:3], ori[3:])
    if np.linalg.norm(normal) == 0:
        return ""
    normal = normal / np.linalg.norm(normal)
    if normal[np.argmax(np.abs(normal))] < 0:
        normal = -normal
    return ",".join(f"{v:.1f}" for v in normal + 0.0)


def file_records(path: Path) -> tuple[list[dict], str | None]:
    """1ファイルのヘッダーから、フレームごとの記録を作る（画素は読まない）。"""
    try:
        ds = pydicom.dcmread(path, stop_before_pixels=True)
    except Exception as e:
        return [], f"{path.name}: {type(e).__name__}"
    n = int(getattr(ds, "NumberOfFrames", 1) or 1)
    shape = f"{getattr(ds, 'Rows', '')}x{getattr(ds, 'Columns', '')}"
    ps = _float_array(getattr(ds, "PixelSpacing", None), 2)
    spacing = "" if ps is None else f"{ps[0]:.3f},{ps[1]:.3f}"
    image_type = "\\".join(str(v) for v in (getattr(ds, "ImageType", None) or []))
    base = {
        "shape": shape,
        "spacing": spacing,
        "localizer": "LOCALIZER" in image_type.upper(),
        "modality": str(getattr(ds, "Modality", "")),
        "multiframe": n > 1,
    }
    if n == 1:
        pos = _float_array(getattr(ds, "ImagePositionPatient", None), 3)
        ori = _float_array(getattr(ds, "ImageOrientationPatient", None), 6)
        return [{**base, "pos": pos, "ori": ori}], None
    top_ori = _float_array(getattr(ds, "ImageOrientationPatient", None), 6)
    out = []
    for i in range(n):
        pos, ori = _per_frame_geometry(ds, i)
        out.append({**base, "pos": pos, "ori": ori if ori is not None else top_ori})
    return out, None


def summarize(uid: str, records: list[dict], n_files: int, n_errors: int) -> dict:
    """フレームの記録から、シリーズの数字と、気になる点（flags）を出す。"""
    out: dict = {k: "" for k in FIELDS}
    out.update(SeriesInstanceUID=uid, n_files=n_files, n_read_errors=n_errors)
    out["n_frames"] = len(records)
    flags = []
    if n_errors:
        flags.append("read_error")
    if not records:
        out["flags"] = "|".join(flags + ["no_frames"])
        return out
    out["n_multiframe_files"] = sum(1 for r in records if r["multiframe"])
    out["modality_tag"] = Counter(r["modality"] for r in records).most_common(1)[0][0]
    shapes = Counter(r["shape"] for r in records)
    out["n_shapes"] = len(shapes)
    out["major_shape_frac"] = round(shapes.most_common(1)[0][1] / len(records), 4)
    out["n_pixel_spacings"] = len({r["spacing"] for r in records if r["spacing"]})
    oris = Counter(_ori_key(r["ori"]) for r in records if r["ori"] is not None)
    out["n_orientations"] = len(oris)
    out["n_no_position"] = sum(1 for r in records if r["pos"] is None)
    out["n_no_orientation"] = sum(1 for r in records if r["ori"] is None)
    out["n_localizer"] = sum(1 for r in records if r["localizer"])
    if len(shapes) > 1:
        flags.append("mixed_shape")
    if out["n_pixel_spacings"] > 1:
        flags.append("mixed_pixel_spacing")
    if len(oris) > 1:
        flags.append("mixed_orientation")
    if out["n_localizer"]:
        flags.append("localizer")
    if out["n_no_position"] or out["n_no_orientation"]:
        flags.append("missing_geometry")
    if len(records) < 16:
        flags.append("few_frames")
    if oris:
        major, n_major = oris.most_common(1)[0]
        out["major_orientation_frac"] = round(n_major / len(records), 4)
        # 多数派の向きのフレームだけで、法線方向の位置の間隔を調べる
        frames = [r for r in records if r["ori"] is not None and _ori_key(r["ori"]) == major]
        ori = frames[0]["ori"]
        normal = np.cross(ori[:3], ori[3:])
        pos = np.array(
            sorted(float(np.dot(r["pos"], normal)) for r in frames if r["pos"] is not None)
        )
        if len(pos) >= 3:
            gaps = np.diff(pos)
            dup = int((gaps < 1e-3).sum())
            real = gaps[gaps >= 1e-3]
            out["n_duplicate_positions"] = dup
            out["extent_mm"] = round(float(pos[-1] - pos[0]), 2)
            if dup:
                flags.append("duplicate_position")
            if len(real):
                med = float(np.median(real))
                out["slice_gap_median"] = round(med, 4)
                out["slice_gap_max_ratio"] = round(float(real.max() / med), 3)
                out["n_big_gaps"] = int((real > 1.5 * med).sum())
                if out["n_big_gaps"]:
                    flags.append("irregular_gap")
    out["flags"] = "|".join(flags)
    return out


def audit_one(args: tuple[str, Path]) -> dict:
    uid, series_dir = args
    try:
        files = sorted(p for p in Path(series_dir).iterdir() if p.suffix.lower() == ".dcm")
        records, n_err = [], 0
        for path in files:
            got, err = file_records(path)
            records += got
            n_err += err is not None
        return summarize(uid, records, len(files), n_err)
    except Exception as e:
        out = {k: "" for k in FIELDS}
        out.update(SeriesInstanceUID=uid, flags=f"error:{type(e).__name__}")
        return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exp", required=True)
    ap.add_argument("--paths", default=None)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.exp, paths=args.paths)
    series_root = find_data_root(cfg) / "series"
    uids = load_train(cfg)[cfg.id_column].tolist()
    if args.limit is not None:
        uids = uids[: args.limit]
    tasks = [(uid, series_root / uid) for uid in uids]
    start = time.monotonic()
    rows = []
    if args.n_jobs > 1:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.n_jobs, mp_context=ctx) as ex:
            for i, row in enumerate(ex.map(audit_one, tasks, chunksize=8), 1):
                rows.append(row)
                if i % 500 == 0:
                    print(f"  {i}/{len(tasks)}（{time.monotonic() - start:.0f}秒）", flush=True)
    else:
        rows = [audit_one(t) for t in tasks]
    out = pd.DataFrame(rows)[FIELDS]
    path = cfg.processed_root / "series_audit.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"保存しました: {path}（{len(out)} シリーズ、{time.monotonic() - start:.0f}秒）")
    flags = Counter(f for fs in out["flags"].fillna("") for f in str(fs).split("|") if f)
    print(f"気になる点があるシリーズ: {int((out['flags'].fillna('') != '').sum())} 件")
    for k, v in flags.most_common():
        print(f"  {k}: {v} 件")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
