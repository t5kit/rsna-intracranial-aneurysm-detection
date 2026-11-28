"""各シリーズの DICOM タグ（IDだけ）を CSV に書き出す。

- 各シリーズのフォルダから DICOM を1枚だけ、stop_before_pixels=True で読む（画像の中身は読まない）
- 読むタグは SeriesInstanceUID / StudyInstanceUID / PatientID だけ
- 1枚目が読めなければ、同じフォルダの次のファイルを試す（最大3枚）

全データが必要なので、通常は Kaggle 上で実行する:
  python -m rsna_aneurysm.dataio.dicom_tags --series-root <data_root>/series --out series_tags.csv

実行済みの結果（2026-11）: 4,348 シリーズ、読み取りエラー 0。
PatientID と StudyInstanceUID はすべてのシリーズで別々の値だった（匿名化でシリーズごとに振り直し）。
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pydicom

TAGS = ["SeriesInstanceUID", "StudyInstanceUID", "PatientID"]
FIELDS = ["series_dir", *TAGS, "n_files", "error"]
MAX_TRIES = 3


def read_series_tags(series_dir: Path) -> dict[str, str]:
    files = sorted(p for p in series_dir.iterdir() if p.suffix.lower() == ".dcm")
    row = {"series_dir": series_dir.name, "n_files": str(len(files)), "error": ""}
    row.update({t: "" for t in TAGS})
    if not files:
        row["error"] = "no_dcm"
        return row
    last_err = ""
    for path in files[:MAX_TRIES]:
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=TAGS)
        except Exception as e:  # 壊れたファイルは次を試す
            last_err = f"{type(e).__name__}: {e}"[:200]
            continue
        for t in TAGS:
            row[t] = str(getattr(ds, t, "") or "")
        return row
    row["error"] = last_err
    return row


def extract(series_root: Path, out_path: Path) -> int:
    """series_root の各サブフォルダを1シリーズとして読み、読めなかった件数を返す。"""
    series_dirs = sorted(p for p in series_root.iterdir() if p.is_dir())
    print(f"シリーズ数: {len(series_dirs)}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_err = 0
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for i, d in enumerate(series_dirs, 1):
            row = read_series_tags(d)
            n_err += bool(row["error"])
            writer.writerow(row)
            if i % 500 == 0:
                print(f"  {i}/{len(series_dirs)}")
    print(f"作成しました: {out_path}（読めなかったシリーズ: {n_err}）")
    return n_err


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--series-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("series_tags.csv"))
    args = parser.parse_args(argv)
    if not args.series_root.is_dir():
        print(f"フォルダがありません: {args.series_root}")
        return 1
    extract(args.series_root, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
