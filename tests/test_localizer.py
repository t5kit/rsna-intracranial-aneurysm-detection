"""localizer をスライス番号に直す処理を偽の DICOM で確かめる（実データは使わない）。"""

import numpy as np
import pandas as pd
import pydicom
import yaml
from conftest import REPO_ROOT
from dicom_fakes import write_multiframe, write_series

from rsna_aneurysm.cli import main


def _sop(path):
    return str(pydicom.dcmread(path, stop_before_pixels=True).SOPInstanceUID)


def test_localize_slices_matches_sorted_order(tmp_path, monkeypatch, labels):
    data_root = tmp_path / "raw"
    # シリーズA：ファイル名と位置の順番がばらばら。本当の順番 3 番目のスライスを指す
    order = write_series(data_root / "series" / "A", n=6)
    file_of_true3 = data_root / "series" / "A" / f"{order.index(3):03d}.dcm"
    # シリーズB：マルチフレーム。フレーム 0 は位置で並べると 2 番目（0始まりで2）
    mf = data_root / "series" / "B" / "mf.dcm"
    mf.parent.mkdir(parents=True)
    write_multiframe(mf, np.zeros((3, 8, 8), np.uint16), zs=[5.0, -5.0, 0.0])
    rows = [
        ("A", _sop(file_of_true3), "{'x': 1.0, 'y': 2.0}", labels[1]),
        ("B", _sop(mf), "{'x': 1.0, 'y': 2.0, 'f': 0}", labels[2]),
        ("A", "9.9.9", "{'x': 1.0, 'y': 2.0}", labels[1]),  # 存在しない SOP
    ]
    pd.DataFrame(
        rows, columns=["SeriesInstanceUID", "SOPInstanceUID", "coordinates", "location"]
    ).to_csv(data_root / "train_localizers.csv", index=False)
    df = pd.DataFrame({"SeriesInstanceUID": ["A", "B"]})
    for label in labels:
        df[label] = 0
    df.to_csv(data_root / "train.csv", index=False)
    exp = tmp_path / "exp.yaml"
    exp.write_text(yaml.safe_dump({"experiment": {"name": "t"}}))
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setenv("RSNA_DATA_ROOT", str(data_root))
    monkeypatch.setenv("RSNA_PROCESSED_ROOT", str(tmp_path / "processed"))

    assert main(["localize-slices", "--exp", str(exp)]) == 0
    assert main(["localize-slices", "--exp", str(exp), "--strict"]) == 1  # 失敗が1行ある
    out = pd.read_csv(tmp_path / "processed" / "localizer_slices.csv").set_index("SOPInstanceUID")
    a, b, missing = (out.loc[k] for k in (rows[0][1], rows[1][1], "9.9.9"))
    assert (a.status, a.slice_index, a.n_frames) == ("ok", 3, 6)
    assert (b.status, b.slice_index, b.n_frames, b.frame) == ("ok", 2, 3, 0)
    assert missing.status == "error"
