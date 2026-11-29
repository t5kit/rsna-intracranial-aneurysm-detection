"""患者の左右の軸を調べる処理を確かめる（偽の DICOM のみ。実データは使わない）。"""

import pandas as pd
import pytest
import yaml
from conftest import REPO_ROOT
from dicom_fakes import write_series

from rsna_aneurysm.cli import main
from rsna_aneurysm.geometry import lr_axis_from_orientation


@pytest.mark.parametrize(
    ("ori", "axis"),
    [
        ([1, 0, 0, 0, 1, 0], "w"),  # 軸位断
        ([1, 0, 0, 0, 0, -1], "w"),  # 冠状断
        ([0, 1, 0, 0, 0, -1], "z"),  # 矢状断：左右はスライスの並び方向
        ([0, 1, 0, 1, 0, 0], "h"),  # 縦方向が左右
        ([0.98, 0.17, 0, -0.17, 0.98, 0], "w"),  # 少し傾いた軸位断
    ],
)
def test_lr_axis_from_orientation(ori, axis):
    assert lr_axis_from_orientation(ori)[0] == axis


def test_unknown_orientation():
    assert lr_axis_from_orientation(None)[0] == ""


def test_series_geometry_command(tmp_path, monkeypatch, labels):
    data_root = tmp_path / "raw"
    write_series(data_root / "series" / "A", n=3)
    (data_root / "series" / "B").mkdir(parents=True)  # .dcm が無い
    df = pd.DataFrame({"SeriesInstanceUID": ["A", "B"]})
    for label in labels:
        df[label] = 0
    df.to_csv(data_root / "train.csv", index=False)
    exp = tmp_path / "exp.yaml"
    exp.write_text(yaml.safe_dump({"experiment": {"name": "t"}}))
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setenv("RSNA_DATA_ROOT", str(data_root))
    monkeypatch.setenv("RSNA_PROCESSED_ROOT", str(tmp_path / "processed"))

    assert main(["series-geometry", "--exp", str(exp), "--strict"]) == 1
    out = pd.read_csv(tmp_path / "processed" / "series_geometry.csv", keep_default_na=False)
    out = out.set_index("SeriesInstanceUID")
    assert out.loc["A", "lr_axis"] == "w" and out.loc["A", "status"] == "ok"
    assert out.loc["B", "lr_axis"] == "" and out.loc["B", "status"] == "error"
