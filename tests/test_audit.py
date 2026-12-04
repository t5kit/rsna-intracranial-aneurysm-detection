"""シリーズの監査（ヘッダーだけで混ざったスライスを見つける）。"""

import numpy as np
from dicom_fakes import write_multiframe, write_series, write_slice

from rsna_aneurysm.audit import audit_one


def test_clean_series_has_no_flags(tmp_path):
    write_series(tmp_path / "s", n=20)
    row = audit_one(("s", tmp_path / "s"))
    assert row["flags"] == "" and row["n_frames"] == 20 and row["n_shapes"] == 1
    assert row["slice_gap_median"] == 2.5 and row["n_big_gaps"] == 0
    assert row["extent_mm"] == 47.5


def test_mixed_shape_gap_duplicate_and_localizer(tmp_path):
    d = tmp_path / "s"
    write_series(d, n=20)
    # 大きさが違うスライス、同じ位置の重複、大きなすき間、LOCALIZER を足す
    write_slice(d / "900.dcm", np.zeros((8, 8), np.uint16), z=-50.0, instance=None)
    write_slice(d / "901.dcm", np.zeros((16, 20), np.uint16), z=200.0, instance=None)
    write_slice(
        d / "902.dcm",
        np.zeros((16, 20), np.uint16),
        z=None,
        instance=None,
        ImageType=["ORIGINAL", "PRIMARY", "LOCALIZER"],
    )
    row = audit_one(("s", d))
    flags = set(row["flags"].split("|"))
    assert {"mixed_shape", "duplicate_position", "irregular_gap", "localizer"} <= flags
    assert "missing_geometry" in flags and row["n_no_position"] == 1


def test_mixed_orientation(tmp_path):
    d = tmp_path / "s"
    write_series(d, n=20)
    sag = [0.0, 1.0, 0.0, 0.0, 0.0, -1.0]  # 矢状断
    write_slice(
        d / "950.dcm",
        np.zeros((16, 20), np.uint16),
        z=None,
        instance=None,
        ImagePositionPatient=[0.0, 0.0, 0.0],
        ImageOrientationPatient=sag,
    )
    row = audit_one(("s", d))
    assert "mixed_orientation" in row["flags"] and row["n_orientations"] == 2
    assert row["major_orientation_frac"] == round(20 / 21, 4)


def test_multiframe_and_few_frames(tmp_path):
    d = tmp_path / "s"
    d.mkdir()
    write_multiframe(d / "mf.dcm", np.zeros((5, 16, 20), np.uint16), [0.0, 1.0, 2.0, 3.0, 4.0])
    row = audit_one(("s", d))
    assert row["n_frames"] == 5 and row["n_multiframe_files"] == 5
    assert "few_frames" in row["flags"] and row["slice_gap_median"] == 1.0


def test_unreadable_file(tmp_path):
    d = tmp_path / "s"
    write_series(d, n=20)
    (d / "bad.dcm").write_bytes(b"not a dicom")
    row = audit_one(("s", d))
    assert row["n_read_errors"] == 1 and "read_error" in row["flags"]
