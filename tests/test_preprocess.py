"""偽の DICOM で前処理コマンドを端から端まで通す（実データは使わない）。"""

import numpy as np
import pandas as pd
import yaml
from conftest import REPO_ROOT
from dicom_fakes import write_series

from rsna_aneurysm.cli import main


def _setup(tmp_path, monkeypatch, labels, n_series=3):
    data_root = tmp_path / "raw"
    uids = [f"1.2.3.{i}" for i in range(n_series)]
    for i, uid in enumerate(uids):
        write_series(data_root / "series" / uid, n=5 + i, seed=i)
    (data_root / "series" / "1.2.3.broken").mkdir()  # .dcm が無いシリーズ
    uids.append("1.2.3.broken")
    df = pd.DataFrame({"SeriesInstanceUID": uids})
    for label in labels:
        df[label] = 0
    df.to_csv(data_root / "train.csv", index=False)

    exp = tmp_path / "exp.yaml"
    exp.write_text(
        yaml.safe_dump({"experiment": {"name": "t"}, "volume": {"n_slices": 4, "image_size": 32}})
    )
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setenv("RSNA_DATA_ROOT", str(data_root))
    monkeypatch.setenv("RSNA_PROCESSED_ROOT", str(tmp_path / "processed"))
    return exp, uids


def test_preprocess_writes_volumes_and_index(tmp_path, monkeypatch, labels):
    exp, uids = _setup(tmp_path, monkeypatch, labels)
    assert main(["preprocess", "--exp", str(exp)]) == 0  # 失敗があっても既定では 0
    out_dir = tmp_path / "processed" / "volumes_z4_s32"
    for uid in uids[:-1]:
        with np.load(out_dir / f"{uid}.npz") as z:
            assert z["vol"].shape == (4, 32, 32) and z["vol"].dtype == np.uint8
    assert not (out_dir / "1.2.3.broken.npz").exists()

    index = pd.read_csv(out_dir / "index.csv").set_index("SeriesInstanceUID")
    assert index.loc["1.2.3.broken", "status"] == "error"
    assert (index.drop("1.2.3.broken")["status"] == "ok").all()
    assert index.loc["1.2.3.1", "n_frames"] == 6
    ok = index.drop("1.2.3.broken")
    assert (ok["npz_bytes"] > 0).all() and ok["frac_zero"].between(0, 1).all()

    # 2回目は既存の npz を飛ばす。--strict なら失敗があると 1
    assert main(["preprocess", "--exp", str(exp), "--strict"]) == 1
    assert len(pd.read_csv(out_dir / "index.csv")) == len(uids) + 1  # broken だけ再挑戦


def test_preprocess_parallel_and_limit(tmp_path, monkeypatch, labels):
    exp, uids = _setup(tmp_path, monkeypatch, labels)
    assert main(["preprocess", "--exp", str(exp), "--limit", "2", "--n-jobs", "2"]) == 0
    out_dir = tmp_path / "processed" / "volumes_z4_s32"
    assert sorted(p.stem for p in out_dir.glob("*.npz")) == uids[:2]


def test_preprocess_with_crop_uses_own_folder(tmp_path, monkeypatch, labels):
    exp, uids = _setup(tmp_path, monkeypatch, labels)
    cfg = yaml.safe_load(exp.read_text())
    cfg["volume"]["crop"] = [0.12, 0.72, 0.2, 0.8]
    exp.write_text(yaml.safe_dump(cfg))
    assert main(["preprocess", "--exp", str(exp), "--limit", "1"]) == 0
    out_dir = tmp_path / "processed" / "volumes_z4_s32_c12-72-20-80"
    with np.load(out_dir / f"{uids[0]}.npz") as z:
        assert z["vol"].shape == (4, 32, 32)
    assert not (tmp_path / "processed" / "volumes_z4_s32").exists()


def test_volume_crop_validates(tmp_path):
    import pytest

    from rsna_aneurysm.preprocess import volume_crop

    class C(dict):
        pass

    assert volume_crop(C(volume={})) is None
    assert volume_crop(C(volume={"crop": [0, 0.5, 0.1, 0.9]})) == (0.0, 0.5, 0.1, 0.9)
    with pytest.raises(ValueError):
        volume_crop(C(volume={"crop": [0.6, 0.5, 0.1, 0.9]}))
    with pytest.raises(ValueError):  # 画像に対する割合では外へ広げられない
        volume_crop(C(volume={"crop": [-0.1, 0.5, 0.1, 0.9]}))
    # 頭の外枠に対する割合なら、外枠の外へ広げてよい
    head = C(volume={"crop_mode": "head", "crop": [-0.1, 1.1, 0.0, 1.0]})
    assert volume_crop(head) == (-0.1, 1.1, 0.0, 1.0)


def test_preprocess_head_mode_folder_and_index(tmp_path, monkeypatch, labels):
    import pandas as pd

    exp, uids = _setup(tmp_path, monkeypatch, labels)
    cfg = yaml.safe_load(exp.read_text())
    cfg["volume"]["crop_mode"] = "head"
    exp.write_text(yaml.safe_dump(cfg))
    assert main(["preprocess", "--exp", str(exp), "--limit", "1"]) == 0
    out_dir = tmp_path / "processed" / "volumes_z4_s32_head"
    assert (out_dir / f"{uids[0]}.npz").exists()
    idx = pd.read_csv(out_dir / "index.csv")
    assert idx["status"].tolist() == ["ok"]
    assert {"head_y0", "head_y1", "head_x0", "head_x1"} <= set(idx.columns)


def test_preprocess_clean_folder_and_index(tmp_path, monkeypatch, labels):
    import pandas as pd

    exp, uids = _setup(tmp_path, monkeypatch, labels)
    cfg = yaml.safe_load(exp.read_text())
    cfg["volume"]["clean_slices"] = True
    exp.write_text(yaml.safe_dump(cfg))
    assert main(["preprocess", "--exp", str(exp), "--limit", "1"]) == 0
    out_dir = tmp_path / "processed" / "volumes_z4_s32_clean"
    assert (out_dir / f"{uids[0]}.npz").exists()
    idx = pd.read_csv(out_dir / "index.csv")
    assert idx["status"].tolist() == ["ok"] and idx["n_dropped"].tolist() == [0]
