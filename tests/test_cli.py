"""偽データで split → train を端から端まで通す。"""

import json

import pandas as pd
import pytest

from rsna_aneurysm.cli import main


def test_split_then_train_end_to_end(synthetic_data):
    assert main(["split"]) == 0
    folds_csv = synthetic_data / "processed" / "folds.csv"
    folds = pd.read_csv(folds_csv)
    assert set(folds["fold"]) == set(range(5))

    # 2回目は作り直さない（固定）
    mtime = folds_csv.stat().st_mtime
    assert main(["split"]) == 0
    assert folds_csv.stat().st_mtime == mtime

    assert main(["train", "--exp", "configs/exp/exp000_metadata_baseline.yaml", "--no-log"]) == 0
    out_dir = synthetic_data / "outputs" / "exp000_metadata_baseline"
    metrics = json.loads((out_dir / "metrics.json").read_text())
    assert 0.0 <= metrics["cv_score"] <= 1.0
    assert len(metrics["fold_scores"]) == 5
    oof = pd.read_csv(out_dir / "oof.csv")
    assert len(oof) == len(folds)
    # fold ごとのファイルを合わせると oof.csv と同じ行になる
    parts = pd.concat(pd.read_csv(out_dir / f"oof_fold{k}.csv") for k in range(5))
    assert sorted(parts.iloc[:, 0]) == sorted(oof.iloc[:, 0])


def test_train_folds_override_and_merge_oof(synthetic_data, tmp_path):
    """fold を分けて回した OOF をまとめると、全 fold を一度に回したときと同じ CV になる。"""
    import json
    import shutil

    import pandas as pd

    exp = "configs/exp/exp000_metadata_baseline.yaml"
    out_dir = synthetic_data / "outputs" / "exp000_metadata_baseline"
    assert main(["split"]) == 0
    assert main(["train", "--exp", exp, "--no-log"]) == 0
    full = json.loads((out_dir / "metrics.json").read_text())

    assert main(["train", "--exp", exp, "--no-log", "--folds", "0"]) == 0
    assert json.loads((out_dir / "progress.json").read_text())["folds_done"] == [0]
    shutil.copy(out_dir / "oof.csv", tmp_path / "a.csv")
    assert main(["train", "--exp", exp, "--no-log", "--folds", "1", "2", "3", "4"]) == 0
    shutil.copy(out_dir / "oof.csv", tmp_path / "b.csv")
    assert pd.read_csv(tmp_path / "b.csv")["fold"].nunique() == 4

    from rsna_aneurysm.config import load_config
    from rsna_aneurysm.train import merge_oof

    cfg = load_config(exp)
    merged = merge_oof(cfg, [tmp_path / "a.csv", tmp_path / "b.csv"], log=False)
    assert abs(merged["cv_score"] - full["cv_score"]) < 1e-12
    assert len(merged["fold_scores"]) == 5
    assert main(["merge-oof", "--exp", exp, "--no-log", str(tmp_path / "a.csv")]) == 0

    # fold の一部しか無い OOF はエラー
    pd.read_csv(tmp_path / "a.csv").iloc[1:].to_csv(tmp_path / "broken.csv", index=False)
    with pytest.raises(ValueError, match="OOF に無い"):
        merge_oof(cfg, [tmp_path / "broken.csv"], log=False)
