"""偽データで split → train を端から端まで通す。"""

import json

import pandas as pd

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
