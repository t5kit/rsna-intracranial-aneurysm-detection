"""2.5D モデルを小さな偽データで確かめる（torch / timm が無ければ skip。実データは使わない）。

CPU で数秒〜数十秒で終わるよう、入力は 4スライス × 32px、バックボーンは事前学習なしの resnet18。
"""

import json

import numpy as np
import pandas as pd
import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from rsna_aneurysm.cli import main  # noqa: E402
from rsna_aneurysm.models.cnn25d import Net25D  # noqa: E402


def test_to_25d_uses_neighbors_and_pads_edges():
    x = torch.arange(3, dtype=torch.float32).view(1, 3, 1, 1).expand(1, 3, 2, 2)
    out = Net25D.to_25d(x)
    assert out.shape == (1, 3, 3, 2, 2)
    assert out[0, :, :, 0, 0].tolist() == [[0, 0, 1], [0, 1, 2], [1, 2, 2]]


@pytest.mark.parametrize("pooling", ["max", "mean", "attention"])
def test_forward_shape(pooling):
    net = Net25D("resnet18", 14, pretrained=False, pooling=pooling)
    assert net(torch.rand(2, 4, 32, 32)).shape == (2, 14)


def test_unknown_pooling_raises():
    with pytest.raises(ValueError):
        Net25D("resnet18", 14, pretrained=False, pooling="median")


def test_split_preprocessed_train_end_to_end(synthetic_data, labels):
    """偽の npz ボリューム → split → fold 0 だけ学習 → OOF とスコアと重みが出る。"""
    df = pd.read_csv(synthetic_data / "raw" / "train.csv")
    vol_dir = synthetic_data / "processed" / "volumes_z4_s32"
    vol_dir.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for uid in df["SeriesInstanceUID"].iloc[:-3]:  # 3件は前処理に失敗した想定で作らない
        np.savez_compressed(vol_dir / f"{uid}.npz", vol=rng.integers(0, 256, (4, 32, 32), np.uint8))

    exp = synthetic_data / "exp.yaml"
    exp.write_text(
        yaml.safe_dump(
            {
                "experiment": {"name": "t_cnn"},
                "volume": {"n_slices": 4, "image_size": 32},
                "train": {"folds": [0]},
                "model": {
                    "type": "cnn25d",
                    "params": {
                        "backbone": "resnet18",
                        "pretrained": False,
                        "epochs": 1,
                        "batch_size": 16,
                        "num_workers": 0,
                        "device": "cpu",
                    },
                },
            }
        )
    )
    assert main(["split"]) == 0
    assert main(["train", "--exp", str(exp), "--no-log"]) == 0

    out_dir = synthetic_data / "outputs" / "t_cnn"
    metrics = json.loads((out_dir / "metrics.json").read_text())
    assert metrics["folds"] == [0] and len(metrics["fold_scores"]) == 1
    assert 0.0 <= metrics["cv_score"] <= 1.0
    oof = pd.read_csv(out_dir / "oof.csv")
    folds = pd.read_csv(synthetic_data / "processed" / "folds.csv")
    assert len(oof) == (folds["fold"] == 0).sum()
    assert oof[labels].notna().all().all()
    ckpt = torch.load(out_dir / "fold0.pt", weights_only=False)
    assert ckpt["labels"] == labels and ckpt["backbone"] == "resnet18"


def test_missing_volumes_raise_clear_error(synthetic_data):
    exp = synthetic_data / "exp.yaml"
    exp.write_text(
        yaml.safe_dump(
            {
                "experiment": {"name": "t_none"},
                "volume": {"n_slices": 4, "image_size": 32},
                "train": {"folds": [0]},
                "model": {
                    "type": "cnn25d",
                    "params": {"backbone": "resnet18", "pretrained": False},
                },
            }
        )
    )
    assert main(["split"]) == 0
    with pytest.raises(FileNotFoundError, match="preprocess"):
        main(["train", "--exp", str(exp), "--no-log"])
