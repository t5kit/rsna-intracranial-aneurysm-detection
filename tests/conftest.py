from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def labels() -> list[str]:
    base = yaml.safe_load((REPO_ROOT / "configs" / "base.yaml").read_text(encoding="utf-8"))
    return [base["labels"]["presence"], *base["labels"]["locations"]]


@pytest.fixture
def synthetic_data(tmp_path, labels, monkeypatch):
    """train.csv 互換の偽データを作り、パスを環境変数で差し替える（実データは使わない）。"""
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame(
        {
            "SeriesInstanceUID": [f"1.2.3.{i}" for i in range(n)],
            "PatientAge": rng.integers(20, 90, n),
            "PatientSex": rng.choice(["Male", "Female"], n),
            "Modality": rng.choice(["CTA", "MRA", "MRI T2", "MRI T1post"], n),
        }
    )
    locs = rng.random((n, len(labels) - 1)) < 0.08
    for i, label in enumerate(labels[1:]):
        df[label] = locs[:, i].astype(int)
    df[labels[0]] = locs.any(axis=1).astype(int)
    data_root = tmp_path / "raw"
    data_root.mkdir()
    df.to_csv(data_root / "train.csv", index=False)

    monkeypatch.chdir(REPO_ROOT)  # configs/ を相対パスで読むため
    monkeypatch.setenv("RSNA_DATA_ROOT", str(data_root))
    monkeypatch.setenv("RSNA_PROCESSED_ROOT", str(tmp_path / "processed"))
    monkeypatch.setenv("RSNA_OUTPUT_ROOT", str(tmp_path / "outputs"))
    return tmp_path
