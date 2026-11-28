import numpy as np
import pandas as pd

from rsna_aneurysm.evaluation import check_no_group_leak, make_folds


def _df(n: int = 500) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "SeriesInstanceUID": [f"s{i}" for i in range(n)],
            "PatientID": [f"p{i // 3}" for i in range(n)],  # 1患者あたり最大3シリーズ
            "Aneurysm Present": rng.integers(0, 2, size=n),
        }
    )


def test_folds_are_group_disjoint_and_deterministic():
    df = _df()
    kwargs = {
        "id_column": "SeriesInstanceUID",
        "group_column": "PatientID",
        "stratify_on": "Aneurysm Present",
    }
    f1 = make_folds(df, **kwargs)
    f2 = make_folds(df, **kwargs)
    pd.testing.assert_frame_equal(f1, f2)
    assert set(f1["fold"]) == set(range(5))
    check_no_group_leak(df, f1, id_column="SeriesInstanceUID", group_column="PatientID")


def test_group_column_same_as_id_column():
    """このコンペの設定（シリーズ単位で分割）。"""
    df = _df()
    folds = make_folds(
        df,
        id_column="SeriesInstanceUID",
        group_column="SeriesInstanceUID",
        stratify_on="Aneurysm Present",
    )
    check_no_group_leak(df, folds, id_column="SeriesInstanceUID", group_column="SeriesInstanceUID")
