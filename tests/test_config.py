from pathlib import Path

from rsna_aneurysm.config import deep_merge, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_deep_merge_overrides_nested_and_replaces_lists():
    base = {"a": {"x": 1, "y": [1, 2]}, "b": 1}
    out = deep_merge(base, {"a": {"y": [3]}, "c": 2})
    assert out == {"a": {"x": 1, "y": [3]}, "b": 1, "c": 2}
    assert base["a"]["y"] == [1, 2]  # 元の辞書は変えない


def test_load_config_layers_and_env_override():
    cfg = load_config(
        REPO_ROOT / "configs/exp/exp000_metadata_baseline.yaml",
        base=REPO_ROOT / "configs/base.yaml",
        paths=REPO_ROOT / "configs/paths/kaggle.yaml",
        env={"RSNA_DATA_ROOT": "/tmp/somewhere"},
    )
    assert cfg.experiment_name == "exp000_metadata_baseline"
    assert len(cfg.all_labels) == 14
    assert str(cfg.data_root) == "/tmp/somewhere"  # 環境変数が優先
    assert str(cfg.processed_root) == "/kaggle/working/processed"
