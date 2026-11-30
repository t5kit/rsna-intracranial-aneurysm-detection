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


def test_load_config_from_any_directory_with_short_names(tmp_path, monkeypatch):
    """リポジトリの外で実行しても、同梱・リポジトリの configs/ から設定を見つける。"""
    monkeypatch.chdir(tmp_path)
    cfg = load_config("exp007", paths="kaggle", env={})
    assert cfg.experiment_name == "exp007_cnn25d_b2"
    assert str(cfg.output_root) == "/kaggle/working/outputs"
    # 従来どおりの書き方（configs/... の相対パス）も通る
    cfg = load_config("configs/exp/exp000_metadata_baseline.yaml", env={})
    assert cfg.experiment_name == "exp000_metadata_baseline"
    assert str(cfg.data_root) == "data/raw"  # local.yaml の相対パスは今いるフォルダから


def test_resolve_config_prefers_existing_path_and_reports_candidates(tmp_path, monkeypatch):
    import pytest

    from rsna_aneurysm.config import resolve_config

    monkeypatch.chdir(tmp_path)
    mine = tmp_path / "exp007.yaml"
    mine.write_text("experiment: {name: mine}\n")
    assert resolve_config("exp007.yaml", "exp") == Path("exp007.yaml")  # 手元のファイルが優先
    with pytest.raises(FileNotFoundError, match="1つに決まりません"):
        resolve_config("exp00", "exp")
    with pytest.raises(FileNotFoundError, match="exp007_cnn25d_b2"):
        resolve_config("nothing", "exp")
