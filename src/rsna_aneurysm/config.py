"""設定の読み込み。

base.yaml（コンペ共通）→ paths/*.yaml（実行場所）→ exp/*.yaml（実験）の順に重ね、
最後に環境変数で上書きする。

設定ファイルは、今いるフォルダ → 同梱（pip install した場合）→ リポジトリの configs/ の順に探す。
--exp には短い名前も使える（例: exp007 → configs/exp/exp007_cnn25d_b2.yaml）。

  RSNA_DATA_ROOT       paths.data_root を上書き
  RSNA_PROCESSED_ROOT  paths.processed_root を上書き
  RSNA_OUTPUT_ROOT     paths.output_root を上書き
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_BASE = Path("configs/base.yaml")
DEFAULT_PATHS = Path("configs/paths/local.yaml")

# 設定の置き場所の候補。pip install した wheel にはパッケージの中に configs/ を同梱している
# （pyproject.toml の force-include）。リポジトリから使うときはリポジトリ直下の configs/。
PACKAGE_CONFIGS = Path(__file__).resolve().parent / "configs"
REPO_CONFIGS = Path(__file__).resolve().parents[2] / "configs"

ENV_OVERRIDES = {
    "RSNA_DATA_ROOT": "data_root",
    "RSNA_PROCESSED_ROOT": "processed_root",
    "RSNA_OUTPUT_ROOT": "output_root",
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """辞書を再帰的にマージする（override が優先。リストは置き換え）。"""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def config_roots() -> list[Path]:
    """同梱・リポジトリの configs/ のうち、存在するもの（先にあるものを優先）。"""
    return [r for r in (PACKAGE_CONFIGS, REPO_CONFIGS) if r.is_dir()]


def resolve_config(path: str | Path, kind: str | None = None) -> Path:
    """設定ファイルの場所を決める。

    1. そのままのパス（今いるフォルダからの相対パスか、絶対パス）にあればそれ
    2. "configs/..." の形なら、同梱・リポジトリの configs/ の下
    3. kind（"exp" / "paths"）を渡したときは短い名前でもよい：
       "exp007" → configs/exp/exp007*.yaml（1つに決まること）、"kaggle" → configs/paths/kaggle.yaml
    """
    p = Path(path)
    if p.exists():
        return p
    rel = Path(*p.parts[1:]) if p.parts and p.parts[0] == "configs" else p
    for root in config_roots():
        if (root / rel).is_file():
            return root / rel
    if kind and len(p.parts) == 1:
        stem = p.name.removesuffix(".yaml")
        for root in config_roots():
            hits = sorted((root / kind).glob(f"{stem}*.yaml"))
            exact = [h for h in hits if h.stem == stem]
            if exact or len(hits) == 1:
                return (exact or hits)[0]
            if len(hits) > 1:
                names = [h.stem for h in hits]
                raise FileNotFoundError(f"設定 {path} が1つに決まりません（候補: {names}）")
    known = sorted(h.stem for r in config_roots() for h in (r / (kind or "exp")).glob("*.yaml"))
    raise FileNotFoundError(f"設定ファイルが見つかりません: {path}（同梱の候補: {known}）")


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"設定ファイルが見つかりません: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


@dataclass
class Config:
    raw: dict[str, Any]

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)

    # --- よく使う値 ---
    @property
    def id_column(self) -> str:
        return self.raw["competition"]["id_column"]

    @property
    def presence_label(self) -> str:
        return self.raw["labels"]["presence"]

    @property
    def location_labels(self) -> list[str]:
        return list(self.raw["labels"]["locations"])

    @property
    def all_labels(self) -> list[str]:
        return [self.presence_label, *self.location_labels]

    @property
    def data_root(self) -> Path:
        return Path(self.raw["paths"]["data_root"])

    @property
    def processed_root(self) -> Path:
        return Path(self.raw["paths"]["processed_root"])

    @property
    def output_root(self) -> Path:
        return Path(self.raw["paths"]["output_root"])

    @property
    def train_csv(self) -> Path:
        return self.data_root / self.raw["competition"]["train_csv"]

    @property
    def folds_csv(self) -> Path:
        return self.processed_root / self.raw["cv"]["folds_file"]

    @property
    def experiment_name(self) -> str:
        return self.raw.get("experiment", {}).get("name", "unnamed")


def load_config(
    exp: str | Path | None = None,
    *,
    paths: str | Path | None = None,
    base: str | Path | None = None,
    env: dict[str, str] | None = None,
) -> Config:
    env = os.environ if env is None else env
    raw = _read_yaml(resolve_config(base or DEFAULT_BASE))
    raw = deep_merge(raw, _read_yaml(resolve_config(paths or DEFAULT_PATHS, "paths")))
    if exp:
        raw = deep_merge(raw, _read_yaml(resolve_config(exp, "exp")))
    raw.setdefault("paths", {})
    for env_key, path_key in ENV_OVERRIDES.items():
        if env.get(env_key):
            raw["paths"][path_key] = env[env_key]
    return Config(raw)
