"""設定の読み込み。

base.yaml（コンペ共通）→ paths/*.yaml（実行場所）→ exp/*.yaml（実験）の順に重ね、
最後に環境変数で上書きする。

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
    raw = _read_yaml(Path(base) if base else DEFAULT_BASE)
    raw = deep_merge(raw, _read_yaml(Path(paths) if paths else DEFAULT_PATHS))
    if exp:
        raw = deep_merge(raw, _read_yaml(Path(exp)))
    raw.setdefault("paths", {})
    for env_key, path_key in ENV_OVERRIDES.items():
        if env.get(env_key):
            raw["paths"][path_key] = env[env_key]
    return Config(raw)
