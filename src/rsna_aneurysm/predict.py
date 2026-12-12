"""推論：DICOM のフォルダ（1シリーズ）から 14ラベルの確率を出す。

流れ（学習と同じ前処理を、その場で1シリーズずつ行う）:
  DICOM フォルダ → load_volume（前処理と同じ関数）→ 各 fold のモデルで予測 → 平均

使い方:
  # 学習の出力（outputs/<実験名>/fold*.pt）を使って、フォルダの中の全シリーズを推論する
  rsna-aneurysm predict --exp configs/exp/exp007_cnn25d_b2.yaml --series-root <dir> --out submission.csv
  # train の fold 0 を擬似テストにして、DICOM から直接の推論で CV と同じスコアが出るか確かめる
  rsna-aneurysm predict --exp ... --fold 0 --checkpoints outputs/exp007_cnn25d_b2/fold0.pt

Kaggle の提出（コード提出型）では、評価用 API がシリーズのフォルダを1つずつ渡してくる。
kaggle_predict_fn() で作った関数を API のサーバーに渡す（重みは Kaggle の入力として渡し、インターネットなしで動く）。

このモジュール自体は torch を import しない（モデルの読み込みは model.type のクラスの load に任せる）。
"""

from __future__ import annotations

import shutil
import threading
import time
from collections.abc import Callable, Sequence
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd

from rsna_aneurysm.config import Config
from rsna_aneurysm.dataio.volume import Crop, load_volume
from rsna_aneurysm.preprocess import (
    volume_clean,
    volume_crop,
    volume_crop_mode,
    volume_params,
)

CHECKPOINT_PATTERN = "fold*.pt"


def find_checkpoints(cfg: Config, checkpoints: list[str | Path] | None = None) -> list[Path]:
    """重みファイルの一覧。指定が無ければ outputs/<実験名>/fold*.pt。

    指定はファイル・フォルダ（中の fold*.pt）・ワイルドカード（*）のどれでもよい。
    """
    if not checkpoints:
        checkpoints = [cfg.output_root / cfg.experiment_name]
    found: list[Path] = []
    for c in checkpoints:
        c = str(c)
        if any(ch in c for ch in "*?["):
            found += [Path(p) for p in sorted(glob(c))]
        elif Path(c).is_dir():
            found += sorted(Path(c).glob(CHECKPOINT_PATTERN))
        elif Path(c).is_file():
            found.append(Path(c))
    if not found:
        raise FileNotFoundError(f"重みファイルが見つかりません: {[str(c) for c in checkpoints]}")
    return found


def load_models(cfg: Config, paths: list[Path], *, device: str = "auto") -> list:
    """model.type のクラスの load で重みを読み込む。"""
    from rsna_aneurysm.models import MODELS, _resolve

    model_type = cfg["model"]["type"]
    cls = _resolve(MODELS[model_type])
    if not hasattr(cls, "load"):
        raise ValueError(
            f"モデル {model_type} は DICOM からの推論に対応していません（load が無い）"
        )
    return [cls.load(p, device=device) for p in paths]


def predict_tta_scales(cfg: Config) -> tuple[float, ...]:
    """設定ファイルの predict.tta_scales（拡大・縮小の TTA の倍率）。書いていなければ (1.0,)。"""
    scales = (cfg.get("predict") or {}).get("tta_scales") or [1.0]
    return tuple(float(s) for s in scales)


def _zoom(vols: np.ndarray, s: float) -> np.ndarray:
    from rsna_aneurysm.models.cnn25d import zoom_volumes  # torch が要るので使うときに読む

    return zoom_volumes(vols, s)


class Predictor:
    """複数のモデル（fold ごと）の平均で予測する。

    models は labels・prior（学習データの陽性率）・predict_volumes(vols) -> (B, L) を持つもの。
    """

    def __init__(
        self,
        models: list,
        *,
        n_slices: int,
        image_size: int,
        n_workers: int = 8,
        crop: Crop | None = None,
        tta_flip: bool = False,
        crop_mode: str = "image",
        clean: bool = False,
        model_weights: list[float] | None = None,
        tta_scales: Sequence[float] | None = None,
    ):
        if not models:
            raise ValueError("モデルが1つもありません")
        self.labels = list(models[0].labels)
        for m in models[1:]:
            if list(m.labels) != self.labels:
                raise ValueError("モデルごとにラベルの並びが違います")
        self.models = models
        # モデルごとの重み（アンサンブルで実験ごとに重みを変えるとき）。None なら同じ重み
        if model_weights is None:
            model_weights = [1.0] * len(models)
        if len(model_weights) != len(models) or min(model_weights) <= 0:
            raise ValueError("model_weights はモデルと同じ数の正の値にしてください")
        self.model_weights = [float(w) for w in model_weights]
        self.n_slices = n_slices
        self.image_size = image_size
        self.crop = crop  # 学習の前処理と同じ切り出し（volume.crop）
        self.crop_mode = crop_mode  # volume.crop_mode（head なら頭の外枠に対する割合）
        self.clean = clean  # volume.clean_slices（向きが違う・重なったスライスを除く）
        # 左右反転の TTA（反転しても予測し、ラベルの左右を入れ替えて平均。左右の軸が不明なシリーズはしない）
        self.tta_flip = tta_flip
        # 拡大・縮小の TTA：倍率ごとに面内を拡大・縮小して予測し、平均する（1.0 はそのまま）。None なら 1.0 だけ
        self.tta_scales = tuple(float(s) for s in (tta_scales or (1.0,)))
        if not self.tta_scales or min(self.tta_scales) <= 0:
            raise ValueError(f"tta_scales は正の倍率の並びにしてください: {tta_scales}")
        # DICOM を並行に読むスレッド数（ディスクの応答待ちを重ねる。結果は 1 と同じ）
        self.n_workers = n_workers
        # 読み込みに失敗したシリーズに返す値
        self.prior = np.average(
            [np.asarray(m.prior, dtype=np.float64) for m in models],
            axis=0,
            weights=self.model_weights,
        )

    @property
    def total_weight(self) -> float:
        return float(sum(self.model_weights))

    @classmethod
    def from_config(
        cls,
        cfg: Config,
        checkpoints: list[str | Path] | None = None,
        *,
        device: str = "auto",
        n_workers: int = 8,
    ) -> Predictor:
        paths = find_checkpoints(cfg, checkpoints)
        print(f"重み {len(paths)} 個: {[str(p) for p in paths]}", flush=True)
        n_slices, image_size = volume_params(cfg)
        models = load_models(cfg, paths, device=device)
        return cls(
            models,
            n_slices=n_slices,
            image_size=image_size,
            n_workers=n_workers,
            crop=volume_crop(cfg),
            crop_mode=volume_crop_mode(cfg),
            clean=volume_clean(cfg),
            tta_flip=bool((cfg.get("predict") or {}).get("tta_flip", False)),
            tta_scales=predict_tta_scales(cfg),
        )

    def predict_volume(self, vol: np.ndarray, lr_axis: str = "") -> np.ndarray:
        """前処理済みの uint8 ボリューム (Z, H, W) 1つの確率 (L,)。lr_axis は左右反転の TTA で使う。"""
        by_scale = []
        for s in self.tta_scales:
            v = vol[None] if s == 1.0 else _zoom(vol[None], s)
            if self.tta_flip:
                preds = [m.predict_volumes(v, lr_axes=[lr_axis])[0] for m in self.models]
            else:
                preds = [m.predict_volumes(v)[0] for m in self.models]
            by_scale.append(np.average(preds, axis=0, weights=self.model_weights))
        return np.mean(by_scale, axis=0)

    def predict_series_status(self, series_dir: Path) -> tuple[np.ndarray, str]:
        """(確率, エラー内容)。読めなかったら学習データの陽性率を返し、エラー内容を添える。"""
        try:
            vol, info = load_volume(
                Path(series_dir),
                n_slices=self.n_slices,
                image_size=self.image_size,
                n_workers=self.n_workers,
                crop=self.crop,
                crop_mode=self.crop_mode,
                clean=self.clean,
            )
        except Exception as e:  # 1シリーズの失敗で全体を止めない（提出が失敗しないように）
            return self.prior.copy(), f"{type(e).__name__}: {e}"[:300]
        return self.predict_volume(vol, info["lr_axis"]), ""

    def predict_series(self, series_dir: Path) -> pd.Series:
        """1シリーズ分の DICOM フォルダから、ラベルごとの確率を返す。"""
        probs, _ = self.predict_series_status(series_dir)
        return pd.Series(probs, index=self.labels)


class EnsemblePredictor:
    """前処理の設定が違う Predictor をまとめて、重みつきで平均する。

    Predictor ごとに DICOM を読み直す（設定が同じモデルは1つの Predictor にまとめておくと、読むのは1回で済む）。
    Predictor の重みは、その中のモデルの重みの合計（total_weight）。全部のモデルの重みつき平均と同じになる。
    1つの Predictor で読めなかったときは、その Predictor の分を陽性率で埋める。
    """

    def __init__(self, predictors: list[Predictor]):
        if not predictors:
            raise ValueError("Predictor が1つもありません")
        self.labels = list(predictors[0].labels)
        for p in predictors[1:]:
            if list(p.labels) != self.labels:
                raise ValueError("Predictor ごとにラベルの並びが違います")
        self.predictors = predictors
        self.weights = [p.total_weight for p in predictors]
        self.prior = np.average([p.prior for p in predictors], axis=0, weights=self.weights)

    def predict_series_status(self, series_dir: Path) -> tuple[np.ndarray, str]:
        probs, errors = [], []
        for p in self.predictors:
            pr, err = p.predict_series_status(series_dir)
            probs.append(pr)
            if err:
                errors.append(err)
        return np.average(probs, axis=0, weights=self.weights), "; ".join(errors)[:300]

    def predict_series(self, series_dir: Path) -> pd.Series:
        probs, _ = self.predict_series_status(series_dir)
        return pd.Series(probs, index=self.labels)


def build_ensemble(
    entries: list[tuple[Config, list[str | Path], float]],
    *,
    device: str = "auto",
    n_workers: int = 8,
    tta_scales: Sequence[float] | None = None,
) -> Predictor | EnsemblePredictor:
    """(設定, 重みのファイル, 実験の重み) の並びから、重みつきで平均する推論器を作る。

    tta_scales を渡すと、どの実験も設定ファイルの predict.tta_scales の代わりにこの倍率で拡大・縮小の TTA をする。

    実験の重みは、その実験の fold のモデルに等しく分ける（5 fold で重み 0.4 なら、1つ 0.08）。
    前処理の設定（と左右反転の TTA）が同じ実験は1つの Predictor にまとめる。全部同じなら Predictor を返す。
    """
    groups: dict[tuple, dict] = {}
    for cfg, checkpoints, weight in entries:
        if weight <= 0:
            raise ValueError(f"実験の重みは正の値にしてください: {weight}")
        paths = find_checkpoints(cfg, checkpoints)
        print(
            f"{cfg.experiment_name}（重み {weight}）: {len(paths)} 個 {[str(p) for p in paths]}",
            flush=True,
        )
        n_slices, image_size = volume_params(cfg)
        settings = dict(
            n_slices=n_slices,
            image_size=image_size,
            crop=volume_crop(cfg),
            crop_mode=volume_crop_mode(cfg),
            clean=volume_clean(cfg),
            tta_flip=bool((cfg.get("predict") or {}).get("tta_flip", False)),
            tta_scales=tuple(tta_scales) if tta_scales is not None else predict_tta_scales(cfg),
        )
        key = tuple(settings.values())
        g = groups.setdefault(key, {"settings": settings, "models": [], "weights": []})
        g["models"] += load_models(cfg, paths, device=device)
        g["weights"] += [weight / len(paths)] * len(paths)
    predictors = [
        Predictor(g["models"], n_workers=n_workers, model_weights=g["weights"], **g["settings"])
        for g in groups.values()
    ]
    print(f"前処理の設定 {len(predictors)} 種類", flush=True)
    return predictors[0] if len(predictors) == 1 else EnsemblePredictor(predictors)


def run_predict(
    predictor: Predictor | EnsemblePredictor,
    series_root: Path,
    *,
    ids: list[str] | None = None,
    out: Path | None = None,
    id_column: str = "SeriesInstanceUID",
) -> pd.DataFrame:
    """series_root/<id>/ を順に推論する。ids が無ければ series_root の下の全フォルダ。

    戻り値は id 列＋ラベルの列。読めなかったシリーズは陽性率で埋め、件数を表示する。
    """
    series_root = Path(series_root)
    if ids is None:
        ids = sorted(p.name for p in series_root.iterdir() if p.is_dir())
    rows, errors = [], []
    start = time.monotonic()
    for i, uid in enumerate(ids, 1):
        probs, err = predictor.predict_series_status(series_root / uid)
        rows.append(probs)
        if err:
            errors.append((uid, err))
        if i % 50 == 0 or i == len(ids):
            sec = time.monotonic() - start
            print(f"  {i}/{len(ids)} シリーズ（{sec:.0f}秒、1件 {sec / i:.2f}秒）", flush=True)
    preds = pd.DataFrame(np.asarray(rows).reshape(len(ids), -1), columns=predictor.labels)
    preds.insert(0, id_column, ids)
    if errors:
        print(f"読めなかったシリーズ {len(errors)} 件（陽性率で埋めた）:")
        for uid, err in errors[:10]:
            print(f"  {uid}: {err}")
    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        preds.to_csv(out, index=False)
        print(f"書き出しました: {out}（{len(preds)} 行）")
    return preds


def submission_columns(cfg: Config) -> list[str]:
    """提出の列の順番（train.csv・公式の gateway と同じ：13部位 → Aneurysm Present）。"""
    return [*cfg.location_labels, cfg.presence_label]


def kaggle_predict_fn(
    predictor: Predictor | EnsemblePredictor | Callable[[], Predictor | EnsemblePredictor],
    *,
    shared_dir: str | Path | None = None,
    series_timeout: float | None = 60.0,
    total_budget: float | None = 7.5 * 3600,
    clock: Callable[[], float] = time.monotonic,
    columns: list[str] | None = None,
):
    """Kaggle の評価用 API（kaggle_evaluation.rsna_inference_server）に渡す関数を作る。

    API（rsna_gateway.py）はシリーズのフォルダのパスを1つずつ渡し、ラベル名の列の1行の表を受け取る
    （列は名前で扱われ、SeriesInstanceUID の列は API が付ける）。1シリーズの制限は 30分。
    shared_dir を渡すと、API がシリーズのファイルを置く作業フォルダ（/kaggle/shared）を毎回消す（公式のデモと同じ）。
    既定では消さない：毎回消すと本番では時間切れになった。推論なしの診断用の提出で、消すほう（59232197）は
    5時間以上かかり、消さないほう（59232199）は 10分以内に終わった（2026-12-02）。本番ではファイルが mount で
    置かれて消えずに溜まり、毎回の rmtree が溜まった分を全部たどるため、と考えている。

    サーバーの起動前に時間のかかる処理をすると起動時間の制限にかかるので、predictor の代わりに
    Predictor を作る関数を渡すと、最初のシリーズが来たときに1回だけ作る（重みの読み込みを遅らせる）。

    columns：返す表の列の順番。**公式の評価指標は列を名前ではなく位置で突き合わせる**ので、
    提出では submission_columns(cfg)（train.csv と同じ「13部位 → Aneurysm Present」）を必ず渡す。
    None ならモデルのラベルの順（Aneurysm Present が先頭）のまま。提出 59250593 はこれで列が1つずれ、0.62 になった

    実行時間の制限を必ず守るため、時間の上限を2つ付ける（超えたら学習データの陽性率を返す）:
      series_timeout：1シリーズの推論（読み込み＋モデル）の秒数。重みの読み込みは含まない
      total_budget：この関数を作ってからの秒数。超えたら残りのシリーズは推論しない
    どちらも None なら上限なし。1シリーズの上限を超えた推論は止められないので、裏で走り終わるのを待たずに次へ進む
    """
    state: dict = {"skipped_timeout": 0, "skipped_budget": 0}
    start = clock()

    def get() -> Predictor | EnsemblePredictor:
        if "p" not in state:
            ready = isinstance(predictor, (Predictor, EnsemblePredictor))
            state["p"] = predictor if ready else predictor()
        return state["p"]

    def run_with_timeout(p: Predictor | EnsemblePredictor, path: Path) -> np.ndarray | None:
        if series_timeout is None:
            return p.predict_series(path).to_numpy()
        result: list[np.ndarray] = []
        th = threading.Thread(
            target=lambda: result.append(p.predict_series(path).to_numpy()), daemon=True
        )
        th.start()
        th.join(series_timeout)
        return result[0] if result else None

    def predict(series_path: str) -> pd.DataFrame:
        try:
            p = get()
            probs = None
            if total_budget is not None and clock() - start > total_budget:
                state["skipped_budget"] += 1
                if state["skipped_budget"] == 1:
                    print("全体の時間の上限を超えたので、残りは陽性率を返します", flush=True)
            else:
                probs = run_with_timeout(p, Path(series_path))
                if probs is None:
                    state["skipped_timeout"] += 1
                    print(
                        f"1シリーズの時間の上限（{series_timeout:.0f}秒）を超えました"
                        f"（{state['skipped_timeout']} 件目）: {Path(series_path).name}",
                        flush=True,
                    )
            if probs is None:
                probs = p.prior.copy()
        finally:
            if shared_dir is not None:
                shutil.rmtree(shared_dir, ignore_errors=True)
        out = pd.DataFrame([probs], columns=p.labels)
        return out if columns is None else out[columns]

    if columns is not None and len(set(columns)) != len(columns):
        raise ValueError(f"columns に重複があります: {columns}")
    predict.state = state  # 確認用（上限で飛ばした件数）
    return predict
