"""推論（predict.py）を偽のモデルと偽の DICOM で確かめる（torch なしで動く。実データは使わない）。"""

import time

import numpy as np
import pandas as pd
import pytest
import yaml
from dicom_fakes import write_series

from rsna_aneurysm import models
from rsna_aneurysm.cli import main
from rsna_aneurysm.config import load_config
from rsna_aneurysm.predict import (
    EnsemblePredictor,
    Predictor,
    build_ensemble,
    find_checkpoints,
    kaggle_predict_fn,
    run_predict,
)


class FakeModel:
    """ボリュームの平均の明るさ × scale を全ラベルの確率として返す。受け取った形を記録する。"""

    def __init__(self, labels, scale=1.0, prior=0.1):
        self.labels = list(labels)
        self.scale = scale
        self.prior = np.full(len(labels), prior)
        self.shapes = []

    def predict_volumes(self, vols):
        self.shapes.append(vols.shape)
        v = vols.reshape(len(vols), -1).mean(axis=1) / 255.0 * self.scale
        return np.repeat(v[:, None], len(self.labels), axis=1)

    @classmethod
    def load(cls, path, *, device="auto"):
        return cls(yaml.safe_load(open(path))["labels"])


def test_find_checkpoints(tmp_path, synthetic_data):
    cfg = load_config()
    d = tmp_path / "w"
    d.mkdir()
    for k in (1, 0):
        (d / f"fold{k}.pt").write_bytes(b"")
    (d / "other.pt").write_bytes(b"")
    assert [p.name for p in find_checkpoints(cfg, [d])] == ["fold0.pt", "fold1.pt"]
    assert [p.name for p in find_checkpoints(cfg, [str(d / "*.pt")])] == [
        "fold0.pt",
        "fold1.pt",
        "other.pt",
    ]
    assert find_checkpoints(cfg, [d / "other.pt"]) == [d / "other.pt"]
    with pytest.raises(FileNotFoundError, match="重み"):
        find_checkpoints(cfg)  # outputs/<実験名>/ に何も無い


def test_predictor_averages_models_and_falls_back_to_prior(tmp_path, labels):
    write_series(tmp_path / "ok", n=6, shape=(16, 20))
    (tmp_path / "empty").mkdir()
    a, b = FakeModel(labels, 1.0, prior=0.1), FakeModel(labels, 3.0, prior=0.3)
    pred = Predictor([a, b], n_slices=4, image_size=8)

    s = pred.predict_series(tmp_path / "ok")
    assert list(s.index) == labels
    assert a.shapes == [(1, 4, 8, 8)]  # 設定のスライス数・大きさで前処理してから渡す
    assert s.iloc[0] > 0 and np.allclose(s.to_numpy(), s.iloc[0])
    vol = np.full((4, 8, 8), 51, np.uint8)  # 明るさ 0.2
    np.testing.assert_allclose(pred.predict_volume(vol), 0.2 * (1 + 3) / 2)  # 2つの平均

    probs, err = pred.predict_series_status(tmp_path / "empty")
    assert "ValueError" in err
    np.testing.assert_allclose(probs, 0.2)  # 読めなければ陽性率（モデルの平均）


def test_predictor_rejects_mismatched_labels(labels):
    with pytest.raises(ValueError, match="ラベル"):
        Predictor([FakeModel(labels), FakeModel(labels[::-1])], n_slices=4, image_size=8)


def test_run_predict_writes_csv(tmp_path, labels):
    root = tmp_path / "series"
    for uid in ("b.2", "a.1"):
        write_series(root / uid, n=5)
    (root / "c.3").mkdir()  # 壊れたシリーズ
    pred = Predictor([FakeModel(labels)], n_slices=4, image_size=8)
    out = tmp_path / "sub.csv"
    df = run_predict(pred, root, out=out)
    saved = pd.read_csv(out)
    assert saved["SeriesInstanceUID"].tolist() == ["a.1", "b.2", "c.3"]
    assert list(saved.columns) == ["SeriesInstanceUID", *labels]
    np.testing.assert_allclose(saved[labels].to_numpy(), df[labels].to_numpy())
    np.testing.assert_allclose(saved.loc[2, labels].to_numpy(dtype=float), 0.1)

    only = run_predict(pred, root, ids=["b.2"])
    assert only["SeriesInstanceUID"].tolist() == ["b.2"]


def test_kaggle_predict_fn_returns_one_row_and_cleans_shared(tmp_path, labels):
    write_series(tmp_path / "s", n=5)
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "x.dcm").write_bytes(b"")
    fn = kaggle_predict_fn(
        Predictor([FakeModel(labels)], n_slices=4, image_size=8), shared_dir=shared
    )
    out = fn(str(tmp_path / "s"))
    assert out.shape == (1, len(labels)) and list(out.columns) == labels
    assert not shared.exists()


def test_kaggle_predict_fn_keeps_shared_by_default(tmp_path, labels):
    """既定では作業フォルダを消さない（毎回消すと本番で時間切れになったため）。"""
    write_series(tmp_path / "s", n=5)
    fn = kaggle_predict_fn(Predictor([FakeModel(labels)], n_slices=4, image_size=8))
    fn(str(tmp_path / "s"))
    assert (tmp_path / "s").exists()


def test_cli_predict_fold_scores_against_truth(synthetic_data, labels, monkeypatch, capsys):
    """--fold で train の1 fold を DICOM から推論し、正解と比べたスコアを出す。"""
    monkeypatch.setitem(models.MODELS, "fake", FakeModel)
    exp = synthetic_data / "exp.yaml"
    exp.write_text(
        yaml.safe_dump(
            {
                "experiment": {"name": "t_pred"},
                "volume": {"n_slices": 4, "image_size": 8},
                "model": {"type": "fake"},
            }
        )
    )
    ckpt = synthetic_data / "w" / "fold0.pt"
    ckpt.parent.mkdir()
    ckpt.write_text(yaml.safe_dump({"labels": labels}))
    assert main(["split"]) == 0
    folds = pd.read_csv(synthetic_data / "processed" / "folds.csv")
    uids = folds.loc[folds["fold"] == 0, "SeriesInstanceUID"].tolist()
    root = synthetic_data / "series"
    for i, uid in enumerate(uids[:-2]):  # 2件は DICOM が無い（陽性率で埋まる）
        write_series(root / uid, n=4, shape=(8, 8), seed=i)

    args = ["predict", "--exp", str(exp), "--series-root", str(root), "--checkpoints", str(ckpt)]
    assert main([*args, "--fold", "0"]) == 0
    assert "スコア" in capsys.readouterr().out
    out = pd.read_csv(synthetic_data / "outputs" / "t_pred" / "predict_fold0.csv")
    assert out["SeriesInstanceUID"].tolist() == uids

    assert main([*args, "--limit", "3", "--out", str(synthetic_data / "sub.csv")]) == 0
    assert len(pd.read_csv(synthetic_data / "sub.csv")) == 3


def test_kaggle_predict_fn_builds_predictor_lazily_once(tmp_path, labels):
    write_series(tmp_path / "s", n=5)
    calls = []

    def factory():
        calls.append(1)
        return Predictor([FakeModel(labels)], n_slices=4, image_size=8)

    fn = kaggle_predict_fn(factory, shared_dir=None)
    assert calls == []  # 作っただけでは読み込まない（起動時間の制限のため）
    fn(str(tmp_path / "s"))
    fn(str(tmp_path / "s"))
    assert calls == [1]


class SlowModel(FakeModel):
    def predict_volumes(self, vols):
        time.sleep(1.0)
        return super().predict_volumes(vols)


def test_kaggle_predict_fn_series_timeout_returns_prior(tmp_path, labels):
    write_series(tmp_path / "s", n=5)
    fn = kaggle_predict_fn(
        Predictor([SlowModel(labels, prior=0.3)], n_slices=4, image_size=8),
        shared_dir=None,
        series_timeout=0.2,
    )
    t = time.monotonic()
    out = fn(str(tmp_path / "s"))
    assert time.monotonic() - t < 0.9  # 待ち続けない
    np.testing.assert_allclose(out.to_numpy(), 0.3)
    assert fn.state["skipped_timeout"] == 1


def test_kaggle_predict_fn_total_budget_skips_rest(tmp_path, labels):
    write_series(tmp_path / "s", n=5)
    now = [0.0]
    model = FakeModel(labels, prior=0.3)
    fn = kaggle_predict_fn(
        Predictor([model], n_slices=4, image_size=8),
        shared_dir=None,
        total_budget=100,
        clock=lambda: now[0],
    )
    first = fn(str(tmp_path / "s"))
    assert not np.allclose(first.to_numpy(), 0.3) and len(model.shapes) == 1
    now[0] = 101
    out = fn(str(tmp_path / "s"))
    np.testing.assert_allclose(out.to_numpy(), 0.3)
    assert len(model.shapes) == 1  # 推論していない
    assert fn.state["skipped_budget"] == 1


def test_predictor_applies_crop(tmp_path, labels):
    """Predictor は学習の前処理と同じ切り出しをしてからモデルに渡す。"""
    from rsna_aneurysm.dataio.volume import load_volume

    write_series(tmp_path / "s", n=6, shape=(40, 40))
    crop = (0.25, 0.75, 0.25, 0.75)
    model = FakeModel(labels)
    pred = Predictor([model], n_slices=4, image_size=8, crop=crop)
    s = pred.predict_series(tmp_path / "s")
    vol, _ = load_volume(tmp_path / "s", n_slices=4, image_size=8, crop=crop)
    np.testing.assert_allclose(s.iloc[0], vol.mean() / 255.0)


class TTAModel(FakeModel):
    """lr_axes を受け取れるモデル。受け取った軸を記録する。"""

    def __init__(self, labels):
        super().__init__(labels)
        self.axes = []

    def predict_volumes(self, vols, lr_axes=None):
        self.axes.append(lr_axes)
        return super().predict_volumes(vols)


@pytest.mark.parametrize("tta", [False, True])
def test_predictor_passes_lr_axis_only_with_tta(tmp_path, labels, tta):
    write_series(tmp_path / "s", n=5)
    model = TTAModel(labels)
    Predictor([model], n_slices=4, image_size=8, tta_flip=tta).predict_series(tmp_path / "s")
    assert model.axes == ([["w"]] if tta else [None])  # 偽の DICOM は軸位断なので左右は横方向


def test_predictor_tta_from_config(labels):
    from rsna_aneurysm.predict import Predictor as P

    cfg = load_config("configs/exp/exp009_cnn25d_crop_rot25.yaml")
    assert bool((cfg.get("predict") or {}).get("tta_flip", False)) is True
    assert P([FakeModel(labels)], n_slices=4, image_size=8).tta_flip is False


OFFICIAL_ORDER = [  # 公式の gateway（rsna_gateway.py の LABEL_COLS）と train.csv の列の順番
    "Left Infraclinoid Internal Carotid Artery",
    "Right Infraclinoid Internal Carotid Artery",
    "Left Supraclinoid Internal Carotid Artery",
    "Right Supraclinoid Internal Carotid Artery",
    "Left Middle Cerebral Artery",
    "Right Middle Cerebral Artery",
    "Anterior Communicating Artery",
    "Left Anterior Cerebral Artery",
    "Right Anterior Cerebral Artery",
    "Left Posterior Communicating Artery",
    "Right Posterior Communicating Artery",
    "Basilar Tip",
    "Other Posterior Circulation",
    "Aneurysm Present",
]


def test_submission_columns_match_official_order():
    from rsna_aneurysm.predict import submission_columns

    assert submission_columns(load_config()) == OFFICIAL_ORDER


def test_kaggle_predict_fn_reorders_columns(tmp_path, labels):
    """公式の評価指標は列を位置で突き合わせるので、指定した順番で返す。"""
    write_series(tmp_path / "s", n=5)
    model = FakeModel(labels)
    model.predict_volumes = lambda vols: np.arange(len(labels), dtype=float)[None]  # 列ごとに違う値
    fn = kaggle_predict_fn(Predictor([model], n_slices=4, image_size=8), columns=OFFICIAL_ORDER)
    out = fn(str(tmp_path / "s"))
    assert list(out.columns) == OFFICIAL_ORDER
    for c in OFFICIAL_ORDER:  # 値は名前どおりに付いたまま
        assert out[c].iloc[0] == labels.index(c)


def test_predictor_model_weights(tmp_path, labels):
    write_series(tmp_path / "s", n=6, shape=(16, 20))
    a, b = FakeModel(labels, 1.0, prior=0.1), FakeModel(labels, 3.0, prior=0.3)
    pa = Predictor([a], n_slices=4, image_size=8).predict_series(tmp_path / "s")
    pred = Predictor([a, b], n_slices=4, image_size=8, model_weights=[3, 1])
    np.testing.assert_allclose(pred.predict_series(tmp_path / "s"), pa * (3 + 3) / 4)
    np.testing.assert_allclose(pred.prior, 0.15)
    assert pred.total_weight == 4
    with pytest.raises(ValueError, match="model_weights"):
        Predictor([a, b], n_slices=4, image_size=8, model_weights=[1])


def test_predictor_tta_scales(tmp_path, labels, monkeypatch):
    """倍率ごとに拡大・縮小したボリュームで予測し、平均する。1.0 だけなら今までと同じ。"""
    import rsna_aneurysm.predict as pr

    calls = []

    def fake_zoom(vols, s):  # 倍率を記録し、明るさを倍率に比例させた偽の拡大・縮小
        calls.append(s)
        return np.clip(vols.astype(np.float64) * s, 0, 255).astype(np.uint8)

    monkeypatch.setattr(pr, "_zoom", fake_zoom)
    write_series(tmp_path / "s", n=6, shape=(16, 20))
    m = FakeModel(labels)
    base = Predictor([m], n_slices=4, image_size=8).predict_series(tmp_path / "s")
    assert calls == []
    same = Predictor([m], n_slices=4, image_size=8, tta_scales=[1.0])
    np.testing.assert_allclose(same.predict_series(tmp_path / "s"), base)
    tta = Predictor([m], n_slices=4, image_size=8, tta_scales=[1.0, 0.5])
    got = tta.predict_series(tmp_path / "s")
    assert calls == [0.5]
    assert np.all(got < base) and np.all(got > base * 0.5)
    with pytest.raises(ValueError, match="tta_scales"):
        Predictor([m], n_slices=4, image_size=8, tta_scales=[0.0])


def test_ensemble_predictor_weights_and_settings(tmp_path, labels):
    """前処理の違う Predictor を、中のモデルの重みの合計で平均する。"""
    write_series(tmp_path / "s", n=6, shape=(16, 20))
    a, b = FakeModel(labels, 1.0, prior=0.1), FakeModel(labels, 1.0, prior=0.3)
    p4 = Predictor([a], n_slices=4, image_size=8, model_weights=[0.8])
    p6 = Predictor([b], n_slices=6, image_size=12, model_weights=[0.2])
    ens = EnsemblePredictor([p4, p6])
    want = 0.8 * p4.predict_series(tmp_path / "s") + 0.2 * p6.predict_series(tmp_path / "s")
    np.testing.assert_allclose(ens.predict_series(tmp_path / "s"), want)
    np.testing.assert_allclose(ens.prior, 0.14)
    assert a.shapes[-1] == (1, 4, 8, 8) and b.shapes[-1] == (1, 6, 12, 12)

    (tmp_path / "empty").mkdir()
    probs, err = ens.predict_series_status(tmp_path / "empty")
    np.testing.assert_allclose(probs, ens.prior)
    assert err

    with pytest.raises(ValueError, match="ラベル"):
        EnsemblePredictor([p4, Predictor([FakeModel(labels[::-1])], n_slices=4, image_size=8)])


def test_build_ensemble_groups_by_volume_settings(tmp_path, labels, monkeypatch):
    monkeypatch.setitem(models.MODELS, "fake", FakeModel)

    def make(name, n_slices, n_folds):
        exp = tmp_path / f"{name}.yaml"
        exp.write_text(
            yaml.safe_dump(
                {
                    "experiment": {"name": name},
                    "volume": {"n_slices": n_slices, "image_size": 8},
                    "model": {"type": "fake"},
                }
            )
        )
        d = tmp_path / name
        d.mkdir()
        for k in range(n_folds):
            (d / f"fold{k}.pt").write_text(yaml.safe_dump({"labels": labels}))
        return load_config(exp), [d]

    a, b, c = make("a", 4, 2), make("b", 4, 2), make("c", 6, 3)
    same = build_ensemble([(*a, 1.0), (*b, 1.0)])
    assert isinstance(same, Predictor) and len(same.models) == 4
    assert same.model_weights == [0.5] * 4

    assert same.tta_scales == (1.0,)
    zoomed = build_ensemble([(*a, 1.0), (*b, 1.0)], tta_scales=[1.0, 0.9, 1.1])
    assert isinstance(zoomed, Predictor) and zoomed.tta_scales == (1.0, 0.9, 1.1)

    ens = build_ensemble([(*a, 0.4), (*b, 0.4), (*c, 0.2)])
    assert isinstance(ens, EnsemblePredictor)
    assert [len(p.models) for p in ens.predictors] == [4, 3]
    np.testing.assert_allclose(ens.weights, [0.8, 0.2])
    np.testing.assert_allclose(ens.predictors[1].model_weights, [0.2 / 3] * 3)
    with pytest.raises(ValueError, match="重み"):
        build_ensemble([(*a, 0.0)])


def test_kaggle_predict_fn_accepts_ensemble(tmp_path, labels):
    write_series(tmp_path / "s", n=5)
    ens = EnsemblePredictor(
        [
            Predictor([FakeModel(labels)], n_slices=4, image_size=8),
            Predictor([FakeModel(labels)], n_slices=6, image_size=8),
        ]
    )
    fn = kaggle_predict_fn(ens, columns=OFFICIAL_ORDER)
    out = fn(str(tmp_path / "s"))
    assert list(out.columns) == OFFICIAL_ORDER and len(out) == 1
