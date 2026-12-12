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


@pytest.mark.parametrize("pooling", ["max", "mean", "attention", "gru", "transformer"])
def test_forward_shape(pooling):
    net = Net25D("resnet18", 14, pretrained=False, pooling=pooling)
    assert net(torch.rand(2, 4, 32, 32)).shape == (2, 14)


def test_gru_pooling_slice_logits():
    """gru のとき、スライスごとの補助ヘッドも GRU の出力（前後のスライスを見た特徴）から出る。"""
    net = Net25D("resnet18", 14, pretrained=False, pooling="gru", aux=True).eval()
    x = torch.rand(2, 5, 32, 32)
    logits, per_slice = net(x, with_slices=True)
    assert logits.shape == (2, 14) and per_slice.shape == (2, 5, 14)
    assert net.slice_head.in_features == 2 * net.seq.hidden_size
    # 最初のスライスだけ変えると、前後を読むので他のスライスの出力も変わる
    x2 = x.clone()
    x2[:, 0] = 0
    with torch.no_grad():
        _, a = net(x, with_slices=True)
        _, b = net(x2, with_slices=True)
    assert not torch.allclose(a[:, -1], b[:, -1])


def test_transformer_pooling_slice_logits():
    """transformer のとき、スライスごとの補助ヘッドも Transformer の出力から出て、離れたスライスも互いに影響する。"""
    net = Net25D("resnet18", 14, pretrained=False, pooling="transformer", aux=True).eval()
    x = torch.rand(2, 5, 32, 32)
    logits, per_slice = net(x, with_slices=True)
    assert logits.shape == (2, 14) and per_slice.shape == (2, 5, 14)
    x2 = x.clone()
    x2[:, 0] = 0
    with torch.no_grad():
        _, a = net(x, with_slices=True)
        _, b = net(x2, with_slices=True)
    assert not torch.allclose(a[:, -1], b[:, -1])
    # スライスの順番を入れ替えると結果が変わる（位置の埋め込みが効いている）
    with torch.no_grad():
        assert not torch.allclose(net(x), net(x.flip(1)))


def test_unknown_pooling_raises():
    with pytest.raises(ValueError):
        Net25D("resnet18", 14, pretrained=False, pooling="median")


@pytest.mark.parametrize("pooling", ["max", "gru", "transformer"])
def test_split_preprocessed_train_end_to_end(synthetic_data, labels, pooling):
    """偽の npz ボリューム → split → fold 0 だけ学習 → OOF とスコアと重みが出る（gru も保存・読み込みできる）。"""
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
                        "pooling": pooling,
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

    # 読み込み直した重みで、npz から OOF と同じ予測が出る（推論の土台）
    from rsna_aneurysm.models.cnn25d import CNN25D

    model = CNN25D.load(out_dir / "fold0.pt", device="cpu")
    assert model.labels == labels
    uids = oof["SeriesInstanceUID"].iloc[:5].tolist()
    vols = np.stack([np.load(vol_dir / f"{u}.npz")["vol"] for u in uids])
    np.testing.assert_allclose(model.predict_volumes(vols), oof[labels].iloc[:5], atol=1e-5)

    # DICOM のフォルダから直接推論できる（CLI）
    from dicom_fakes import write_series

    root = synthetic_data / "series"
    for i, u in enumerate(uids[:2]):
        write_series(root / u, n=6, shape=(40, 36), seed=i)
    sub = synthetic_data / "sub.csv"
    assert main(["predict", "--exp", str(exp), "--series-root", str(root), "--out", str(sub)]) == 0
    pred = pd.read_csv(sub)
    assert sorted(pred["SeriesInstanceUID"]) == sorted(uids[:2])
    assert ((pred[labels] >= 0) & (pred[labels] <= 1)).all().all()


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


def test_slice_target_maps_original_index_to_selected_slices():
    from rsna_aneurysm.models.cnn25d import slice_target

    # 元 9 枚 → 5 枚選ぶ（0,2,4,6,8）。元の 4 番目は選んだ後の 2 番目。前後 1 枚まで陽性
    t = slice_target([(4, 1)], n_frames=9, n_slices=5, n_labels=3, radius=1)
    assert t[:, 1].tolist() == [0, 1, 1, 1, 0] and t[:, [0, 2]].sum() == 0
    # 元が 2 枚しかない（重複して 4 枚に埋める）：元の 1 番目は後半 2 枚
    t = slice_target([(1, 0)], n_frames=2, n_slices=4, n_labels=1, radius=0)
    assert t[:, 0].tolist() == [0, 0, 1, 1]


def test_slice_target_gaussian():
    from rsna_aneurysm.models.cnn25d import slice_target

    # 元 21 枚 → 11 枚（間隔 2）。元の 10 番目は選んだ後の 5 番目。σ=1 枚
    t = slice_target([(10, 0)], n_frames=21, n_slices=11, n_labels=2, radius=1, sigma=1.0)
    col = t[:, 0]
    assert col[5] == 1.0 and t[:, 1].sum() == 0
    np.testing.assert_allclose(col[[4, 6]], np.exp(-0.5), rtol=1e-6)
    np.testing.assert_allclose(col[[3, 7]], np.exp(-2.0), rtol=1e-6)
    assert col[[0, 1, 9, 10]].sum() == 0  # 3σ より遠い
    # 選んだスライスの間にあるとき：いちばん近いスライスは 1。2 つ重なると大きいほう
    t = slice_target([(9, 0), (11, 0)], n_frames=21, n_slices=11, n_labels=1, radius=1, sigma=1.0)
    assert t[4, 0] == 1.0 and t[5, 0] == 1.0 and t.max() == 1.0
    # sigma=0 は今までどおり
    box = slice_target([(10, 0)], n_frames=21, n_slices=11, n_labels=1, radius=1)
    assert box[:, 0].tolist() == [0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0]


@pytest.mark.parametrize("aux_sigma", [0.0, 1.5])
def test_aux_slice_loss_and_valid_history(synthetic_data, labels, aux_sigma):
    """localizer の対応表を使う補助の損失と、エポックごとの検証の記録。"""
    df = pd.read_csv(synthetic_data / "raw" / "train.csv")
    vol_dir = synthetic_data / "processed" / "volumes_z4_s32"
    vol_dir.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for uid in df["SeriesInstanceUID"]:
        np.savez_compressed(vol_dir / f"{uid}.npz", vol=rng.integers(0, 256, (4, 32, 32), np.uint8))
    rows = [
        (uid, "x", label, 3, 10, "ok")
        for uid, flags in zip(df["SeriesInstanceUID"], df[labels[1:]].to_numpy(), strict=True)
        for label, flag in zip(labels[1:], flags, strict=True)
        if flag
    ]
    # 陽性の1件だけ対応が取れなかった想定にする
    rows[0] = (*rows[0][:5], "error")
    pd.DataFrame(
        rows,
        columns=[
            "SeriesInstanceUID",
            "SOPInstanceUID",
            "location",
            "slice_index",
            "n_frames",
            "status",
        ],
    ).to_csv(synthetic_data / "processed" / "localizer_slices.csv", index=False)

    axes = ["w", "z", ""] * (len(df) // 3 + 1)
    pd.DataFrame(
        {"SeriesInstanceUID": df["SeriesInstanceUID"], "lr_axis": axes[: len(df)], "status": "ok"}
    ).to_csv(synthetic_data / "processed" / "series_geometry.csv", index=False)
    exp = synthetic_data / "exp.yaml"
    params = {
        "backbone": "resnet18",
        "pretrained": False,
        "epochs": 2,
        "batch_size": 16,
        "num_workers": 0,
        "device": "cpu",
        "aux_slice_weight": 1.0,
        "aux_pos_weight": 50.0,
        "aux_sigma": aux_sigma,
        "flip_prob": 0.5,
    }
    exp.write_text(
        yaml.safe_dump(
            {
                "experiment": {"name": "t_aux"},
                "volume": {"n_slices": 4, "image_size": 32},
                "train": {"folds": [0]},
                "model": {"type": "cnn25d", "params": params},
            }
        )
    )
    assert main(["split"]) == 0
    assert main(["train", "--exp", str(exp), "--no-log"]) == 0
    out_dir = synthetic_data / "outputs" / "t_aux"
    metrics = json.loads((out_dir / "metrics.json").read_text())
    hist = metrics["history"]["0"]
    assert [h["epoch"] for h in hist] == [1, 2]
    assert all(
        {"train_loss", "train_aux_loss", "valid_loss", "valid_score"} <= set(h) for h in hist
    )
    ckpt = torch.load(out_dir / "fold0.pt", weights_only=False)
    assert ckpt["aux"] is True and "slice_head.weight" in ckpt["state_dict"]


def test_aux_requires_localizer_table(synthetic_data):
    df = pd.read_csv(synthetic_data / "raw" / "train.csv")
    vol_dir = synthetic_data / "processed" / "volumes_z4_s32"
    vol_dir.mkdir(parents=True)
    for uid in df["SeriesInstanceUID"]:
        np.savez_compressed(vol_dir / f"{uid}.npz", vol=np.zeros((4, 32, 32), np.uint8))
    exp = synthetic_data / "exp.yaml"
    exp.write_text(
        yaml.safe_dump(
            {
                "experiment": {"name": "t_aux_none"},
                "volume": {"n_slices": 4, "image_size": 32},
                "train": {"folds": [0]},
                "model": {
                    "type": "cnn25d",
                    "params": {
                        "backbone": "resnet18",
                        "pretrained": False,
                        "aux_slice_weight": 1.0,
                    },
                },
            }
        )
    )
    assert main(["split"]) == 0
    with pytest.raises(FileNotFoundError, match="localize-slices"):
        main(["train", "--exp", str(exp), "--no-log"])


def test_lr_swap_index(labels):
    from rsna_aneurysm.models.cnn25d import lr_swap_index

    swap = lr_swap_index(labels)
    swapped = [labels[i] for i in swap]
    for a, b in zip(labels, swapped, strict=True):
        if a.startswith("Left "):
            assert b == "Right " + a[5:]
        elif a.startswith("Right "):
            assert b == "Left " + a[6:]
        else:
            assert a == b  # Present、AComm、Basilar Tip などはそのまま
    assert sorted(swap.tolist()) == list(range(len(labels)))


@pytest.mark.parametrize(("axis", "dim"), [("w", 2), ("h", 1), ("z", 0)])
def test_flip_swaps_labels_along_lr_axis(tmp_path, axis, dim):
    from rsna_aneurysm.models.cnn25d import VolumeDataset

    vol = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)
    np.savez_compressed(tmp_path / "a.npz", vol=vol)
    y = np.array([[1, 0, 1]], np.float32)  # [Present, Left X, Right X] の想定 → 入れ替え
    st = np.array([[1, 1, 0], [0, 0, 0]], np.float32)  # 1枚目の Left
    swap = np.array([0, 2, 1])
    ds = VolumeDataset([tmp_path / "a.npz"], y, [st], flip_prob=1.0, lr_axes=[axis], swap=swap)
    v, yy, sst, mask = ds[0]
    np.testing.assert_allclose(v.numpy(), np.flip(vol, dim) / 255.0, rtol=1e-6)
    assert yy.tolist() == [1, 1, 0]
    expected = st[:, swap][::-1] if axis == "z" else st[:, swap]
    assert sst.tolist() == expected.tolist() and mask.item() == 1.0
    # 軸が分からないシリーズは反転しない
    ds = VolumeDataset([tmp_path / "a.npz"], y, [st], flip_prob=1.0, lr_axes=[""], swap=swap)
    assert ds[0][1].tolist() == [1, 0, 1]


def test_rotate_inplane():
    from rsna_aneurysm.models.cnn25d import rotate_inplane

    vol = torch.zeros(2, 9, 9)
    vol[:, 4, 6:] = 1.0  # 中心から右に伸びる線
    np.testing.assert_allclose(rotate_inplane(vol, 0.0).numpy(), vol.numpy(), atol=1e-6)
    r = rotate_inplane(vol, 90.0)
    assert r.shape == vol.shape
    # 90度回すと縦の線になり、全スライスで同じ。どちら向きでも中心の列に乗る
    assert r[0, :, 4].sum() > 2.5 and r[0, 4, 6:].sum() < 0.5
    np.testing.assert_allclose(r[0].numpy(), r[1].numpy())


def test_dataset_rotation_keeps_labels(tmp_path):
    from rsna_aneurysm.models.cnn25d import VolumeDataset

    vol = np.zeros((2, 16, 16), np.uint8)
    vol[:, 8, 10:] = 255
    np.savez_compressed(tmp_path / "a.npz", vol=vol)
    y = np.array([[1, 0, 1]], np.float32)
    ds = VolumeDataset([tmp_path / "a.npz"], y, rotate_deg=30.0, rotate_prob=1.0)
    torch.manual_seed(0)
    v, yy = ds[0]
    assert v.shape == (2, 16, 16) and yy.tolist() == [1, 0, 1]
    assert not np.allclose(v.numpy(), vol / 255.0)
    ds0 = VolumeDataset([tmp_path / "a.npz"], y, rotate_deg=30.0, rotate_prob=0.0)
    np.testing.assert_allclose(ds0[0][0].numpy(), vol / 255.0)


def test_affine_inplane_scale_and_shift():
    from rsna_aneurysm.models.cnn25d import affine_inplane

    vol = torch.zeros(1, 16, 16)
    vol[0, 6:10, 6:10] = 1.0  # 中心の 4×4 の四角
    np.testing.assert_allclose(affine_inplane(vol, 0.0).numpy(), vol.numpy(), atol=1e-6)
    big = affine_inplane(vol, 0.0, scale=2.0)
    small = affine_inplane(vol, 0.0, scale=0.5)
    assert big.sum() > 2.5 * vol.sum() and small.sum() < 0.5 * vol.sum()  # 面積は約 4倍・1/4
    # 幅の 1/4（4 画素）ずらすと四角の重心が 4 画素動く（向きはどちらでもよい）
    sh = affine_inplane(vol, 0.0, tx=0.25)
    cols = torch.arange(16, dtype=torch.float32)
    cx = lambda v: float((v[0].sum(0) * cols).sum() / v.sum())  # noqa: E731
    assert abs(abs(cx(sh) - cx(vol)) - 4.0) < 0.5
    rows_moved = affine_inplane(vol, 0.0, ty=0.25)[0].sum(1)
    assert not torch.allclose(rows_moved, vol[0].sum(1))


def test_dataset_scale_shift_intensity(tmp_path):
    from rsna_aneurysm.models.cnn25d import VolumeDataset

    rng = np.random.default_rng(0)
    vol = rng.integers(0, 256, (2, 16, 16), np.uint8)
    np.savez_compressed(tmp_path / "a.npz", vol=vol)
    y = np.array([[1, 0, 1]], np.float32)
    kw = dict(scale_range=0.2, shift_frac=0.1, contrast=0.3, brightness=0.1)
    ds = VolumeDataset([tmp_path / "a.npz"], y, affine_prob=1.0, intensity_prob=1.0, **kw)
    torch.manual_seed(0)
    v, yy = ds[0]
    assert v.shape == (2, 16, 16) and yy.tolist() == [1, 0, 1]
    assert not np.allclose(v.numpy(), vol / 255.0)
    assert float(v.min()) >= 0.0 and float(v.max()) <= 1.0
    # 確率 0 なら何もしない（既定の設定は今までと同じ結果）
    ds0 = VolumeDataset([tmp_path / "a.npz"], y, affine_prob=0.0, intensity_prob=0.0, **kw)
    np.testing.assert_allclose(ds0[0][0].numpy(), vol / 255.0)


def test_predict_volumes_flip_tta(tmp_path, labels):
    from rsna_aneurysm.models.cnn25d import CNN25D, lr_swap_index

    torch.manual_seed(0)
    model = CNN25D(volume_dir=tmp_path, backbone="resnet18", pretrained=False, device="cpu")
    model.labels = list(labels)
    model.net = Net25D("resnet18", len(labels), pretrained=False, pooling="max").eval()
    rng = np.random.default_rng(0)
    vols = rng.integers(0, 256, (4, 4, 32, 32), dtype=np.uint8)
    axes = ["w", "h", "z", ""]
    plain = model.predict_volumes(vols)
    tta = model.predict_volumes(vols, lr_axes=axes)
    swap = lr_swap_index(model.labels)
    for i, dim in enumerate([2, 1, 0]):  # (Z, H, W) の次元
        flipped = model.predict_volumes(np.ascontiguousarray(np.flip(vols[i : i + 1], dim + 1)))
        np.testing.assert_allclose(tta[i], (plain[i] + flipped[0][swap]) / 2, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(tta[3], plain[3])  # 軸が不明なら反転しない
    with pytest.raises(ValueError):
        model.predict_volumes(vols, lr_axes=["w"])


def test_should_stop_for_memory():
    from rsna_aneurysm.models.cnn25d import should_stop_for_memory

    assert not should_stop_for_memory(20.0, 17.0, 0.0)  # 0 なら使わない
    assert not should_stop_for_memory(20.0, 17.0, 3.0)  # 次も 3GB 減って 14GB、まだ余裕
    assert should_stop_for_memory(9.0, 5.0, 3.0)  # 次も 4GB 減ると 1GB
    assert not should_stop_for_memory(None, 5.0, 3.0)  # 測れないときは止めない


def test_grad_checkpointing_same_gradients():
    """勾配チェックポイントを使っても、出力と勾配は同じ（メモリを節約するだけ）。"""
    torch.manual_seed(0)
    x = torch.rand(1, 4, 32, 32)
    grads = []
    for ckpt in (False, True):
        torch.manual_seed(0)
        net = Net25D("efficientnet_b0", 3, pretrained=False, pooling="max")
        net.eval()  # BatchNorm の移動平均の二重更新と drop の影響を外して比べる
        if ckpt:
            net.encoder.set_grad_checkpointing(True)
        net(x).sum().backward()
        grads.append(net.head.weight.grad.clone())
        grads.append(next(net.encoder.parameters()).grad.clone())
    assert torch.allclose(grads[0], grads[2], atol=1e-5)
    assert torch.allclose(grads[1], grads[3], atol=1e-5)


def test_two_stage_frozen_encoder(synthetic_data):
    """1段目（max）の重みから encoder を読み込み、固定したまま 2段目（gru）を学習する。encoder は変わらない。"""
    df = pd.read_csv(synthetic_data / "raw" / "train.csv")
    vol_dir = synthetic_data / "processed" / "volumes_z4_s32"
    vol_dir.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for uid in df["SeriesInstanceUID"]:
        np.savez_compressed(vol_dir / f"{uid}.npz", vol=rng.integers(0, 256, (4, 32, 32), np.uint8))
    base = {
        "backbone": "resnet18",
        "pretrained": False,
        "epochs": 1,
        "batch_size": 16,
        "num_workers": 0,
        "device": "cpu",
    }

    def write(name, params):
        exp = synthetic_data / f"{name}.yaml"
        exp.write_text(
            yaml.safe_dump(
                {
                    "experiment": {"name": name},
                    "volume": {"n_slices": 4, "image_size": 32},
                    "train": {"folds": [0]},
                    "model": {"type": "cnn25d", "params": params},
                }
            )
        )
        return str(exp)

    assert main(["split"]) == 0
    assert main(["train", "--exp", write("stage1", {**base, "pooling": "max"}), "--no-log"]) == 0
    pattern = str(synthetic_data / "outputs" / "**" / "stage1" / "fold0.pt")
    stage2 = {
        **base,
        "pooling": "gru",
        "init_encoder_from": pattern,
        "freeze_encoder": True,
        "grad_checkpointing": True,  # 固定のときは使わない（警告やエラーにならない）
    }
    assert main(["train", "--exp", write("stage2", stage2), "--no-log"]) == 0
    s1 = torch.load(synthetic_data / "outputs" / "stage1" / "fold0.pt", weights_only=False)
    s2 = torch.load(synthetic_data / "outputs" / "stage2" / "fold0.pt", weights_only=False)
    enc = [k for k in s1["state_dict"] if k.startswith("encoder.")]
    assert enc and s2["pooling"] == "gru"
    for k in enc:  # BatchNorm の平均・分散も含めて変わらない
        assert torch.equal(s1["state_dict"][k], s2["state_dict"][k]), k
    assert "seq.weight_ih_l0" in s2["state_dict"]


def test_resolve_checkpoint(tmp_path):
    from rsna_aneurysm.models.cnn25d import resolve_checkpoint

    (tmp_path / "a" / "x").mkdir(parents=True)
    (tmp_path / "a" / "x" / "fold0.pt").write_bytes(b"")
    assert resolve_checkpoint(str(tmp_path / "**" / "fold0.pt")).name == "fold0.pt"
    with pytest.raises(FileNotFoundError):
        resolve_checkpoint(str(tmp_path / "**" / "fold1.pt"))
    with pytest.raises(FileNotFoundError):
        resolve_checkpoint(tmp_path / "none.pt")


def test_state_is_finite():
    from rsna_aneurysm.models.cnn25d import cpu_state, state_is_finite

    net = Net25D("resnet18", 3, pretrained=False, pooling="max")
    assert state_is_finite(net)
    saved = cpu_state(net)
    bn = next(m for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d))
    bn.running_var[0] = float("nan")  # BatchNorm の分散だけが壊れても見つける
    assert not state_is_finite(net)
    net.load_state_dict(saved)
    assert state_is_finite(net)


def test_fit_rolls_back_when_weights_become_nan(synthetic_data, labels, monkeypatch):
    """2エポック目の終わりに重みが NaN になったら、1エポック目の終わりの重みに戻して止まる。"""
    import rsna_aneurysm.models.cnn25d as m

    df = pd.read_csv(synthetic_data / "raw" / "train.csv")
    vol_dir = synthetic_data / "processed" / "volumes_z4_s32"
    vol_dir.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for uid in df["SeriesInstanceUID"]:
        np.savez_compressed(vol_dir / f"{uid}.npz", vol=rng.integers(0, 256, (4, 32, 32), np.uint8))
    model = m.CNN25D(
        volume_dir=vol_dir,
        backbone="resnet18",
        pretrained=False,
        epochs=3,
        batch_size=16,
        num_workers=0,
        device="cpu",
    )
    snapshots = []
    real_cpu_state = m.cpu_state

    def spy(net):
        st = real_cpu_state(net)
        snapshots.append(st)
        return st

    calls = {"n": 0}

    def fake_finite(net):
        calls["n"] += 1
        return calls["n"] != 2  # 2エポック目の終わりだけ「壊れた」とする

    monkeypatch.setattr(m, "cpu_state", spy)
    monkeypatch.setattr(m, "state_is_finite", fake_finite)
    model.fit(df, list(labels))
    assert [h["epoch"] for h in model.history] == [1, 2]
    assert model.history[-1].get("stopped_for_nan") is True
    after_epoch1 = snapshots[1]  # [0] は学習の前、[1] は 1エポック目の終わり
    for k, v in model._model().state_dict().items():
        assert torch.equal(v, after_epoch1[k]), k


def test_predict_batch_retries_in_fp32_when_nan(tmp_path):
    """半精度で NaN が出たバッチは、単精度で計算し直す（検証や推論が NaN で止まらない）。"""
    from rsna_aneurysm.models.cnn25d import CNN25D

    class FirstCallNaN(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            out = torch.zeros(len(x), 3)
            return out + float("nan") if self.calls == 1 else out

    model = CNN25D(volume_dir=tmp_path, backbone="resnet18", pretrained=False, device="cpu")
    model.net = FirstCallNaN()
    out = model._predict_batch(torch.rand(2, 4, 8, 8))
    assert np.isfinite(out).all() and out.shape == (2, 3)
    np.testing.assert_allclose(out, 0.5)
    assert model.n_fp32_retries == 1 and model.net.calls == 2
    model._predict_batch(torch.rand(2, 4, 8, 8))  # 正常なら計算し直さない
    assert model.n_fp32_retries == 1 and model.net.calls == 3


def test_zoom_volumes():
    """拡大・縮小の TTA：大きさと型はそのまま。1.0 は同じ、縮小は周りが 0、拡大は真ん中を広げる。"""
    from rsna_aneurysm.models.cnn25d import zoom_volumes

    rng = np.random.default_rng(0)
    vols = rng.integers(1, 256, (2, 3, 40, 40), dtype=np.uint8)
    assert zoom_volumes(vols, 1.0) is vols
    small = zoom_volumes(vols, 0.5)
    assert small.shape == vols.shape and small.dtype == np.uint8
    assert (small[..., :10, :] == 0).all() and (small[..., 10:30, 10:30] > 0).all()
    flat = np.full((1, 1, 40, 40), 7, np.uint8)
    flat[..., 10:30, 10:30] = 200
    big = zoom_volumes(flat, 2.0)
    assert big.shape == flat.shape and (big[..., 2:38, 2:38] == 200).all()
