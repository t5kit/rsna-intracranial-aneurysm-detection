"""2.5D の 2D-CNN ＋ シリーズ全体での集約。

- 入力：前処理済みの (Z, S, S) uint8 ボリューム（rsna_aneurysm.preprocess で作る）
- 隣り合う3スライス（z-1, z, z+1）を3チャネルにして、timm の 2D-CNN でスライスごとの特徴を出す
- スライス方向に max / mean / attention で集約し、14ラベルのロジットを出す
- 既定ではシリーズ単位のラベルだけで学習する
- aux_slice_weight > 0 なら、localizer（動脈瘤のあるスライス）でスライスごとの補助の損失も足す
  （スライスの対応表は rsna_aneurysm.localizer で作る。推論はシリーズのヘッドだけを使う）
- fit に valid を渡すと、エポックごとに検証の loss とスコアを表示して history に残す

学習・推論は他のモデルと同じく fit(df, labels) / predict(df) の形で、train.run_cv から呼ばれる。
torch / timm が必要：`uv sync --extra train`
"""

from __future__ import annotations

import gc
import random
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from rsna_aneurysm.config import Config
from rsna_aneurysm.dataio.volume import select_indices

FLIP_DIM = {"z": 0, "h": 1, "w": 2}  # (Z, H, W) のどの次元が患者の左右か


def lr_swap_index(labels: list[str]) -> np.ndarray:
    """左右を入れ替えたときのラベルの並び（"Left X" と "Right X" を入れ替える）。"""
    idx = {label: i for i, label in enumerate(labels)}
    out = np.arange(len(labels))
    for label, i in idx.items():
        for a, b in (("Left ", "Right "), ("Right ", "Left ")):
            if label.startswith(a) and b + label[len(a) :] in idx:
                out[i] = idx[b + label[len(a) :]]
    return out


class VolumeDataset(Dataset):
    """slice_targets を渡すと (vol, y, スライスの正解 (Z, L), マスク) を返す。

    flip_prob > 0 なら、確率 flip_prob で患者の左右の軸（lr_axes、"w" / "h" / "z"）に沿って反転し、
    ラベル（シリーズとスライスの両方）の左右を swap の並びで入れ替える。軸が "" のシリーズは反転しない。
    rotate_deg > 0 なら、確率 rotate_prob で面内（H, W）を ±rotate_deg 度の範囲でランダムに回転する
    （全スライスで同じ角度。はみ出した所は 0。ラベルは変えない）。
    scale_range / shift_frac > 0 なら、確率 affine_prob で面内を拡大・縮小（1±scale_range 倍）し、
    上下左右に画像の幅の ±shift_frac だけずらす。回転と同時のときは 1回の補間でまとめて行う。
    intensity_prob > 0 なら、その確率でコントラスト（1±contrast 倍、平均のまわり）と明るさ（±brightness）を変える。
    """

    def __init__(
        self,
        paths: list[Path],
        targets: np.ndarray | None,
        slice_targets: list[np.ndarray | None] | None = None,
        *,
        flip_prob: float = 0.0,
        lr_axes: list[str] | None = None,
        swap: np.ndarray | None = None,
        rotate_deg: float = 0.0,
        rotate_prob: float = 0.5,
        scale_range: float = 0.0,
        shift_frac: float = 0.0,
        affine_prob: float = 0.5,
        contrast: float = 0.0,
        brightness: float = 0.0,
        intensity_prob: float = 0.0,
    ):
        self.paths = paths
        self.targets = targets
        self.slice_targets = slice_targets
        self.flip_prob = flip_prob
        self.lr_axes = lr_axes
        self.swap = swap
        self.rotate_deg = rotate_deg
        self.rotate_prob = rotate_prob
        self.scale_range = scale_range
        self.shift_frac = shift_frac
        self.affine_prob = affine_prob
        self.contrast = contrast
        self.brightness = brightness
        self.intensity_prob = intensity_prob

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        with np.load(self.paths[i]) as z:
            vol = torch.from_numpy(z["vol"].astype(np.float32) / 255.0)
        if self.targets is None:
            return vol
        y = self.targets[i].astype(np.float32)
        st, mask = None, 1.0
        if self.slice_targets is not None:
            st = self.slice_targets[i]
            if st is None:  # スライスの正解が分からない（陽性なのに対応が取れなかった）
                st, mask = np.zeros((vol.shape[0], len(y)), np.float32), 0.0
        axis = self.lr_axes[i] if self.lr_axes is not None else ""
        # torch の乱数はワーカーごとに別の種が入るので、numpy ではなく torch で引く
        if self.flip_prob > 0 and axis in FLIP_DIM and torch.rand(1).item() < self.flip_prob:
            vol = vol.flip(FLIP_DIM[axis])
            y = y[self.swap]
            if st is not None:
                st = st[:, self.swap]
                if axis == "z":
                    st = st[::-1]
        angle, scale, tx, ty = 0.0, 1.0, 0.0, 0.0
        if self.rotate_deg > 0 and torch.rand(1).item() < self.rotate_prob:
            angle = (torch.rand(1).item() * 2 - 1) * self.rotate_deg
        if (self.scale_range > 0 or self.shift_frac > 0) and torch.rand(
            1
        ).item() < self.affine_prob:
            u = torch.rand(3).tolist()
            scale = 1.0 + (u[0] * 2 - 1) * self.scale_range
            tx, ty = ((u[1] * 2 - 1) * self.shift_frac, (u[2] * 2 - 1) * self.shift_frac)
        if (angle, scale, tx, ty) != (0.0, 1.0, 0.0, 0.0):
            vol = affine_inplane(vol, angle, scale=scale, tx=tx, ty=ty)
        if self.intensity_prob > 0 and torch.rand(1).item() < self.intensity_prob:
            u = torch.rand(2).tolist()
            c = 1.0 + (u[0] * 2 - 1) * self.contrast
            b = (u[1] * 2 - 1) * self.brightness
            mean = vol.mean()
            vol = ((vol - mean) * c + mean + b).clamp(0.0, 1.0)
        y = torch.from_numpy(np.ascontiguousarray(y))
        if self.slice_targets is None:
            return vol, y
        return vol, y, torch.from_numpy(np.ascontiguousarray(st)), torch.tensor(mask)


def rotate_inplane(vol: torch.Tensor, angle_deg: float) -> torch.Tensor:
    """(Z, H, W) の各スライスを、中心のまわりに angle_deg 度だけ同じように回転する（双線形、外側は 0）。"""
    return affine_inplane(vol, angle_deg)


def affine_inplane(
    vol: torch.Tensor, angle_deg: float, *, scale: float = 1.0, tx: float = 0.0, ty: float = 0.0
) -> torch.Tensor:
    """(Z, H, W) の各スライスに同じ面内の変換をかける（双線形、外側は 0）。

    angle_deg 度の回転、scale 倍の拡大（1 より大きいと大きく写る）、画像の幅に対する割合 tx, ty のずらし。
    """
    t = torch.tensor(angle_deg * np.pi / 180.0)
    c, s = torch.cos(t).item() / scale, torch.sin(t).item() / scale
    # affine_grid の座標は -1〜1（幅 2）なので、幅に対する割合 tx は 2*tx になる
    theta = torch.tensor([[[c, -s, -2 * tx], [s, c, -2 * ty]]], dtype=vol.dtype)
    x = vol[None]  # (1, Z, H, W)：スライスをチャンネルとして扱う
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]


def slice_target(
    hits: list[tuple[int, int]],
    n_frames: int,
    n_slices: int,
    n_labels: int,
    radius: float,
    sigma: float = 0.0,
) -> np.ndarray:
    """localizer の（元のスライス番号, ラベル列）から、選んだ n_slices 枚ごとの正解 (Z, L) を作る。

    前処理と同じ select_indices で「選んだ各スライスが元の何番目か」を出す。
    sigma = 0（既定）：元の番号の差が (radius + 0.5) × 選ぶ間隔 以内（最低でも 0.5、つまり同じスライス）を 1 にする。
    sigma > 0：選んだ後のスライスの枚数で測った距離 d から exp(-d²/2σ²) のなめらかな正解にする（1・2・7位の形）。
    いちばん近いスライスは 1、3σ より遠いものは 0。複数あるときは大きいほう。radius は使わない。
    """
    sel = select_indices(n_frames, n_slices)
    step = (n_frames - 1) / (n_slices - 1) if n_slices > 1 else 1.0
    out = np.zeros((n_slices, n_labels), np.float32)
    for orig_idx, col in hits:
        dist = np.abs(sel - orig_idx)
        if sigma > 0:
            d = dist / max(
                step, 1.0
            )  # 選んだ後のスライスの枚数で測る（元が少なく重複するときは元の枚数）
            g = np.exp(-0.5 * (d / sigma) ** 2)
            g[d > 3 * sigma] = 0.0
            g[dist == dist.min()] = 1.0
            out[:, col] = np.maximum(out[:, col], g)
        else:
            tol = max((radius + 0.5) * step, 0.5)
            out[dist <= tol, col] = 1.0
    return out


POOLINGS = ("max", "mean", "attention", "gru", "transformer")
GRU_HIDDEN = 256
TF_DIM = 256  # transformer のときの特徴の次元
TF_LAYERS = 2
TF_HEADS = 4


def sinusoidal_positions(z: int, dim: int, device=None) -> torch.Tensor:
    """スライスの番号の位置の埋め込み (Z, dim)。スライスの枚数が変わっても使える。"""
    pos = torch.arange(z, device=device, dtype=torch.float32).unsqueeze(1)
    freq = torch.exp(
        torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-np.log(10000.0) / dim)
    )
    out = torch.zeros(z, dim, device=device)
    out[:, 0::2] = torch.sin(pos * freq)
    out[:, 1::2] = torch.cos(pos * freq)
    return out


class Net25D(nn.Module):
    def __init__(
        self, backbone: str, n_labels: int, *, pretrained: bool, pooling: str, aux: bool = False
    ):
        super().__init__()
        self.encoder = timm.create_model(backbone, pretrained=pretrained, num_classes=0, in_chans=3)
        cfg = self.encoder.pretrained_cfg or {}
        mean = cfg.get("mean", (0.485, 0.456, 0.406))
        std = cfg.get("std", (0.229, 0.224, 0.225))
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)
        n_feat = self.encoder.num_features
        if pooling not in POOLINGS:
            raise ValueError(f"未知の pooling: {pooling}（{' / '.join(POOLINGS)}）")
        self.pooling = pooling
        if pooling == "attention":
            self.attn = nn.Sequential(nn.Linear(n_feat, 128), nn.Tanh(), nn.Linear(128, 1))
        if pooling == "gru":
            # スライスの並び（上下の前後関係）を読む双方向 GRU。その出力を最大値でまとめる（6位の解法の形）。
            # スライスごとの補助ヘッドも GRU の出力（前後のスライスを見た特徴）から出す
            self.seq = nn.GRU(n_feat, GRU_HIDDEN, batch_first=True, bidirectional=True)
            n_feat = 2 * GRU_HIDDEN
        if pooling == "transformer":
            # スライス方向の Transformer（8位の解法の形）。全部のスライスどうしを見比べる。その出力を最大値でまとめる
            self.proj = nn.Sequential(nn.Linear(n_feat, TF_DIM), nn.LayerNorm(TF_DIM))
            layer = nn.TransformerEncoderLayer(
                TF_DIM,
                TF_HEADS,
                dim_feedforward=2 * TF_DIM,
                dropout=0.1,
                batch_first=True,
                norm_first=True,
            )
            self.seq = nn.TransformerEncoder(layer, TF_LAYERS, enable_nested_tensor=False)
            n_feat = TF_DIM
        self.head = nn.Linear(n_feat, n_labels)
        # スライスごとの補助ヘッド（aux のときだけ作る。無いときの重みの形は exp001 と同じ）
        self.slice_head = nn.Linear(n_feat, n_labels) if aux else None

    @staticmethod
    def to_25d(x: torch.Tensor) -> torch.Tensor:
        """(B, Z, H, W) → (B, Z, 3, H, W)。端のスライスは同じスライスで埋める。"""
        padded = torch.cat([x[:, :1], x, x[:, -1:]], dim=1)
        return torch.stack([padded[:, :-2], padded[:, 1:-1], padded[:, 2:]], dim=2)

    def forward(self, x: torch.Tensor, with_slices: bool = False):
        """シリーズのロジット (B, L)。with_slices なら (シリーズ, スライスごと (B, Z, L)) を返す。"""
        b, z = x.shape[:2]
        stack = self.to_25d(x).flatten(0, 1)  # (B*Z, 3, H, W)
        feats = self.encoder((stack - self.mean) / self.std).view(b, z, -1)
        if self.pooling == "gru":
            self.seq.flatten_parameters()  # DataParallel で重みが連続でなくなるのを直す（結果は同じ）
            feats, _ = self.seq(feats.float())
            pooled = feats.amax(dim=1)
        elif self.pooling == "transformer":
            # 半精度だと注意の計算があふれることがあるので、単精度で計算する
            with torch.autocast(device_type=feats.device.type, enabled=False):
                h = self.proj(feats.float())
                h = h + sinusoidal_positions(z, h.shape[-1], h.device)
                feats = self.seq(h)
            pooled = feats.amax(dim=1)
        elif self.pooling == "max":
            pooled = feats.amax(dim=1)
        elif self.pooling == "mean":
            pooled = feats.mean(dim=1)
        else:
            w = torch.softmax(self.attn(feats), dim=1)  # (B, Z, 1)
            pooled = (w * feats).sum(dim=1)
        logits = self.head(pooled)
        if with_slices:
            if self.slice_head is None:
                raise RuntimeError("aux=True で作ったモデルだけがスライスごとのロジットを出せます")
            return logits, self.slice_head(feats)
        return logits


def zoom_volumes(vols: np.ndarray, s: float) -> np.ndarray:
    """(B, Z, H, W) の uint8 を面内で s 倍にする（大きさは同じまま。拡大・縮小の TTA 用）。

    s > 1：真ん中を 1/s の大きさで切り出して広げる。s < 1：縮めて周りを 0 で埋める。s == 1 はそのまま。
    """
    if s == 1.0:
        return vols
    b, z, h, w = vols.shape
    x = torch.from_numpy(np.ascontiguousarray(vols)).float()
    if s > 1:
        ch, cw = round(h / s), round(w / s)
        y0, x0 = (h - ch) // 2, (w - cw) // 2
        x = x[..., y0 : y0 + ch, x0 : x0 + cw]
        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
    else:
        nh, nw = round(h * s), round(w * s)
        small = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)
        x = torch.zeros(b, z, h, w)
        y0, x0 = (h - nh) // 2, (w - nw) // 2
        x[..., y0 : y0 + nh, x0 : x0 + nw] = small
    return x.round().clamp(0, 255).to(torch.uint8).numpy()


def cpu_state(net: nn.Module) -> dict[str, torch.Tensor]:
    """重み（BatchNorm の平均・分散も）の CPU 上のコピー。"""
    return {k: v.detach().to("cpu", copy=True) for k, v in net.state_dict().items()}


def state_is_finite(net: nn.Module) -> bool:
    """重みと BatchNorm の平均・分散に NaN・無限大が無いか。"""
    return all(
        bool(torch.isfinite(v).all()) for v in net.state_dict().values() if v.is_floating_point()
    )


def resolve_checkpoint(pattern: str | Path) -> Path:
    """重みのファイルの場所。* や ** を含むなら glob で探し、ちょうど 1つ見つかることを確かめる。"""
    import glob

    pattern = str(pattern)
    if not any(c in pattern for c in "*?["):
        path = Path(pattern)
        if not path.exists():
            raise FileNotFoundError(f"重みのファイルがありません: {path}")
        return path
    found = sorted(glob.glob(pattern, recursive=True))
    if len(found) != 1:
        raise FileNotFoundError(
            f"重みのファイルが 1つに決まりません（{len(found)} 個）: {pattern} → {found[:5]}"
        )
    return Path(found[0])


def load_encoder_weights(net: Net25D, path: str | Path) -> int:
    """save した重みから encoder の部分だけを net に読み込む。読み込んだ数を返す（形が違えばエラー）。"""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    prefix = "encoder."
    sd = {k[len(prefix) :]: v for k, v in ckpt["state_dict"].items() if k.startswith(prefix)}
    if not sd:
        raise ValueError(f"encoder の重みがありません: {path}")
    net.encoder.load_state_dict(sd)  # strict：足りない・余る重みがあればエラー
    return len(sd)


def _proc_status_gb(keys: tuple[str, ...]) -> dict[str, float]:
    out = {}
    with open("/proc/self/status") as f:
        for line in f:
            k = line.split(":", 1)[0]
            if k in keys:
                out[k] = int(line.split()[1]) / 1024**2  # kB → GB
    return out


def release_memory() -> float | None:
    """断片化して OS に返されていないメモリを返す（glibc の malloc_trim）。返せた量（GB）。Linux 以外は None。

    学習の結果は変わらない。返せた量が大きければ、メモリが増える原因は断片化だと分かる。
    """
    import ctypes

    try:
        libc = ctypes.CDLL("libc.so.6")
        before = _proc_status_gb(("RssAnon",))["RssAnon"]
        libc.malloc_trim(0)
        return before - _proc_status_gb(("RssAnon",))["RssAnon"]
    except (OSError, KeyError, AttributeError):
        return None


def limit_malloc_arenas(n: int = 2) -> bool:
    """glibc がスレッドごとに作るメモリ領域（arena）の数を n までにする（mallopt の M_ARENA_MAX）。Linux 以外は False。

    DataParallel は forward のたびに GPU ごとの新しいスレッドを作る。スレッドごとに arena が増えて断片化し、
    学習中にメモリが増え続ける（2026-12-01 の診断で確認）。学習の結果は変わらない。
    すでにある arena には効かないので、スレッドを作る前（学習の最初）に呼ぶ。
    """
    import ctypes

    try:
        return bool(ctypes.CDLL("libc.so.6").mallopt(-8, n))  # -8 = M_ARENA_MAX
    except (OSError, AttributeError):
        return False


def available_memory_gb() -> float | None:
    """空きメモリ（/proc/meminfo の MemAvailable、GB）。Linux 以外は None。"""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024**2
    except (OSError, ValueError):
        pass
    return None


def should_stop_for_memory(prev_free: float | None, free: float | None, margin_gb: float) -> bool:
    """次のエポックでも今回と同じだけ空きが減ると、空きが margin_gb を下回るなら True。margin_gb が 0 なら使わない。"""
    if margin_gb <= 0 or prev_free is None or free is None:
        return False
    drop = max(prev_free - free, 0.0)
    return free - drop < margin_gb


def memory_info() -> str:
    """Linux なら空きメモリと、このプロセスのメモリの内訳（GB）。Kaggle で強制終了の原因を調べるため。

    内訳：通常（RssAnon、ヒープなど）・共有（RssShmem、DataLoader のワーカーから受け取るバッチ）・ファイル（RssFile）
    """
    try:
        info = {}
        with open("/proc/meminfo") as f:
            for line in f:
                key, value = line.split(":", 1)
                info[key] = int(value.split()[0]) / 1024**2  # kB → GB
        st = _proc_status_gb(("VmRSS", "RssAnon", "RssShmem", "RssFile"))
        return (
            f"空きメモリ {info['MemAvailable']:.1f}/{info['MemTotal']:.1f}GB、"
            f"このプロセス {st['VmRSS']:.1f}GB"
            f"（通常 {st.get('RssAnon', 0):.1f} / 共有 {st.get('RssShmem', 0):.1f}"
            f" / ファイル {st.get('RssFile', 0):.1f}）"
        )
    except (OSError, KeyError, ValueError):
        return ""


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class CNN25D:
    def __init__(
        self,
        *,
        volume_dir: str | Path,
        id_column: str = "SeriesInstanceUID",
        backbone: str = "efficientnet_b0",
        pretrained: bool = True,
        pooling: str = "max",
        epochs: int = 10,
        batch_size: int = 4,
        lr: float = 3e-4,
        weight_decay: float = 1e-2,
        num_workers: int = 2,
        pin_memory: bool = False,
        device: str = "auto",
        amp: bool = True,
        seed: int = 42,
        aux_slice_weight: float = 0.0,
        aux_radius: float = 1.0,
        aux_pos_weight: float = 1.0,
        aux_sigma: float = 0.0,
        flip_prob: float = 0.0,
        rotate_deg: float = 0.0,
        rotate_prob: float = 0.5,
        scale_range: float = 0.0,
        shift_frac: float = 0.0,
        affine_prob: float = 0.5,
        contrast: float = 0.0,
        brightness: float = 0.0,
        intensity_prob: float = 0.0,
        series_geometry: str | Path | None = None,
        localizer_slices: str | Path | None = None,
        presence_label: str | None = None,
        stop_free_gb: float = 0.0,
        grad_checkpointing: bool = False,
        init_encoder_from: str | Path | None = None,
        freeze_encoder: bool = False,
    ):
        self.volume_dir = Path(volume_dir)
        self.id_column = id_column
        self.backbone = backbone
        self.pretrained = pretrained
        self.pooling = pooling
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.num_workers = num_workers
        # 既定はオフ。exp006 では学習中に空きメモリが 1エポック約 1.8GB ずつ減った。
        # データの読み込みだけでは減らないことを確認済み（scripts/diag_memory.py）なので、
        # GPU 側で解放されないメモリ（ピン留めメモリのキャッシュなど）を疑って外している。結果は変わらない
        self.pin_memory = pin_memory
        self.amp = amp
        self.seed = seed
        self.aux_slice_weight = float(aux_slice_weight)
        self.aux_radius = float(aux_radius)
        # 補助の正解は陽性のマスがごく少ない（64枚×14列のうち数マス）ので、陽性の重みを上げられる
        self.aux_pos_weight = float(aux_pos_weight)
        # 補助の正解をなめらかにする幅（選んだ後のスライスの枚数）。0 なら今までどおり半径 aux_radius の 0/1
        self.aux_sigma = float(aux_sigma)
        self.flip_prob = float(flip_prob)  # 左右反転のデータ拡張（学習のときだけ）
        self.rotate_deg = float(rotate_deg)  # 面内の回転のデータ拡張（学習のときだけ）
        self.rotate_prob = float(rotate_prob)
        # 拡大・縮小、ずらし、コントラスト・明るさのデータ拡張（学習のときだけ。既定はすべてオフ）
        self.scale_range = float(scale_range)
        self.shift_frac = float(shift_frac)
        self.affine_prob = float(affine_prob)
        self.contrast = float(contrast)
        self.brightness = float(brightness)
        self.intensity_prob = float(intensity_prob)
        self.series_geometry = Path(series_geometry) if series_geometry else None
        self.localizer_slices = Path(localizer_slices) if localizer_slices else None
        self.presence_label = presence_label  # 補助の正解で、部位と同じスライスを陽性にする列
        self.history: list[dict] = []  # エポックごとの学習・検証の記録
        # メモリの安全装置（0 なら使わない）。学習中はメモリが 1エポックごとに増える（原因は未解明）。
        # 次のエポックで同じだけ減ると空きがこの GB を下回りそうなら、強制終了される前に学習を止めて、そこまでの重みを使う
        self.stop_free_gb = float(stop_free_gb)
        # GPU のメモリ節約（学習のときだけ）。途中の計算結果を捨てて逆伝播のときに計算し直す。
        # 計算は同じで遅くなるだけ（BatchNorm の移動平均だけは計算し直しのときにもう一度更新される）
        self.grad_checkpointing = bool(grad_checkpointing)
        # 2段階の学習：前に学習した重み（save したファイル、glob も可）から画像のモデル（encoder）だけを読み込む。
        # freeze_encoder なら encoder は学習しない（BatchNorm も固定）。pooling や頭の部分は新しく学習する
        self.init_encoder_from = str(init_encoder_from) if init_encoder_from else ""
        self.freeze_encoder = bool(freeze_encoder)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.labels: list[str] = []
        self.prior: np.ndarray | None = (
            None  # 前処理に失敗したシリーズに返す値（学習データの陽性率）
        )
        self.net: nn.Module | None = None
        self.n_fp32_retries = 0  # 半精度で NaN になり、単精度で計算し直したバッチの数

    @classmethod
    def from_config(cls, cfg: Config) -> CNN25D:
        from rsna_aneurysm.localizer import localizer_slices_path
        from rsna_aneurysm.preprocess import volume_dir

        params = dict(cfg["model"].get("params", {}) or {})
        if params.get("flip_prob", 0) > 0:
            from rsna_aneurysm.geometry import series_geometry_path

            params.setdefault("series_geometry", series_geometry_path(cfg))
        if params.get("aux_slice_weight", 0) > 0:
            params.setdefault("localizer_slices", localizer_slices_path(cfg))
            params.setdefault("presence_label", cfg.presence_label)
        return cls(volume_dir=volume_dir(cfg), id_column=cfg.id_column, **params)

    # --- 内部 ---
    def _paths(self, df: pd.DataFrame) -> tuple[list[Path], np.ndarray]:
        paths = [self.volume_dir / f"{uid}.npz" for uid in df[self.id_column]]
        exists = np.array([p.exists() for p in paths])
        return paths, exists

    def _slice_targets(self, df: pd.DataFrame, labels: list[str]) -> list[np.ndarray | None]:
        """シリーズごとのスライスの正解。陰性はすべて 0、陽性で対応が取れなければ None。"""
        if self.localizer_slices is None or not self.localizer_slices.exists():
            raise FileNotFoundError(
                f"localizer のスライス対応表がありません: {self.localizer_slices}\n"
                "先に `rsna-aneurysm localize-slices --exp ...` を実行してください"
            )
        table = pd.read_csv(self.localizer_slices)
        table = table[table["status"] == "ok"]
        col = {label: i for i, label in enumerate(labels)}
        presence = self.presence_label if self.presence_label in col else None
        hits: dict[str, list[tuple[int, int]]] = {}
        n_frames: dict[str, int] = {}
        for row in table.itertuples(index=False):
            if row.location not in col:
                continue
            idx = int(row.slice_index)
            hits.setdefault(row.SeriesInstanceUID, []).append((idx, col[row.location]))
            if presence is not None:
                hits[row.SeriesInstanceUID].append((idx, col[presence]))
            n_frames[row.SeriesInstanceUID] = int(row.n_frames)
        n_slices = self._n_slices()
        out: list[np.ndarray | None] = []
        positive = df[labels].to_numpy().max(axis=1) > 0
        for uid, pos in zip(df[self.id_column], positive, strict=True):
            if uid in hits:
                out.append(
                    slice_target(
                        hits[uid],
                        n_frames[uid],
                        n_slices,
                        len(labels),
                        self.aux_radius,
                        sigma=self.aux_sigma,
                    )
                )
            elif pos:
                out.append(None)
            else:
                out.append(np.zeros((n_slices, len(labels)), np.float32))
        n_missing = sum(t is None for t in out)
        print(
            f"  スライスの正解：陽性 {int(positive.sum())} 件のうち対応あり"
            f" {int(positive.sum()) - n_missing} 件（無いものは補助の損失から外す）"
        )
        return out

    def _lr_axes(self, df: pd.DataFrame) -> list[str]:
        if self.series_geometry is None or not self.series_geometry.exists():
            raise FileNotFoundError(
                f"シリーズの向きの表がありません: {self.series_geometry}\n"
                "先に `rsna-aneurysm series-geometry --exp ...` を実行してください"
            )
        geo = pd.read_csv(self.series_geometry, keep_default_na=False)
        axis = dict(zip(geo["SeriesInstanceUID"], geo["lr_axis"], strict=True))
        out = [axis.get(uid, "") for uid in df[self.id_column]]
        counts = pd.Series(out).replace("", "不明").value_counts().to_dict()
        print(f"  左右反転の軸（学習データ）: {counts}")
        return out

    def _n_slices(self) -> int:
        first = next(self.volume_dir.glob("*.npz"))
        with np.load(first) as z:
            return int(z["vol"].shape[0])

    def _loader(self, paths, targets, *, shuffle: bool, slice_targets=None, **aug) -> DataLoader:
        g = torch.Generator()
        g.manual_seed(self.seed)
        return DataLoader(
            VolumeDataset(paths, targets, slice_targets, **aug),
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory and self.device.type == "cuda",
            drop_last=shuffle and len(paths) > self.batch_size,
            generator=g,
        )

    def _amp(self):
        return torch.autocast(self.device.type, enabled=self.amp and self.device.type == "cuda")

    def _model(self) -> nn.Module:
        return self.net.module if isinstance(self.net, nn.DataParallel) else self.net

    # --- 学習・推論 ---
    def fit(
        self,
        df: pd.DataFrame,
        labels: list[str],
        valid: pd.DataFrame | None = None,
        score_fn: Callable[[pd.DataFrame, pd.DataFrame], float] | None = None,
    ) -> CNN25D:
        """valid を渡すと、エポックごとに検証の loss（と score_fn があればスコア）を出す。
        最後のエポックのモデルを使う（検証で選ぶと楽観的になるため）。"""
        seed_everything(self.seed)
        self.labels = list(labels)
        self.prior = df[labels].mean().to_numpy(dtype=np.float32)
        paths, exists = self._paths(df)
        if not exists.any():
            raise FileNotFoundError(
                f"前処理済みのボリュームがありません: {self.volume_dir}\n"
                "先に `rsna-aneurysm preprocess --exp ...` を実行してください"
            )
        if not exists.all():
            print(f"  前処理済みのボリュームが無いシリーズを除外: {(~exists).sum()} 件")
        paths = [p for p, e in zip(paths, exists, strict=True) if e]
        targets = df.loc[exists, labels].to_numpy(dtype=np.float32)
        aux = self.aux_slice_weight > 0
        slice_targets = None
        if aux:
            all_st = self._slice_targets(df, labels)
            slice_targets = [t for t, e in zip(all_st, exists, strict=True) if e]

        net = Net25D(
            self.backbone, len(labels), pretrained=self.pretrained, pooling=self.pooling, aux=aux
        )
        if self.init_encoder_from:
            path = resolve_checkpoint(self.init_encoder_from)
            n = load_encoder_weights(net, path)
            print(f"  画像のモデルの重みを読み込みました: {path}（{n} 個）", flush=True)
        if self.freeze_encoder:
            net.encoder.requires_grad_(False)  # 勾配を計算しないので、途中の結果も残らない
        if self.grad_checkpointing and not self.freeze_encoder:
            net.encoder.set_grad_checkpointing(True)
        net = net.to(self.device)
        if self.device.type == "cuda" and torch.cuda.device_count() > 1:
            limit_malloc_arenas()  # DataParallel のスレッドでメモリが断片化して増えるのを防ぐ
            net = nn.DataParallel(net)
        self.net = net

        aug = {}
        if self.flip_prob > 0:
            all_axes = self._lr_axes(df)
            aug = dict(
                flip_prob=self.flip_prob,
                lr_axes=[a for a, e in zip(all_axes, exists, strict=True) if e],
                swap=lr_swap_index(labels),
            )
        if self.rotate_deg > 0:
            aug.update(rotate_deg=self.rotate_deg, rotate_prob=self.rotate_prob)
        if self.scale_range > 0 or self.shift_frac > 0:
            aug.update(
                scale_range=self.scale_range,
                shift_frac=self.shift_frac,
                affine_prob=self.affine_prob,
            )
        if self.intensity_prob > 0:
            aug.update(
                contrast=self.contrast,
                brightness=self.brightness,
                intensity_prob=self.intensity_prob,
            )
        loader = self._loader(paths, targets, shuffle=True, slice_targets=slice_targets, **aug)
        aux_pw = torch.tensor(self.aux_pos_weight, device=self.device)
        params = [q for q in net.parameters() if q.requires_grad]
        opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=self.lr, total_steps=max(1, self.epochs * len(loader)), pct_start=0.1
        )
        scaler = torch.amp.GradScaler(enabled=self.amp and self.device.type == "cuda")
        prev_free = available_memory_gb()
        last_good = cpu_state(
            self._model()
        )  # 重みが NaN になったときに戻す先（直前のエポックの終わり）
        for epoch in range(self.epochs):
            net.train()
            if self.freeze_encoder:
                self._model().encoder.eval()  # BatchNorm の平均・分散も 1段目のまま使う
            start, total, total_aux, n = time.monotonic(), 0.0, 0.0, 0
            n_skipped = 0
            for batch in loader:
                x, y = (t.to(self.device, non_blocking=True) for t in batch[:2])
                opt.zero_grad(set_to_none=True)
                with self._amp():
                    if aux:
                        st, mask = (t.to(self.device, non_blocking=True) for t in batch[2:])
                        logits, slice_logits = net(x, with_slices=True)
                        loss = F.binary_cross_entropy_with_logits(logits.float(), y)
                        per = F.binary_cross_entropy_with_logits(
                            slice_logits.float(), st, reduction="none", pos_weight=aux_pw
                        ).mean(dim=(1, 2))
                        aux_loss = (per * mask).sum() / mask.sum().clamp(min=1.0)
                        loss = loss + self.aux_slice_weight * aux_loss
                    else:
                        loss = F.binary_cross_entropy_with_logits(net(x).float(), y)
                if not torch.isfinite(loss):  # 損失が NaN・無限大のバッチは重みを更新しない
                    n_skipped += 1
                    sched.step()
                    continue
                if aux:  # 飛ばしたバッチは平均に入れない（入れると表示が nan になる）
                    total_aux += aux_loss.item() * len(x)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                total += loss.item() * len(x)
                n += len(x)
            rec = {"epoch": epoch + 1, "train_loss": total / max(n, 1)}
            if aux:
                rec["train_aux_loss"] = total_aux / max(n, 1)
            if n_skipped:
                rec["skipped_batches"] = n_skipped
                print(f"  損失が NaN・無限大で飛ばしたバッチ: {n_skipped} 個", flush=True)
            if not state_is_finite(self._model()):
                # exp013 で 8エポック目に重み（BatchNorm の平均・分散を含む）が NaN になり、検証で止まった。
                # 直前のエポックの重みに戻して学習を終える（そこまでの結果は使える）
                self._model().load_state_dict(last_good)
                rec["stopped_for_nan"] = True
                self.history.append(rec)
                print(
                    f"  重みに NaN・無限大が出たので、{epoch} エポック目の終わりの重みに戻して学習を止めます",
                    flush=True,
                )
                break
            msg = f"  epoch {epoch + 1}/{self.epochs}: loss {rec['train_loss']:.4f}"
            if aux:
                msg += f"（補助 {rec['train_aux_loss']:.4f}）"
            if valid is not None:
                retries_before = self.n_fp32_retries
                pred = self.predict(valid, quiet=True)
                if self.n_fp32_retries > retries_before:
                    rec["fp32_retries"] = self.n_fp32_retries - retries_before
                    print(
                        f"  検証で半精度が NaN になり単精度で計算し直したバッチ: {rec['fp32_retries']} 個",
                        flush=True,
                    )
                y_va = valid[labels].astype(np.float32)
                p = pred.to_numpy().clip(1e-6, 1 - 1e-6)
                bce = -(y_va.to_numpy() * np.log(p) + (1 - y_va.to_numpy()) * np.log(1 - p))
                rec["valid_loss"] = float(bce.mean())
                msg += f" | 検証 loss {rec['valid_loss']:.4f}"
                if score_fn is not None:
                    rec["valid_score"] = float(score_fn(valid[labels], pred))
                    msg += f" スコア {rec['valid_score']:.4f}"
            rec["seconds"] = time.monotonic() - start
            self.history.append(rec)
            gc.collect()
            mem = memory_info()
            freed = release_memory()  # 断片化したメモリを OS に返す（結果は変わらない）
            if freed is not None:
                mem += f"、断片化から返した分 {freed:.1f}GB"
            print(msg + f"（{rec['seconds']:.0f}秒{'、' + mem if mem else ''}）", flush=True)
            free = available_memory_gb()
            if (
                should_stop_for_memory(prev_free, free, self.stop_free_gb)
                and epoch + 1 < self.epochs
            ):
                rec["stopped_for_memory"] = True
                print(
                    f"  メモリの空きが足りなくなりそうなので、{epoch + 1} エポックで学習を止めます"
                    f"（空き {free:.1f}GB、1エポックで {prev_free - free:.1f}GB 減った）",
                    flush=True,
                )
                break
            prev_free = free
            last_good = cpu_state(self._model())
        return self

    @torch.no_grad()
    def predict(self, df: pd.DataFrame, quiet: bool = False) -> pd.DataFrame:
        if self.net is None:
            raise RuntimeError("先に fit してください")
        paths, exists = self._paths(df)
        preds = np.tile(self.prior, (len(df), 1))
        if not exists.all() and not quiet:
            print(f"  前処理済みのボリュームが無いシリーズは陽性率で埋める: {(~exists).sum()} 件")
        if exists.any():
            self.net.eval()
            out = []
            loader = self._loader(
                [p for p, e in zip(paths, exists, strict=True) if e], None, shuffle=False
            )
            for x in loader:
                out.append(self._predict_batch(x))
            preds[exists] = np.concatenate(out)
        return pd.DataFrame(preds, index=df.index, columns=self.labels)

    def _predict_batch(self, x: torch.Tensor) -> np.ndarray:
        x = x.to(self.device)
        with self._amp():
            out = torch.sigmoid(self.net(x).float())
        if not torch.isfinite(out).all():
            # exp013 の 8エポック目：重みは正常なのに、半精度（fp16）で途中の値があふれて NaN になるシリーズがあった。
            # そのバッチだけ単精度（fp32）で計算し直す（あふれなければ結果はほぼ同じ）
            self.n_fp32_retries += 1
            with torch.autocast(self.device.type, enabled=False):
                out = torch.sigmoid(self.net(x.float()).float())
        return out.cpu().numpy()

    @torch.no_grad()
    def predict_volumes(self, vols: np.ndarray, lr_axes: list[str] | None = None) -> np.ndarray:
        """前処理と同じ形の uint8 ボリューム (B, Z, H, W) から確率 (B, L) を返す（DICOM から直接の推論用）。

        lr_axes（シリーズごとの左右の軸 "w" / "h" / "z"、不明は ""）を渡すと左右反転の TTA をする：
        反転したボリュームでも予測し、ラベルの左右を入れ替えて元の予測と平均する。軸が不明なシリーズはそのまま。
        """
        if self.net is None:
            raise RuntimeError("先に fit するか load してください")
        vols = np.asarray(vols)
        if vols.ndim != 4:
            raise ValueError(f"(B, Z, H, W) の配列が必要です: {vols.shape}")
        if lr_axes is not None and len(lr_axes) != len(vols):
            raise ValueError(
                f"lr_axes の数がボリュームの数と違います: {len(lr_axes)} != {len(vols)}"
            )
        self.net.eval()
        x = torch.from_numpy(vols.astype(np.float32) / 255.0)  # VolumeDataset と同じ変換
        out = np.concatenate(
            [
                self._predict_batch(x[i : i + self.batch_size])
                for i in range(0, len(x), self.batch_size)
            ]
        )
        if lr_axes is None:
            return out
        swap = lr_swap_index(self.labels)
        for axis, dim in FLIP_DIM.items():
            idx = [i for i, a in enumerate(lr_axes) if a == axis]
            if not idx:
                continue
            xf = x[idx].flip(dim + 1)  # +1 はバッチの次元の分
            flipped = np.concatenate(
                [
                    self._predict_batch(xf[i : i + self.batch_size])
                    for i in range(0, len(xf), self.batch_size)
                ]
            )
            out[idx] = (out[idx] + flipped[:, swap]) / 2
        return out

    @classmethod
    def load(cls, path: str | Path, *, device: str = "auto", batch_size: int = 4) -> CNN25D:
        """save した重みを読み込む（推論用。事前学習の重みはダウンロードしない）。"""
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
        model = cls(
            volume_dir=Path(path).parent,
            backbone=ckpt["backbone"],
            pretrained=False,
            pooling=ckpt["pooling"],
            batch_size=batch_size,
            device=device,
        )
        model.labels = list(ckpt["labels"])
        model.prior = np.asarray(ckpt["prior"], dtype=np.float32)
        model.history = list(ckpt.get("history", []))
        net = Net25D(
            model.backbone,
            len(model.labels),
            pretrained=False,
            pooling=model.pooling,
            aux=bool(ckpt.get("aux", False)),
        )
        net.load_state_dict(ckpt["state_dict"])
        model.net = net.to(model.device).eval()
        return model

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self._model().state_dict(),
                "labels": self.labels,
                "prior": self.prior,
                "backbone": self.backbone,
                "pooling": self.pooling,
                "aux": self.aux_slice_weight > 0,
                "history": self.history,
            },
            path,
        )
