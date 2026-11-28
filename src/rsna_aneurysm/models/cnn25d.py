"""2.5D の 2D-CNN ＋ シリーズ全体での集約。

- 入力：前処理済みの (Z, S, S) uint8 ボリューム（rsna_aneurysm.preprocess で作る）
- 隣り合う3スライス（z-1, z, z+1）を3チャネルにして、timm の 2D-CNN でスライスごとの特徴を出す
- スライス方向に max / mean / attention で集約し、14ラベルのロジットを出す
- シリーズ単位のラベルだけで学習する（スライス単位の位置情報はまだ使わない）

学習・推論は他のモデルと同じく fit(df, labels) / predict(df) の形で、train.run_cv から呼ばれる。
torch / timm が必要：`uv sync --extra train`
"""

from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from rsna_aneurysm.config import Config


class VolumeDataset(Dataset):
    def __init__(self, paths: list[Path], targets: np.ndarray | None):
        self.paths = paths
        self.targets = targets

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        with np.load(self.paths[i]) as z:
            vol = torch.from_numpy(z["vol"].astype(np.float32) / 255.0)
        if self.targets is None:
            return vol
        return vol, torch.from_numpy(self.targets[i].astype(np.float32))


class Net25D(nn.Module):
    def __init__(self, backbone: str, n_labels: int, *, pretrained: bool, pooling: str):
        super().__init__()
        self.encoder = timm.create_model(backbone, pretrained=pretrained, num_classes=0, in_chans=3)
        cfg = self.encoder.pretrained_cfg or {}
        mean = cfg.get("mean", (0.485, 0.456, 0.406))
        std = cfg.get("std", (0.229, 0.224, 0.225))
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)
        n_feat = self.encoder.num_features
        if pooling not in ("max", "mean", "attention"):
            raise ValueError(f"未知の pooling: {pooling}（max / mean / attention）")
        self.pooling = pooling
        if pooling == "attention":
            self.attn = nn.Sequential(nn.Linear(n_feat, 128), nn.Tanh(), nn.Linear(128, 1))
        self.head = nn.Linear(n_feat, n_labels)

    @staticmethod
    def to_25d(x: torch.Tensor) -> torch.Tensor:
        """(B, Z, H, W) → (B, Z, 3, H, W)。端のスライスは同じスライスで埋める。"""
        padded = torch.cat([x[:, :1], x, x[:, -1:]], dim=1)
        return torch.stack([padded[:, :-2], padded[:, 1:-1], padded[:, 2:]], dim=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, z = x.shape[:2]
        stack = self.to_25d(x).flatten(0, 1)  # (B*Z, 3, H, W)
        feats = self.encoder((stack - self.mean) / self.std).view(b, z, -1)
        if self.pooling == "max":
            pooled = feats.amax(dim=1)
        elif self.pooling == "mean":
            pooled = feats.mean(dim=1)
        else:
            w = torch.softmax(self.attn(feats), dim=1)  # (B, Z, 1)
            pooled = (w * feats).sum(dim=1)
        return self.head(pooled)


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
        device: str = "auto",
        amp: bool = True,
        seed: int = 42,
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
        self.amp = amp
        self.seed = seed
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.labels: list[str] = []
        self.prior: np.ndarray | None = (
            None  # 前処理に失敗したシリーズに返す値（学習データの陽性率）
        )
        self.net: nn.Module | None = None

    @classmethod
    def from_config(cls, cfg: Config) -> CNN25D:
        from rsna_aneurysm.preprocess import volume_dir

        params = dict(cfg["model"].get("params", {}) or {})
        return cls(volume_dir=volume_dir(cfg), id_column=cfg.id_column, **params)

    # --- 内部 ---
    def _paths(self, df: pd.DataFrame) -> tuple[list[Path], np.ndarray]:
        paths = [self.volume_dir / f"{uid}.npz" for uid in df[self.id_column]]
        exists = np.array([p.exists() for p in paths])
        return paths, exists

    def _loader(self, paths, targets, *, shuffle: bool) -> DataLoader:
        g = torch.Generator()
        g.manual_seed(self.seed)
        return DataLoader(
            VolumeDataset(paths, targets),
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=self.device.type == "cuda",
            drop_last=shuffle and len(paths) > self.batch_size,
            generator=g,
        )

    def _amp(self):
        return torch.autocast(self.device.type, enabled=self.amp and self.device.type == "cuda")

    def _model(self) -> nn.Module:
        return self.net.module if isinstance(self.net, nn.DataParallel) else self.net

    # --- 学習・推論 ---
    def fit(self, df: pd.DataFrame, labels: list[str]) -> CNN25D:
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

        net = Net25D(self.backbone, len(labels), pretrained=self.pretrained, pooling=self.pooling)
        net = net.to(self.device)
        if self.device.type == "cuda" and torch.cuda.device_count() > 1:
            net = nn.DataParallel(net)
        self.net = net

        loader = self._loader(paths, targets, shuffle=True)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=self.lr, total_steps=max(1, self.epochs * len(loader)), pct_start=0.1
        )
        scaler = torch.amp.GradScaler(enabled=self.amp and self.device.type == "cuda")
        for epoch in range(self.epochs):
            net.train()
            start, total, n = time.monotonic(), 0.0, 0
            for x, y in loader:
                x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with self._amp():
                    loss = F.binary_cross_entropy_with_logits(net(x).float(), y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                total += loss.item() * len(x)
                n += len(x)
            print(
                f"  epoch {epoch + 1}/{self.epochs}: loss {total / max(n, 1):.4f}"
                f"（{time.monotonic() - start:.0f}秒）"
            )
        return self

    @torch.no_grad()
    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.net is None:
            raise RuntimeError("先に fit してください")
        paths, exists = self._paths(df)
        preds = np.tile(self.prior, (len(df), 1))
        if not exists.all():
            print(f"  前処理済みのボリュームが無いシリーズは陽性率で埋める: {(~exists).sum()} 件")
        if exists.any():
            self.net.eval()
            out = []
            loader = self._loader(
                [p for p, e in zip(paths, exists, strict=True) if e], None, shuffle=False
            )
            for x in loader:
                with self._amp():
                    out.append(torch.sigmoid(self.net(x.to(self.device)).float()).cpu().numpy())
            preds[exists] = np.concatenate(out)
        return pd.DataFrame(preds, index=df.index, columns=self.labels)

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
            },
            path,
        )
