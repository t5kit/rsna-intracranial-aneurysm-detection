"""メモリがたまる原因を調べる（Kaggle の CPU で実行する診断用。モデルは動かさない）。

学習と同じ DataLoader（exp006 の設定、fold 0 の学習データ）を3エポック回し、
メモリの内訳（空き・ファイルキャッシュ・共有メモリ・このプロセスの RSS）を記録する。
読み込みだけで空きが減り続けるならデータ側、減らなければ GPU / モデル側が原因。
"""

from __future__ import annotations

import gc
import subprocess
import sys
import time

from rsna_aneurysm.config import load_config
from rsna_aneurysm.dataio.tables import load_train_with_folds
from rsna_aneurysm.models.cnn25d import CNN25D, lr_swap_index


def meminfo() -> dict[str, float]:
    out = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            out[k] = int(v.split()[0]) / 1024**2
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS"):
                out["RSS"] = int(line.split()[1]) / 1024**2
    return out


def log(tag: str) -> None:
    m = meminfo()
    print(
        f"{tag}: 空き {m['MemAvailable']:.2f} | 未使用 {m['MemFree']:.2f} | キャッシュ {m['Cached']:.2f}"
        f" | 共有 {m['Shmem']:.2f} | このプロセス {m['RSS']:.2f} GB",
        flush=True,
    )


def main(exp: str, paths: str, epochs: int = 3) -> None:
    for cmd in (["df", "-h", "/kaggle/input", "/tmp", "/dev/shm", "/kaggle/working"],):
        print(subprocess.run(cmd, capture_output=True, text=True).stdout, flush=True)
    with open("/proc/mounts") as f:
        for line in f:
            if any(p in line for p in ("/kaggle/input", " /tmp ", "/dev/shm")):
                print("mount:", " ".join(line.split()[:3]))
    cfg = load_config(exp, paths=paths)
    labels = cfg.all_labels
    df = load_train_with_folds(cfg)
    tr, va = df[df["fold"] != 0], df[df["fold"] == 0]
    model = CNN25D.from_config(cfg)
    model.device = __import__("torch").device("cpu")
    paths_tr, exists = model._paths(tr)
    keep = [p for p, e in zip(paths_tr, exists, strict=True) if e]
    st = [t for t, e in zip(model._slice_targets(tr, labels), exists, strict=True) if e]
    axes = [a for a, e in zip(model._lr_axes(tr), exists, strict=True) if e]
    targets = tr.loc[exists, labels].to_numpy(dtype="float32")
    aug = dict(flip_prob=model.flip_prob, lr_axes=axes, swap=lr_swap_index(labels))
    log("開始")
    for epoch in range(epochs):
        start = time.monotonic()
        loader = model._loader(keep, targets, shuffle=True, slice_targets=st, **aug)
        for i, batch in enumerate(loader, 1):
            _ = float(batch[0].sum())
            if i % 300 == 0:
                log(f"  epoch {epoch + 1} 学習 {i}/{len(loader)}")
        log(f"epoch {epoch + 1} 学習の読み込み後（{time.monotonic() - start:.0f}秒）")
        paths_va, ex_va = model._paths(va)
        vloader = model._loader(
            [p for p, e in zip(paths_va, ex_va, strict=True) if e], None, shuffle=False
        )
        for x in vloader:
            _ = float(x.sum())
        log(f"epoch {epoch + 1} 検証の読み込み後")


def rss() -> str:
    from rsna_aneurysm.models.cnn25d import _proc_status_gb

    st = _proc_status_gb(("VmRSS", "RssAnon", "RssShmem"))
    return (
        f"このプロセス {st['VmRSS']:.2f}（通常 {st['RssAnon']:.2f} / 共有 {st['RssShmem']:.2f}）GB"
    )


def train_steps(exp: str, paths: str, steps: int = 200, arena_max: int | None = None) -> None:
    """CPU で本物のデータを使って学習を steps ステップずつ2回まわし、メモリの増え方を比べる。

    前半：ふつうに学習する。後半：1ステップごとに新しいスレッドの中で forward / backward する
    （DataParallel は GPU ごとにスレッドを作って forward する。それと同じ形）。
    後半だけ増えて malloc_trim で戻るなら、スレッドごとのメモリ領域（glibc の arena）の断片化が原因。
    arena_max を渡すと、最初に arena の数を制限して、スレッドの中だけでまわす（直し方の確認）。
    """
    import threading

    import torch
    import torch.nn.functional as F

    from rsna_aneurysm.models.cnn25d import Net25D, limit_malloc_arenas, release_memory

    phases = ("ふつう", "スレッド")
    if arena_max is not None:
        print(f"arena の数を {arena_max} までにする: {limit_malloc_arenas(arena_max)}", flush=True)
        phases = ("スレッド",)

    torch.set_num_threads(2)
    cfg = load_config(exp, paths=paths)
    labels = cfg.all_labels
    df = load_train_with_folds(cfg)
    tr = df[df["fold"] != 0]
    model = CNN25D.from_config(cfg)
    model.device = torch.device("cpu")
    model.batch_size = 2
    paths_tr, exists = model._paths(tr)
    keep = [p for p, e in zip(paths_tr, exists, strict=True) if e]
    st = [t for t, e in zip(model._slice_targets(tr, labels), exists, strict=True) if e]
    axes = [a for a, e in zip(model._lr_axes(tr), exists, strict=True) if e]
    targets = tr.loc[exists, labels].to_numpy(dtype="float32")
    aug = dict(flip_prob=model.flip_prob, lr_axes=axes, swap=lr_swap_index(labels))
    net = Net25D("efficientnet_b0", len(labels), pretrained=False, pooling="max", aux=True)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)

    def step(batch):
        x, y, s, m = batch
        logits, sl = net(x, with_slices=True)
        loss = F.binary_cross_entropy_with_logits(logits, y)
        loss = (
            loss
            + F.binary_cross_entropy_with_logits(sl, s, reduction="none")
            .mean(dim=(1, 2))
            .mul(m)
            .mean()
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return float(loss)

    print(f"開始: {rss()}", flush=True)
    for phase in phases:
        loader = model._loader(keep, targets, shuffle=True, slice_targets=st, **aug)
        start = time.monotonic()
        for i, batch in enumerate(loader, 1):
            if phase == "ふつう":
                step(batch)
            else:
                th = threading.Thread(target=step, args=(batch,))
                th.start()
                th.join()
            if i % 50 == 0:
                print(
                    f"  {phase} {i}/{steps}（{time.monotonic() - start:.0f}秒）: {rss()}",
                    flush=True,
                )
            if i >= steps:
                break
        del loader
        gc.collect()
        print(f"{phase} の後: {rss()}", flush=True)
        freed = release_memory()
        print(f"  malloc_trim で返した分 {freed:.2f}GB → {rss()}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--train":
        arena = int(sys.argv[5]) if len(sys.argv) > 5 else None
        train_steps(sys.argv[2], sys.argv[3], int(sys.argv[4]), arena)
    else:
        main(*sys.argv[1:3])
