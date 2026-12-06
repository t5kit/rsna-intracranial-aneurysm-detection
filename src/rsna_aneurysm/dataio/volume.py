"""1シリーズ分の DICOM を、スライスの位置順に並んだボリュームとして読む。

- まず全ファイルのヘッダーだけを読み（stop_before_pixels）、スライスの位置で並べる
- 位置の順に等間隔で n_slices 枚を選び、その画素だけを読む（全スライスは読まない）
- マルチフレーム（1ファイルに複数スライス）にも対応する
- 並べ方の優先順位：ImagePositionPatient をスライスの法線に射影した値 → InstanceNumber → ファイル名
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pydicom
from scipy import ndimage


@dataclass
class Frame:
    """並べ替えの単位（シングルフレームなら1ファイル、マルチフレームなら1フレーム）。"""

    path: Path
    frame_index: int | None  # マルチフレームのときのフレーム番号
    position: np.ndarray | None  # ImagePositionPatient
    orientation: np.ndarray | None  # ImageOrientationPatient（6要素）
    instance_number: int | None
    sop_uid: str | None = None  # SOPInstanceUID（マルチフレームでは全フレーム共通）


def _float_array(value, n: int) -> np.ndarray | None:
    try:
        arr = np.asarray([float(v) for v in value], dtype=np.float64)
    except (TypeError, ValueError):
        return None
    return arr if arr.shape == (n,) else None


def _per_frame_geometry(ds, i: int) -> tuple[np.ndarray | None, np.ndarray | None]:
    """マルチフレームの i 番目のフレームの位置と向き。無ければ None。"""
    pos = ori = None
    try:
        item = ds.PerFrameFunctionalGroupsSequence[i]
        pos = _float_array(item.PlanePositionSequence[0].ImagePositionPatient, 3)
    except (AttributeError, IndexError):
        pass
    for seq_name in ("PerFrameFunctionalGroupsSequence", "SharedFunctionalGroupsSequence"):
        try:
            seq = getattr(ds, seq_name)
            item = seq[i] if seq_name.startswith("PerFrame") else seq[0]
            ori = _float_array(item.PlaneOrientationSequence[0].ImageOrientationPatient, 6)
        except (AttributeError, IndexError):
            continue
        if ori is not None:
            break
    return pos, ori


def _frames_from_file(path: Path) -> tuple[list[Frame], str | None]:
    """1ファイルのヘッダーから Frame を作る。読めなければ ([], エラー内容)。"""
    try:
        ds = pydicom.dcmread(path, stop_before_pixels=True)
    except Exception as e:  # 壊れたファイルは飛ばす
        return [], f"{path.name}: {type(e).__name__}"
    n_frames = int(getattr(ds, "NumberOfFrames", 1) or 1)
    inst = getattr(ds, "InstanceNumber", None)
    inst = int(inst) if inst not in (None, "") else None
    sop = str(getattr(ds, "SOPInstanceUID", "")) or None
    if n_frames == 1:
        frame = Frame(
            path=path,
            frame_index=None,
            position=_float_array(getattr(ds, "ImagePositionPatient", None), 3),
            orientation=_float_array(getattr(ds, "ImageOrientationPatient", None), 6),
            instance_number=inst,
            sop_uid=sop,
        )
        return [frame], None
    top_ori = _float_array(getattr(ds, "ImageOrientationPatient", None), 6)
    frames = []
    for i in range(n_frames):
        pos, ori = _per_frame_geometry(ds, i)
        frames.append(
            Frame(
                path=path,
                frame_index=i,
                position=pos,
                orientation=ori if ori is not None else top_ori,
                instance_number=i,
                sop_uid=sop,
            )
        )
    return frames, None


def _map(fn, items: list, n_workers: int) -> list:
    """items に fn を順番どおりに適用する。n_workers > 1 ならスレッドで並行に（結果の順番は同じ）。

    ファイルの読み込みはディスクの応答待ちが長いので、スレッドで並べると速くなる。
    """
    if n_workers <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=min(n_workers, len(items))) as ex:
        return list(ex.map(fn, items))


def list_frames(series_dir: Path, *, n_workers: int = 1) -> tuple[list[Frame], list[str]]:
    """ヘッダーだけを読んで Frame の一覧を作る。読めなかったファイルのエラーも返す。

    n_workers > 1 ならファイルを並行に読む（結果は n_workers=1 と同じ）。
    """
    files = sorted(p for p in Path(series_dir).iterdir() if p.suffix.lower() == ".dcm")
    frames: list[Frame] = []
    errors: list[str] = []
    for got, err in _map(_frames_from_file, files, n_workers):
        frames += got
        if err is not None:
            errors.append(err)
    return frames, errors


def series_lr_axis(frames: list[Frame]) -> str:
    """患者の左右がボリュームのどの軸か（"w" / "h" / "z"、不明は ""）。左右反転の TTA で使う。

    series_geometry.csv（学習のときの左右反転）と同じく、ファイル名の順で最初に向きが読めたものを使う。
    """
    from rsna_aneurysm.geometry import (
        lr_axis_from_orientation,  # geometry がこのモジュールを読むので遅らせる
    )

    ordered = sorted(frames, key=lambda f: (str(f.path), f.frame_index or 0))
    ori = next((f.orientation for f in ordered if f.orientation is not None), None)
    return lr_axis_from_orientation(ori)[0]


def sort_frames(frames: list[Frame]) -> list[Frame]:
    """スライスの位置順に並べる。"""
    if not frames:
        return frames
    ori = next((f.orientation for f in frames if f.orientation is not None), None)
    if ori is not None and all(f.position is not None for f in frames):
        normal = np.cross(ori[:3], ori[3:])
        if np.linalg.norm(normal) > 0:
            return sorted(frames, key=lambda f: float(np.dot(f.position, normal)))
    if all(f.instance_number is not None for f in frames):
        return sorted(frames, key=lambda f: (f.instance_number, f.path.name))
    return sorted(frames, key=lambda f: (f.path.name, f.frame_index or 0))


def orientation_key(ori: np.ndarray | None) -> str:
    """向きをまとめる鍵（法線を 0.1 刻みで丸める。符号の違いは同じ面とみなす。audit と同じ）。"""
    if ori is None:
        return ""
    normal = np.cross(ori[:3], ori[3:])
    if np.linalg.norm(normal) == 0:
        return ""
    normal = normal / np.linalg.norm(normal)
    if normal[np.argmax(np.abs(normal))] < 0:
        normal = -normal
    return ",".join(f"{v:.1f}" for v in normal + 0.0)


def clean_frames(frames: list[Frame]) -> list[Frame]:
    """向きが多数派と違うフレームと、位置が重なったフレームを除き、位置順に並べて返す。

    向きが混ざると、違う面の画像が位置順の途中に入ってしまう（audit の mixed_orientation）。
    向きが読めないフレームは、向きが読めるフレームがあれば除く。全部除かれそうなら元のまま返す。
    """
    keys = [orientation_key(f.orientation) for f in frames]
    counts: dict[str, int] = {}
    for k in keys:
        if k:
            counts[k] = counts.get(k, 0) + 1
    if counts:
        major = max(counts, key=lambda k: counts[k])
        kept = [f for f, k in zip(frames, keys, strict=True) if k == major]
    else:
        kept = list(frames)
    kept = sort_frames(kept)  # 多数派の向きの法線で並べる（少数派が先頭だと並びが崩れるため）
    ori = next((f.orientation for f in kept if f.orientation is not None), None)
    if ori is not None and all(f.position is not None for f in kept):
        normal = np.cross(ori[:3], ori[3:])
        if np.linalg.norm(normal) > 0:
            normal = normal / np.linalg.norm(normal)
            deduped: list[Frame] = []
            last = None
            for f in kept:  # 並べ替え済みなので、重なりは隣どうし
                p = float(np.dot(f.position, normal))
                if last is None or abs(p - last) >= 1e-3:
                    deduped.append(f)
                    last = p
            kept = deduped
    return kept if kept else sort_frames(frames)


def select_indices(n_total: int, n: int | None) -> np.ndarray:
    """0..n_total-1 から等間隔に n 個選ぶ（n_total < n なら重複して埋める）。None なら全部。"""
    if n is None:
        return np.arange(n_total)
    return np.linspace(0, n_total - 1, n).round().astype(int)


def _to_float_image(ds, arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    if arr.ndim == 3:  # カラー（SamplesPerPixel=3）はグレースケールに
        arr = arr.mean(axis=-1)
    slope = float(getattr(ds, "RescaleSlope", 1) or 1)
    intercept = float(getattr(ds, "RescaleIntercept", 0) or 0)
    arr = arr * slope + intercept
    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        arr = arr.max() - arr
    return arr


def _read_pixels(path: Path) -> tuple:
    ds = pydicom.dcmread(path)
    return ds, ds.pixel_array


def read_frames(frames: list[Frame], *, n_workers: int = 1) -> list[np.ndarray]:
    """選んだ Frame の画素を読む（同じファイルは1回だけ読む。n_workers > 1 なら並行に）。"""
    paths = list(dict.fromkeys(f.path for f in frames))  # 順番を保って重複を除く
    cache = dict(zip(paths, _map(_read_pixels, paths, n_workers), strict=True))
    out: list[np.ndarray] = []
    for f in frames:
        ds, pixels = cache[f.path]
        arr = pixels if f.frame_index is None else pixels[f.frame_index]
        out.append(_to_float_image(ds, arr))
    return out


def resize_slices(slices: list[np.ndarray], size: int) -> np.ndarray:
    """各スライスを size×size に縮小・拡大して (Z, size, size) にする（縦横比は保たない）。"""
    out = np.empty((len(slices), size, size), dtype=np.float32)
    for i, s in enumerate(slices):
        zoom = (size / s.shape[0], size / s.shape[1])
        resized = ndimage.zoom(s, zoom, order=1)
        out[i] = resized[:size, :size]  # 丸めで1ピクセル大きくなることがあるため
    return out


Crop = tuple[float, float, float, float]  # (上, 下, 左, 右) を画像の高さ・幅に対する割合で


def crop_slice(s: np.ndarray, crop: Crop | None) -> np.ndarray:
    """スライスの一部を割合で切り出す。crop=(y0, y1, x0, x1) は 0〜1（例：(0.12, 0.72, 0.2, 0.8)）。None ならそのまま。"""
    if crop is None:
        return s
    y0, y1, x0, x1 = crop
    h, w = s.shape
    r0, r1 = round(y0 * h), max(round(y1 * h), round(y0 * h) + 1)
    c0, c1 = round(x0 * w), max(round(x1 * w), round(x0 * w) + 1)
    return s[r0:r1, c0:c1]


FULL: Crop = (0.0, 1.0, 0.0, 1.0)
CROP_MODES = ("image", "head")


def head_bbox(
    slices: list[np.ndarray],
    *,
    grid: int = 128,
    rel_thresh: float = 0.15,
    min_frac: float = 0.2,
) -> Crop:
    """シリーズの頭（写っている物体）の外枠を、画像の高さ・幅に対する割合 (上, 下, 左, 右) で返す。

    選んだスライスを grid×grid に縮めて最大値投影（MIP）し、明るさの下位 1% と上位 0.5% の間の
    rel_thresh の高さで 2 値にする。細い物（寝台など）を開く処理で消し、一番大きなかたまりの外枠をとる。
    見つからない・小さすぎる（どちらかの辺が min_frac 未満）ときは画像全体（FULL）を返す。
    """
    small = resize_slices(slices, grid)
    mip = small.max(axis=0)
    lo, hi = np.percentile(mip, [1.0, 99.5])
    if hi <= lo:
        return FULL
    mask = mip > lo + rel_thresh * (hi - lo)
    mask = ndimage.binary_opening(mask, iterations=2)
    labels, n = ndimage.label(mask)
    if n == 0:
        return FULL
    sizes = ndimage.sum(mask, labels, index=np.arange(1, n + 1))
    rows, cols = np.nonzero(labels == int(np.argmax(sizes)) + 1)
    y0, y1 = rows.min() / grid, (rows.max() + 1) / grid
    x0, x1 = cols.min() / grid, (cols.max() + 1) / grid
    if y1 - y0 < min_frac or x1 - x0 < min_frac:
        return FULL
    return (float(y0), float(y1), float(x0), float(x1))


def crop_within(box: Crop, crop: Crop | None) -> Crop:
    """外枠 box の中を、さらに割合 crop で切り出したときの、画像全体に対する割合（0〜1 に収める）。

    crop は外枠に対する割合で、0 未満や 1 より大きい値は外枠の外へ広げる（余白）。None なら外枠そのもの。
    """
    if crop is None:
        return box
    by0, by1, bx0, bx1 = box
    h, w = by1 - by0, bx1 - bx0
    y0, y1, x0, x1 = crop
    return (
        max(0.0, by0 + y0 * h),
        min(1.0, by0 + y1 * h),
        max(0.0, bx0 + x0 * w),
        min(1.0, bx0 + x1 * w),
    )


def normalize_uint8(vol: np.ndarray, low_pct: float = 0.5, high_pct: float = 99.5) -> np.ndarray:
    """ボリューム全体のパーセンタイルで 0〜255 に正規化する（モダリティによらず同じ処理）。"""
    lo, hi = np.percentile(vol, [low_pct, high_pct])
    if hi <= lo:  # 画素の大半が同じ値（背景など）だと幅が 0 になるので、最小〜最大で正規化する
        lo, hi = float(vol.min()), float(vol.max())
    if hi <= lo:  # 本当に一定値
        return np.zeros(vol.shape, dtype=np.uint8)
    scaled = (np.clip(vol, lo, hi) - lo) / (hi - lo)
    return (scaled * 255).round().astype(np.uint8)


def load_volume(
    series_dir: Path,
    *,
    n_slices: int | None,
    image_size: int,
    n_workers: int = 1,
    crop: Crop | None = None,
    crop_mode: str = "image",
    clean: bool = False,
) -> tuple[np.ndarray, dict]:
    """(Z, image_size, image_size) の uint8 ボリュームと、件数などの情報を返す。

    n_workers > 1 なら DICOM を並行に読む（推論用。結果は n_workers=1 と同じ）。
    crop があれば、各スライスを割合で切り出してからリサイズ・正規化する（orig_h / orig_w は切り出す前の大きさ）。
    crop_mode="head" なら、シリーズごとに頭の外枠（head_bbox）を見つけ、crop はその外枠に対する割合として使う
    （None なら外枠そのもの）。外枠は info の head_y0 / head_y1 / head_x0 / head_x1（画像に対する割合）に入る。
    clean=True なら、向きが多数派と違うフレームと位置が重なったフレームを除いてから選ぶ（clean_frames）。
    除いた枚数は info の n_dropped に入り、n_frames は除いたあとの枚数になる。
    """
    if crop_mode not in CROP_MODES:
        raise ValueError(f"crop_mode は {CROP_MODES} のどれかにしてください: {crop_mode}")
    frames, errors = list_frames(series_dir, n_workers=n_workers)
    if not frames:
        raise ValueError(f"読めるスライスがありません（エラー {len(errors)} 件）")
    n_before = len(frames)
    frames = clean_frames(frames) if clean else sort_frames(frames)
    chosen = [frames[i] for i in select_indices(len(frames), n_slices)]
    slices = read_frames(chosen, n_workers=n_workers)
    info = {
        "n_frames": len(frames),
        "n_bad_files": len(errors),
        "orig_h": int(slices[0].shape[0]),
        "orig_w": int(slices[0].shape[1]),
        "lr_axis": series_lr_axis(frames),
    }
    if clean:
        info["n_dropped"] = n_before - len(frames)
    if crop_mode == "head":
        box = head_bbox(slices)
        info.update(
            zip(
                ("head_y0", "head_y1", "head_x0", "head_x1"),
                (round(v, 4) for v in box),
                strict=True,
            )
        )
        crop = crop_within(box, crop)
    vol = normalize_uint8(resize_slices([crop_slice(x, crop) for x in slices], image_size))
    return vol, info
