"""テスト用の偽 DICOM を作る（実データは使わない）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

AXIAL = [1, 0, 0, 0, 1, 0]


def _base(path: Path, pixels: np.ndarray, **tags) -> FileDataset:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Rows, ds.Columns = pixels.shape[-2:]
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.PixelData = pixels.astype(np.uint16).tobytes()
    for k, v in tags.items():
        setattr(ds, k, v)
    return ds


def write_slice(path: Path, pixels: np.ndarray, *, z: float | None, instance: int | None, **tags):
    """1枚のスライス。z を渡すと軸位断の位置（ImagePositionPatient）を付ける。"""
    extra = dict(tags)
    if z is not None:
        extra.update(ImagePositionPatient=[0.0, 0.0, float(z)], ImageOrientationPatient=AXIAL)
    if instance is not None:
        extra["InstanceNumber"] = instance
    _base(path, pixels, **extra).save_as(path, enforce_file_format=True)


def write_multiframe(path: Path, frames: np.ndarray, zs: list[float]):
    """マルチフレーム（1ファイルに複数スライス）。フレームごとの位置を PerFrame に書く。"""
    ds = _base(path, frames, NumberOfFrames=len(frames))
    per_frame = []
    for z in zs:
        item = Dataset()
        pos = Dataset()
        pos.ImagePositionPatient = [0.0, 0.0, float(z)]
        item.PlanePositionSequence = Sequence([pos])
        per_frame.append(item)
    ds.PerFrameFunctionalGroupsSequence = Sequence(per_frame)
    shared = Dataset()
    ori = Dataset()
    ori.ImageOrientationPatient = AXIAL
    shared.PlaneOrientationSequence = Sequence([ori])
    ds.SharedFunctionalGroupsSequence = Sequence([shared])
    ds.save_as(path, enforce_file_format=True)


def write_series(series_dir: Path, n: int = 6, shape=(16, 20), seed: int = 0) -> list[int]:
    """位置とファイル名の順番をばらばらにしたシリーズ。各スライスの値は「本当の順番×10」。

    返り値：ファイル名の順に並べたときの、本当の順番。
    """
    series_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    for file_i, true_i in enumerate(order):
        pixels = np.full(shape, true_i * 10, dtype=np.uint16)
        write_slice(series_dir / f"{file_i:03d}.dcm", pixels, z=-50.0 + 2.5 * true_i, instance=None)
    return order.tolist()
