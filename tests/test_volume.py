"""偽の DICOM でボリュームの読み込みを確かめる（実データは使わない）。"""

import numpy as np
import pytest
from dicom_fakes import write_multiframe, write_series, write_slice

from rsna_aneurysm.dataio.volume import (
    crop_slice,
    list_frames,
    load_volume,
    normalize_uint8,
    read_frames,
    select_indices,
    sort_frames,
)


def _values(frames):
    return [float(a.mean()) for a in read_frames(frames)]


def test_sorted_by_position_not_filename(tmp_path):
    write_series(tmp_path / "s", n=6)
    frames, errors = list_frames(tmp_path / "s")
    assert errors == []
    assert _values(sort_frames(frames)) == [0, 10, 20, 30, 40, 50]


def test_falls_back_to_instance_number(tmp_path):
    d = tmp_path / "s"
    d.mkdir()
    for file_i, inst in enumerate([3, 1, 2]):
        write_slice(d / f"{file_i}.dcm", np.full((8, 8), inst, np.uint16), z=None, instance=inst)
    assert _values(sort_frames(list_frames(d)[0])) == [1, 2, 3]


def test_rescale_and_monochrome1(tmp_path):
    d = tmp_path / "s"
    d.mkdir()
    px = np.array([[0, 10], [20, 30]], dtype=np.uint16)
    write_slice(d / "a.dcm", px, z=0, instance=1, RescaleSlope=2, RescaleIntercept=-5)
    write_slice(d / "b.dcm", px, z=1, instance=2, PhotometricInterpretation="MONOCHROME1")
    a, b = read_frames(sort_frames(list_frames(d)[0]))
    expected = px.astype(np.float32)
    np.testing.assert_allclose(a, expected * 2 - 5)
    np.testing.assert_allclose(b, 30 - expected)  # 白黒を反転


def test_multiframe_sorted_by_per_frame_position(tmp_path):
    d = tmp_path / "s"
    d.mkdir()
    frames = np.stack([np.full((8, 8), v, np.uint16) for v in [20, 0, 10]])
    write_multiframe(d / "mf.dcm", frames, zs=[5.0, -5.0, 0.0])
    assert _values(sort_frames(list_frames(d)[0])) == [0, 10, 20]


def test_broken_file_is_skipped(tmp_path):
    write_series(tmp_path / "s", n=4)
    (tmp_path / "s" / "zzz.dcm").write_bytes(b"not a dicom")
    frames, errors = list_frames(tmp_path / "s")
    assert len(frames) == 4
    assert len(errors) == 1


def test_select_indices():
    assert select_indices(10, 4).tolist() == [0, 3, 6, 9]
    assert select_indices(2, 4).tolist() == [0, 0, 1, 1]  # 足りなければ重複して埋める
    assert select_indices(3, None).tolist() == [0, 1, 2]


def test_normalize_uint8():
    vol = np.linspace(0, 1000, 1000, dtype=np.float32).reshape(10, 10, 10)
    out = normalize_uint8(vol)
    assert out.dtype == np.uint8
    assert out.min() == 0 and out.max() == 255
    assert normalize_uint8(np.ones((2, 2, 2))).max() == 0  # 一定値なら 0


def test_normalize_uint8_mostly_background():
    """画素の 99.5% 以上が背景でも、真っ黒にせず残りの構造を残す。"""
    vol = np.zeros((10, 20, 20), dtype=np.float32)
    vol[0, 0, :5] = [100, 200, 300, 400, 500]  # 0.125% だけ構造がある
    out = normalize_uint8(vol)
    assert out.max() == 255 and out[0, 0, 4] == 255 and out[0, 0, 0] > 0


def test_load_volume_shape_and_order(tmp_path):
    write_series(tmp_path / "s", n=10, shape=(16, 20))
    vol, info = load_volume(tmp_path / "s", n_slices=4, image_size=32)
    assert vol.shape == (4, 32, 32) and vol.dtype == np.uint8
    assert info["n_frames"] == 10 and (info["orig_h"], info["orig_w"]) == (16, 20)
    means = vol.reshape(4, -1).mean(axis=1)
    assert np.all(np.diff(means) > 0)  # 位置の順に明るくなる


def test_load_volume_empty_dir_raises(tmp_path):
    (tmp_path / "s").mkdir()
    with pytest.raises(ValueError):
        load_volume(tmp_path / "s", n_slices=4, image_size=32)


def test_parallel_reading_gives_identical_results(tmp_path):
    """スレッドで並行に読んでも、Frame の並び・エラー・ボリュームが1スレッドと同じ。"""
    d = tmp_path / "s"
    write_series(d, n=12, shape=(16, 20))
    frames = np.stack([np.full((16, 20), v, np.uint16) for v in [300, 200, 250]])
    write_multiframe(d / "mf.dcm", frames, zs=[100.0, 90.0, 95.0])
    (d / "bad.dcm").write_bytes(b"not a dicom")

    f1, e1 = list_frames(d)
    f8, e8 = list_frames(d, n_workers=8)
    assert e1 == e8 and len(e1) == 1
    key = [(f.path, f.frame_index, f.instance_number) for f in f1]
    assert key == [(f.path, f.frame_index, f.instance_number) for f in f8]
    s1 = sort_frames(f1)
    np.testing.assert_array_equal(read_frames(s1), read_frames(s1, n_workers=8))

    v1, i1 = load_volume(d, n_slices=6, image_size=16)
    v8, i8 = load_volume(d, n_slices=6, image_size=16, n_workers=8)
    np.testing.assert_array_equal(v1, v8)
    assert i1 == i8


def test_crop_slice_by_fraction():
    s = np.arange(100 * 50).reshape(100, 50)
    out = crop_slice(s, (0.1, 0.7, 0.2, 0.8))
    assert out.shape == (60, 30)
    assert out[0, 0] == s[10, 10]
    assert crop_slice(s, None) is s
    assert crop_slice(s, (0.5, 0.5001, 0.0, 1.0)).shape == (1, 50)  # 最低1ピクセルは残す


def test_load_volume_with_crop(tmp_path):
    """切り出すと、その範囲だけが image_size に広がる。orig_h / orig_w は切り出す前の大きさ。"""
    d = tmp_path / "s"
    d.mkdir()
    pixels = np.zeros((40, 40), np.uint16)
    pixels[15:25, 15:25] = 1000  # 真ん中だけ明るい（全体の 1/16、切り出した範囲の 1/4）
    for i in range(4):
        write_slice(d / f"{i}.dcm", pixels, z=float(i), instance=None)
    full, info = load_volume(d, n_slices=4, image_size=40)
    cropped, info_c = load_volume(d, n_slices=4, image_size=40, crop=(0.25, 0.75, 0.25, 0.75))
    assert cropped.shape == full.shape
    assert (info_c["orig_h"], info_c["orig_w"]) == (40, 40) == (info["orig_h"], info["orig_w"])
    assert abs((full == 255).mean() - 1 / 16) < 0.03
    assert abs((cropped == 255).mean() - 1 / 4) < 0.05  # 切り出した範囲が画像全体に広がる


def test_load_volume_reports_lr_axis(tmp_path):
    from rsna_aneurysm.dataio.volume import load_volume

    write_series(tmp_path / "s", n=5)
    _, info = load_volume(tmp_path / "s", n_slices=4, image_size=8)
    assert info["lr_axis"] == "w"  # 軸位断：患者の左右は画像の横方向


def _head_slice(h=100, w=120, center=(45, 70), radii=(25, 30), table_row=None):
    """楕円の「頭」（明るさ 1000）と、背景（0）。table_row があれば細い寝台の線も入れる。"""
    yy, xx = np.mgrid[:h, :w]
    s = np.zeros((h, w), dtype=np.float32)
    inside = ((yy - center[0]) / radii[0]) ** 2 + ((xx - center[1]) / radii[1]) ** 2 <= 1
    s[inside] = 1000
    if table_row is not None:
        s[table_row, :] = 1000  # 1画素の線は開く処理で消える
    return s


def test_head_bbox_finds_ellipse_and_ignores_thin_table():
    from rsna_aneurysm.dataio.volume import head_bbox

    slices = [_head_slice(table_row=90) for _ in range(5)]
    y0, y1, x0, x1 = head_bbox(slices)
    assert y0 == pytest.approx(20 / 100, abs=0.03) and y1 == pytest.approx(71 / 100, abs=0.03)
    assert x0 == pytest.approx(40 / 120, abs=0.03) and x1 == pytest.approx(101 / 120, abs=0.03)


def test_head_bbox_falls_back_to_full():
    from rsna_aneurysm.dataio.volume import FULL, head_bbox

    assert head_bbox([np.full((50, 50), 7.0, dtype=np.float32)]) == FULL  # 一定の値
    tiny = _head_slice(center=(50, 60), radii=(3, 3))
    assert head_bbox([tiny]) == FULL  # 小さすぎる


def test_head_bbox_uses_union_over_slices():
    from rsna_aneurysm.dataio.volume import head_bbox

    # 上のスライスと下のスライスで頭の位置が少し違っても、両方を含む外枠になる（最大値投影）
    a = _head_slice(center=(40, 60), radii=(20, 20))
    b = _head_slice(center=(60, 60), radii=(20, 20))
    y0, y1, _, _ = head_bbox([a, b])
    assert y0 == pytest.approx(0.20, abs=0.03) and y1 == pytest.approx(0.81, abs=0.03)


def test_crop_within_box():
    from rsna_aneurysm.dataio.volume import crop_within

    box = (0.2, 0.6, 0.1, 0.9)
    assert crop_within(box, None) == box
    y0, y1, x0, x1 = crop_within(box, (0.25, 0.75, 0.0, 0.5))
    assert (y0, y1, x0, x1) == pytest.approx((0.3, 0.5, 0.1, 0.5))
    # 外へ広げても画像の外には出ない
    assert crop_within(box, (-1.0, 2.0, -0.5, 1.5)) == pytest.approx((0.0, 1.0, 0.0, 1.0))


def test_load_volume_head_mode(tmp_path):
    d = tmp_path / "s"
    d.mkdir()
    for i in range(4):
        write_slice(d / f"{i}.dcm", _head_slice().astype(np.uint16), z=float(i), instance=i)
    vol, info = load_volume(d, n_slices=4, image_size=32, crop_mode="head")
    assert vol.shape == (4, 32, 32)
    assert info["head_y0"] == pytest.approx(0.20, abs=0.03)
    assert info["head_x1"] == pytest.approx(101 / 120, abs=0.03)
    # 外枠いっぱいに切り出すので、角まで頭が写る（固定の切り出しなら角は背景）
    assert vol[:, 16, 1].min() > 0 and vol[:, 1, 16].min() > 0
    plain, info2 = load_volume(d, n_slices=4, image_size=32)
    assert "head_y0" not in info2 and plain[:, 16, 1].max() == 0
    with pytest.raises(ValueError):
        load_volume(d, n_slices=4, image_size=32, crop_mode="brain")


SAGITTAL = [0.0, 1.0, 0.0, 0.0, 0.0, -1.0]


def _write_minority(d, name, value, orientation, z=0.0):
    write_slice(
        d / name,
        np.full((16, 20), value, np.uint16),
        z=None,
        instance=None,
        ImagePositionPatient=[0.0, 0.0, float(z)],
        ImageOrientationPatient=orientation,
    )


def test_clean_frames_drops_minority_orientation(tmp_path):
    from rsna_aneurysm.dataio.volume import clean_frames

    d = tmp_path / "s"
    write_series(d, n=6)
    _write_minority(d, "000a.dcm", 999, SAGITTAL)  # ファイル名の順で先頭に来る少数派
    frames = list_frames(d)[0]
    assert len(frames) == 7
    assert _values(clean_frames(frames)) == [0, 10, 20, 30, 40, 50]


def test_clean_frames_drops_duplicate_positions(tmp_path):
    from rsna_aneurysm.dataio.volume import clean_frames

    d = tmp_path / "s"
    write_series(d, n=4)
    write_slice(d / "dup.dcm", np.full((16, 20), 10, np.uint16), z=-47.5, instance=None)
    kept = clean_frames(list_frames(d)[0])
    assert len(kept) == 4
    assert sorted(_values(kept)) == [0, 10, 20, 30]


def test_clean_frames_keeps_everything_when_clean(tmp_path):
    from rsna_aneurysm.dataio.volume import clean_frames

    write_series(tmp_path / "s", n=5)
    frames = list_frames(tmp_path / "s")[0]
    assert _values(clean_frames(frames)) == _values(sort_frames(frames))


def test_load_volume_clean_reports_dropped(tmp_path):
    d = tmp_path / "s"
    write_series(d, n=6)
    _write_minority(d, "000a.dcm", 999, SAGITTAL)
    _, info = load_volume(d, n_slices=4, image_size=8, clean=True)
    assert info["n_dropped"] == 1 and info["n_frames"] == 6
    _, info = load_volume(d, n_slices=4, image_size=8)
    assert "n_dropped" not in info and info["n_frames"] == 7
