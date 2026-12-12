"""前処理を複数のジョブに分ける --shard の解釈（torch を使わない）。"""

import pytest

from rsna_aneurysm.preprocess import parse_shard


def test_parse_shard():
    assert parse_shard(None) is None
    assert parse_shard("0/2") == (0, 2)
    assert parse_shard(" 1/2 ") == (1, 2)
    for bad in ("2/2", "1/0", "a/b", "1-2"):
        with pytest.raises(ValueError):
            parse_shard(bad)


def test_shards_cover_all_once():
    uids = [f"u{i}" for i in range(11)]
    parts = [uids[k::2] for k in range(2)]
    assert sorted(parts[0] + parts[1]) == sorted(uids)
    assert not set(parts[0]) & set(parts[1])
