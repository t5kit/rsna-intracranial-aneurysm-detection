"""2段階の学習で、1段目の重みの場所を fold ごとに変える（{fold} の置き換え）。"""

from rsna_aneurysm.train import fold_specific


class _M:
    def __init__(self, path):
        self.init_encoder_from = path


def test_fold_placeholder_is_replaced():
    assert fold_specific(_M("/w/fold{fold}.pt"), 3).init_encoder_from == "/w/fold3.pt"


def test_without_placeholder_unchanged():
    assert fold_specific(_M("/w/fold0.pt"), 3).init_encoder_from == "/w/fold0.pt"
    assert fold_specific(_M(""), 3).init_encoder_from == ""
    assert not hasattr(fold_specific(object(), 1), "init_encoder_from")
