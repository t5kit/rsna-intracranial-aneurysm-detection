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


def test_output_root_placeholder_is_replaced():
    m = fold_specific(_M("{output_root}/exp015/fold{fold}.pt"), 2, "outputs")
    assert m.init_encoder_from == "outputs/exp015/fold2.pt"


def test_output_root_left_when_not_given():
    m = fold_specific(_M("{output_root}/exp015/fold{fold}.pt"), 2)
    assert m.init_encoder_from == "{output_root}/exp015/fold2.pt"


def test_stage2_configs_read_stage1_from_output_root():
    """2段目の設定は、1段目の重みを outputs/<1段目の実験名>/ から読む（手元でも Kaggle でも動く）。"""
    from rsna_aneurysm.config import load_config

    for exp, stage1 in [
        ("exp014", "exp013_cnn25d_z96_gauss_aug"),
        ("exp016", "exp015_cnn25d_z96_headcrop"),
        ("exp018", "exp017_cnn25d_z96_headcrop_b3"),
        ("exp022", "exp015_cnn25d_z96_headcrop"),
    ]:
        cfg = load_config(exp)
        assert load_config(stage1).experiment_name == stage1
        path = cfg["model"]["params"]["init_encoder_from"]
        assert path.startswith(f"{{output_root}}/{stage1}/fold"), (exp, path)
