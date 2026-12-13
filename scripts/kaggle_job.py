"""手元からコードを Kaggle Notebook に送って実行し、小さい結果ファイルだけを受け取る。

手元に torch や画像データが無くても、Kaggle の上でテスト・前処理・学習を回すための開発用ツール
（パッケージには含めない）。

  uv run python scripts/kaggle_job.py run test         # 送る → 終わるまで待つ → 結果を受け取る
  uv run python scripts/kaggle_job.py push preprocess-trial
  uv run python scripts/kaggle_job.py status test
  uv run python scripts/kaggle_job.py output test

仕組み:
- src/・configs/・tests/・pyproject.toml を tar.gz にして、実行用スクリプト（run.py）に埋め込む
- Kaggle の上では /tmp に展開し、PYTHONPATH=src でジョブのコマンドを実行する
- 作業フォルダは kaggle_jobs/<job>/（Kaggle のユーザー名が入るので .gitignore 対象）
- Notebook は常に非公開。GPU を使うジョブは --yes-gpu を付けたときだけ送る（人間の許可を取ってから）
- 受け取るのはログと小さいファイル（*.log / *.txt / *.json / *.jsonl / *.csv）だけ。npz や重みは Kaggle に残す
- folds.csv が必要なジョブ（with_folds）は、手元の folds.csv を埋め込む（ユーザーの了承済み、非公開 Notebook のみ）
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import subprocess
import sys
import tarfile
import time
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
JOBS_ROOT = REPO_ROOT / "kaggle_jobs"
PAYLOAD_PATHS = [
    "src",
    "configs",
    "tests",
    "pyproject.toml",
    "scripts/diag_memory.py",
    "scripts/profile_predict.py",
    "scripts/eval_tta.py",
    "scripts/eval_clean.py",
    "scripts/eval_tta_zoom.py",
]
COMPETITION = "rsna-intracranial-aneurysm-detection"
SMALL_FILES = r".*\.(log|txt|json|jsonl|csv)$"


@dataclass
class Job:
    commands: list[list[str]]
    description: str
    gpu: bool = False
    internet: bool = True
    timeout_sec: int = 3600
    input_jobs: list[str] = field(default_factory=list)  # 前のジョブの出力（npz など）を入力にする
    with_folds: bool = False  # 手元の folds.csv を埋め込む（非公開 Notebook にだけ送る）
    # 提出用ノートブック：この実験の重み（input_jobs の出力の fold*.pt）で評価用 API のサーバーを立てる
    submit_exp: str | None = None
    # アンサンブル：submit_exp に加えて、これらの実験の重み（outputs/<実験名>/fold*.pt）も読んで平均する。
    # 前処理（volume の設定）が違う実験も混ぜられる（設定ごとに DICOM を読み直す）
    submit_extra_exps: list[str] = field(default_factory=list)
    # 実験ごとの重み（設定ファイルのパス → 重み）。書いていない実験は 1。実験の重みは fold のモデルに等しく分ける
    submit_weights: dict[str, float] = field(default_factory=dict)
    # 時間切れの原因を調べる提出用：推論をせず陽性率だけを返す。"rmtree" は毎回 /kaggle/shared を消す（今と同じ）、
    # "keep" は消さない
    submit_diag: str = ""
    # 拡大・縮小の TTA の倍率（どの実験にも使う）。None なら設定ファイルの predict.tta_scales（無ければ 1.0 だけ）
    submit_tta_scales: list[float] | None = None
    # 提出用ノートブックを送ったときに、手元の確認で推論する train のシリーズ数（GPU なら時間の見積もりにも使う）
    submit_n_local: int = 5


KAGGLE_PATHS = ["--paths", "configs/paths/kaggle.yaml"]
EXP001 = "configs/exp/exp001_cnn25d_baseline.yaml"
EXP002 = "configs/exp/exp002_cnn25d_5ep.yaml"
EXP003 = "configs/exp/exp003_cnn25d_aux_slice.yaml"
EXP004 = "configs/exp/exp004_cnn25d_aux_posw50.yaml"
EXP005 = "configs/exp/exp005_cnn25d_flip.yaml"
EXP006 = "configs/exp/exp006_cnn25d_flip_8ep.yaml"
EXP007 = "configs/exp/exp007_cnn25d_b2.yaml"
EXP008 = "configs/exp/exp008_cnn25d_b2_crop.yaml"
EXP009 = "configs/exp/exp009_cnn25d_crop_rot25.yaml"
EXP010 = "configs/exp/exp010_cnn25d_z96.yaml"
EXP011 = "configs/exp/exp011_cnn25d_z96_gru.yaml"
EXP012 = "configs/exp/exp012_cnn25d_z96_gauss.yaml"
EXP013 = "configs/exp/exp013_cnn25d_z96_gauss_aug.yaml"
EXP014 = "configs/exp/exp014_cnn25d_z96_gru2stage.yaml"
EXP015 = "configs/exp/exp015_cnn25d_z96_headcrop.yaml"
EXP016 = "configs/exp/exp016_cnn25d_z96_headcrop_gru2stage.yaml"
EXP017 = "configs/exp/exp017_cnn25d_z96_headcrop_b3.yaml"
EXP018 = "configs/exp/exp018_cnn25d_z96_headcrop_b3_gru2stage.yaml"
EXP019 = "configs/exp/exp019_cnn25d_z96_headcrop_b3_6ep.yaml"
EXP020 = "configs/exp/exp020_cnn25d_z96_headcrop_convnext_nano.yaml"
EXP021 = "configs/exp/exp021_cnn25d_z128_headcrop.yaml"
EXP022 = "configs/exp/exp022_cnn25d_z96_headcrop_tf2stage.yaml"


ENS016_017_INPUTS = [
    "train-exp016",
    "train-exp016-f1234",
    "train-exp017",
    "train-exp017-f12",
    "train-exp017-f34",
]
ENS016_017_009_INPUTS = [*ENS016_017_INPUTS, "train-exp009", "train-exp009-f12", "train-exp009-f34"]
# OOF で決めた重み（2026-12-08）：(exp016 ＋ exp017) / 2 × 0.8 ＋ exp009 × 0.2 → CV 0.8174（今の提出は 0.8132）
ENS016_017_009_WEIGHTS = {EXP016: 0.4, EXP017: 0.4, EXP009: 0.2}


def _train(exp: str) -> list[list[str]]:
    return [["python", "-m", "rsna_aneurysm.cli", "train", "--exp", exp, *KAGGLE_PATHS]]


JOBS: dict[str, Job] = {
    "test": Job(
        commands=[["python", "-m", "pytest", "-q", "-rs"]],
        description="テスト一式（合成データのみ。torch のテストを含む）",
        timeout_sec=1800,
    ),
    "preprocess-trial": Job(
        commands=[
            [
                "python",
                "-m",
                "rsna_aneurysm.cli",
                "preprocess",
                "--exp",
                EXP001,
                *KAGGLE_PATHS,
                "--limit",
                "50",
                "--n-jobs",
                "4",
            ],
        ],
        description="前処理のお試し（先頭50シリーズ）",
        timeout_sec=3600,
    ),
    "preprocess": Job(
        commands=[
            [
                "python",
                "-m",
                "rsna_aneurysm.cli",
                "preprocess",
                "--exp",
                EXP001,
                *KAGGLE_PATHS,
                "--n-jobs",
                "4",
            ],
        ],
        description="前処理（全シリーズ）",
        timeout_sec=12 * 3600,
    ),
    "train-exp001": Job(
        commands=[["python", "-m", "rsna_aneurysm.cli", "train", "--exp", EXP001, *KAGGLE_PATHS]],
        description="exp001 の学習（fold 0、GPU T4×2）",
        gpu=True,
        timeout_sec=3 * 3600,  # GPU の時間を使いすぎないための上限
        input_jobs=["preprocess"],
        with_folds=True,
    ),
    "localize-slices": Job(
        commands=[
            [
                "python",
                "-m",
                "rsna_aneurysm.cli",
                "localize-slices",
                "--exp",
                EXP003,
                *KAGGLE_PATHS,
                "--n-jobs",
                "4",
            ]
        ],
        description="localizer を前処理と同じ並びのスライス番号に直す（ヘッダーのみ、CPU）",
        timeout_sec=3 * 3600,
    ),
    "train-exp002": Job(
        commands=_train(EXP002),
        description="exp002 の学習（fold 0、5エポック、GPU T4×2）",
        gpu=True,
        timeout_sec=2 * 3600,
        input_jobs=["preprocess"],
        with_folds=True,
    ),
    "train-exp003": Job(
        commands=_train(EXP003),
        description="exp003 の学習（fold 0、5エポック＋スライスの補助の損失、GPU T4×2）",
        gpu=True,
        timeout_sec=2 * 3600,
        input_jobs=["preprocess", "localize-slices"],
        with_folds=True,
    ),
    "train-exp004": Job(
        commands=_train(EXP004),
        description="exp004 の学習（exp003 ＋ 補助の陽性の重み 50、GPU T4×2）",
        gpu=True,
        timeout_sec=2 * 3600,
        input_jobs=["preprocess", "localize-slices"],
        with_folds=True,
    ),
    "series-geometry": Job(
        commands=[
            [
                "python",
                "-m",
                "rsna_aneurysm.cli",
                "series-geometry",
                "--exp",
                EXP005,
                *KAGGLE_PATHS,
                "--n-jobs",
                "4",
            ]
        ],
        description="患者の左右がボリュームのどの軸かを調べる（ヘッダー1枚だけ、CPU）",
        timeout_sec=2 * 3600,
    ),
    "train-exp005": Job(
        commands=_train(EXP005),
        description="exp005 の学習（exp004 ＋ 左右反転、GPU T4×2）",
        gpu=True,
        timeout_sec=2 * 3600,
        input_jobs=["preprocess", "localize-slices", "series-geometry"],
        with_folds=True,
    ),
    "train-exp006": Job(
        commands=_train(EXP006),
        description="exp006 の学習（exp005 を 8エポック、GPU T4×2）",
        gpu=True,
        timeout_sec=2 * 3600,
        input_jobs=["preprocess", "localize-slices", "series-geometry"],
        with_folds=True,
    ),
    "train-exp007": Job(
        commands=_train(EXP007),
        description="exp007 の学習（exp006 のバックボーンを B2 に、fold 0、GPU T4×2）",
        gpu=True,
        timeout_sec=int(3.5 * 3600),
        input_jobs=["preprocess", "localize-slices", "series-geometry"],
        with_folds=True,
    ),
    "preprocess-crop": Job(
        commands=[
            [
                "python",
                "-m",
                "rsna_aneurysm.cli",
                "preprocess",
                "--exp",
                EXP008,
                *KAGGLE_PATHS,
                "--n-jobs",
                "4",
            ]
        ],
        description="前処理（全シリーズ、頭部のあたりを切り出してから 256px。exp008 用、CPU）",
        timeout_sec=12 * 3600,
    ),
    "train-exp008": Job(
        commands=_train(EXP008),
        description="exp008 の学習（exp007 ＋ 頭部の切り出し、fold 0、GPU T4×2）",
        gpu=True,
        timeout_sec=int(3.5 * 3600),
        input_jobs=["preprocess-crop", "localize-slices", "series-geometry"],
        with_folds=True,
    ),
    "train-exp009": Job(
        commands=_train(EXP009),
        description="exp009 の学習（exp008 ＋ 面内の回転 ±25度、fold 0、GPU T4×2）",
        gpu=True,
        timeout_sec=int(3.5 * 3600),
        input_jobs=["preprocess-crop", "localize-slices", "series-geometry"],
        with_folds=True,
    ),
    "preprocess-z96": Job(
        commands=[
            [
                "python",
                "-m",
                "rsna_aneurysm.cli",
                "preprocess",
                "--exp",
                EXP010,
                *KAGGLE_PATHS,
                "--n-jobs",
                "4",
            ]
        ],
        description="前処理（全シリーズ、96スライス、頭部の切り出し、256px。exp010 用、CPU）",
        timeout_sec=12 * 3600,
    ),
    "train-exp010": Job(
        # 勾配チェックポイントを初めて使うので、先にモデルのテストを通してから学習する
        commands=[["python", "-m", "pytest", "-q", "-rs", "tests/test_cnn25d.py"], *_train(EXP010)],
        description="exp010 の学習（exp009 のスライスを 96 枚に、fold 0、GPU T4×2）",
        gpu=True,
        timeout_sec=int(6 * 3600),  # exp009 の約1.5倍 ＋ 勾配チェックポイントで約3割遅くなる分
        input_jobs=["preprocess-z96", "localize-slices", "series-geometry"],
        with_folds=True,
    ),
    "train-exp011": Job(
        # GRU のまとめ方を初めて使うので、先にモデルのテストを通してから学習する
        commands=[["python", "-m", "pytest", "-q", "-rs", "tests/test_cnn25d.py"], *_train(EXP011)],
        description="exp011 の学習（exp010 のまとめ方を双方向 GRU ＋ max に、fold 0、GPU T4×2）",
        gpu=True,
        timeout_sec=int(5 * 3600),  # exp010 は 184分。GRU の分はわずか
        input_jobs=["preprocess-z96", "localize-slices", "series-geometry"],
        with_folds=True,
    ),
    "train-exp012": Job(
        commands=[["python", "-m", "pytest", "-q", "-rs", "tests/test_cnn25d.py"], *_train(EXP012)],
        description="exp012 の学習（exp010 の補助の正解をガウスに、fold 0、GPU T4×2）",
        gpu=True,
        timeout_sec=int(5 * 3600),  # exp010 は 184分
        input_jobs=["preprocess-z96", "localize-slices", "series-geometry"],
        with_folds=True,
    ),
    "train-exp013": Job(
        commands=[["python", "-m", "pytest", "-q", "-rs", "tests/test_cnn25d.py"], *_train(EXP013)],
        description="exp013 の学習（exp012 のデータ拡張を強める、fold 0、GPU T4×2）",
        gpu=True,
        timeout_sec=int(5 * 3600),  # exp012 は 165分
        input_jobs=["preprocess-z96", "localize-slices", "series-geometry"],
        with_folds=True,
    ),
    "train-exp014": Job(
        commands=[
            ["python", "-m", "pytest", "-q", "-rs", "tests/test_cnn25d.py"],
            # 1段目の重みを探して outputs/<1段目の実験名>/ にリンクする（設定の {output_root}/... で読む）（コンペのデータの下は大きいので潜らない）
            [
                "bash",
                "-c",
                "set -e; mkdir -p /kaggle/working/outputs/exp013_cnn25d_z96_gauss_aug; f=$(find /kaggle/input -path '*/"
                + COMPETITION
                + "' -prune -o -path '*exp013_cnn25d_z96_gauss_aug/fold0.pt' -print | head -1);"
                ' test -n "$f"; ln -sf "$f" /kaggle/working/outputs/exp013_cnn25d_z96_gauss_aug/fold0.pt; ls -l /kaggle/working/outputs/exp013_cnn25d_z96_gauss_aug',
            ],
            *_train(EXP014),
        ],
        description="exp014 の学習（exp013 の encoder を固定し、GRU と頭だけを学習、fold 0、GPU T4×2）",
        gpu=True,
        timeout_sec=int(4 * 3600),  # encoder の逆伝播がないので exp013（165分）より短いはず
        input_jobs=["preprocess-z96", "localize-slices", "series-geometry", "train-exp013"],
        with_folds=True,
    ),
    "preprocess-z96-head": Job(
        commands=[
            [
                "python",
                "-m",
                "rsna_aneurysm.cli",
                "preprocess",
                "--exp",
                EXP015,
                *KAGGLE_PATHS,
                "--n-jobs",
                "4",
            ]
        ],
        description="前処理（全シリーズ、96スライス、シリーズごとの頭の外枠に対する割合で切り出し、256px。exp015 用、CPU）",
        timeout_sec=12 * 3600,
    ),
    "train-exp015": Job(
        commands=[["python", "-m", "pytest", "-q", "-rs", "tests/test_cnn25d.py"], *_train(EXP015)],
        description="exp015 の学習（exp013 の切り出しを頭の外枠に、fold 0、GPU T4×2）",
        gpu=True,
        timeout_sec=int(5 * 3600),  # exp013 は 165分
        input_jobs=["preprocess-z96-head", "localize-slices", "series-geometry"],
        with_folds=True,
    ),
    "train-exp017": Job(
        commands=[["python", "-m", "pytest", "-q", "-rs", "tests/test_cnn25d.py"], *_train(EXP017)],
        description="exp017 の学習（exp015 の画像のモデルを EfficientNet-B3 に、fold 0、GPU T4×2）",
        gpu=True,
        timeout_sec=int(7 * 3600),  # exp015（B2）は 168分。B3 は 1.3〜1.5 倍の見込み
        input_jobs=["preprocess-z96-head", "localize-slices", "series-geometry"],
        with_folds=True,
    ),
    "train-exp016": Job(
        commands=[
            ["python", "-m", "pytest", "-q", "-rs", "tests/test_cnn25d.py"],
            # 1段目（exp015）の重みを探して outputs/<1段目の実験名>/ にリンクする
            [
                "bash",
                "-c",
                "set -e; mkdir -p /kaggle/working/outputs/exp015_cnn25d_z96_headcrop; f=$(find /kaggle/input -path '*/"
                + COMPETITION
                + "' -prune -o -path '*exp015_cnn25d_z96_headcrop/fold0.pt' -print | head -1);"
                ' test -n "$f"; ln -sf "$f" /kaggle/working/outputs/exp015_cnn25d_z96_headcrop/fold0.pt; ls -l /kaggle/working/outputs/exp015_cnn25d_z96_headcrop',
            ],
            *_train(EXP016),
        ],
        description="exp016 の学習（exp015 の encoder を固定し、GRU と頭だけを学習、fold 0、GPU T4×2）",
        gpu=True,
        timeout_sec=int(4 * 3600),  # exp014 は 68分
        input_jobs=["preprocess-z96-head", "localize-slices", "series-geometry", "train-exp015"],
        with_folds=True,
    ),
    "train-exp018": Job(
        commands=[
            ["python", "-m", "pytest", "-q", "-rs", "tests/test_cnn25d.py"],
            # 1段目（exp017）の重みを探して outputs/<1段目の実験名>/ にリンクする
            [
                "bash",
                "-c",
                "set -e; mkdir -p /kaggle/working/outputs/exp017_cnn25d_z96_headcrop_b3; f=$(find /kaggle/input -path '*/"
                + COMPETITION
                + "' -prune -o -path '*exp017_cnn25d_z96_headcrop_b3/fold0.pt' -print | head -1);"
                ' test -n "$f"; ln -sf "$f" /kaggle/working/outputs/exp017_cnn25d_z96_headcrop_b3/fold0.pt; ls -l /kaggle/working/outputs/exp017_cnn25d_z96_headcrop_b3',
            ],
            *_train(EXP018),
        ],
        description="exp018 の学習（exp017 の B3 の encoder を固定し、GRU と頭だけを学習、fold 0、GPU T4×2）",
        gpu=True,
        timeout_sec=int(4 * 3600),  # exp016 は約 70分
        input_jobs=["preprocess-z96-head", "localize-slices", "series-geometry", "train-exp017"],
        with_folds=True,
    ),
    "train-exp019": Job(
        commands=[["python", "-m", "pytest", "-q", "-rs", "tests/test_cnn25d.py"], *_train(EXP019)],
        description="exp019 の学習（exp017 を 6 エポックに、fold 0、GPU T4×2）",
        gpu=True,
        timeout_sec=int(6 * 3600),  # exp017 の fold 0 は 268分。その約 3/4 の見込み
        input_jobs=["preprocess-z96-head", "localize-slices", "series-geometry"],
        with_folds=True,
    ),
    "train-exp020": Job(
        commands=[["python", "-m", "pytest", "-q", "-rs", "tests/test_cnn25d.py"], *_train(EXP020)],
        description="exp020 の学習（exp017 の画像のモデルを ConvNeXt-nano に、fold 0、GPU T4×2）",
        gpu=True,
        timeout_sec=int(8 * 3600),  # B3（268分）と同じくらいの見込み。余裕をみる
        input_jobs=["preprocess-z96-head", "localize-slices", "series-geometry"],
        with_folds=True,
    ),
    # 128 スライスの前処理。全部で約 22GB の見込みで、1つのジョブの出力の上限（20GB）を超えるので 2 つに分ける
    **{
        f"preprocess-z128-head-{k}": Job(
            commands=[
                [
                    "python",
                    "-m",
                    "rsna_aneurysm.cli",
                    "preprocess",
                    "--exp",
                    EXP021,
                    *KAGGLE_PATHS,
                    "--n-jobs",
                    "4",
                    "--shard",
                    f"{k}/2",
                ]
            ],
            description=f"前処理（128スライス・頭の切り出し・256px の半分 {k}/2。exp021 用、CPU）",
            timeout_sec=12 * 3600,
        )
        for k in (0, 1)
    },
    "train-exp021": Job(
        commands=[["python", "-m", "pytest", "-q", "-rs", "tests/test_cnn25d.py"], *_train(EXP021)],
        description="exp021 の学習（exp015 のスライスを 96 → 128 枚に、fold 0、GPU T4×2）",
        gpu=True,
        timeout_sec=int(7 * 3600),  # exp015 は 168分。枚数 4/3 倍で約 225分の見込み
        input_jobs=[
            "preprocess-z128-head-0",
            "preprocess-z128-head-1",
            "localize-slices",
            "series-geometry",
        ],
        with_folds=True,
    ),
    "train-exp022": Job(
        commands=[
            ["python", "-m", "pytest", "-q", "-rs", "tests/test_cnn25d.py"],
            # 1段目（exp015）の重みを探して outputs/<1段目の実験名>/ にリンクする（exp016 と同じ）
            [
                "bash",
                "-c",
                "set -e; mkdir -p /kaggle/working/outputs/exp015_cnn25d_z96_headcrop; f=$(find /kaggle/input -path '*/"
                + COMPETITION
                + "' -prune -o -path '*exp015_cnn25d_z96_headcrop/fold0.pt' -print | head -1);"
                ' test -n "$f"; ln -sf "$f" /kaggle/working/outputs/exp015_cnn25d_z96_headcrop/fold0.pt; ls -l /kaggle/working/outputs/exp015_cnn25d_z96_headcrop',
            ],
            *_train(EXP022),
        ],
        description="exp022 の学習（exp016 の GRU を Transformer に、fold 0、GPU T4×2）",
        gpu=True,
        timeout_sec=int(4 * 3600),  # exp016 は 74分
        input_jobs=["preprocess-z96-head", "localize-slices", "series-geometry", "train-exp015"],
        with_folds=True,
    ),
    # exp015 の残りの fold（fold 0 は train-exp015）。1つの Notebook は 12時間までなので 2 つに分ける。
    # 学習のメモリはエポックごとに増えるので、fold ごとに別のプロセスで学習する（同じプロセスで 2 fold 回すと足りなくなる）
    "train-exp015-f12": Job(
        commands=[[*_train(EXP015)[0], "--folds", "1"], [*_train(EXP015)[0], "--folds", "2"]],
        description="exp015 の学習（fold 1・2、別々のプロセス、GPU T4×2）",
        gpu=True,
        timeout_sec=int(11.5 * 3600),  # 1 fold 約 2.8時間
        input_jobs=["preprocess-z96-head", "localize-slices", "series-geometry"],
        with_folds=True,
    ),
    "train-exp015-f34": Job(
        commands=[[*_train(EXP015)[0], "--folds", "3"], [*_train(EXP015)[0], "--folds", "4"]],
        description="exp015 の学習（fold 3・4、別々のプロセス、GPU T4×2）",
        gpu=True,
        timeout_sec=int(11.5 * 3600),
        input_jobs=["preprocess-z96-head", "localize-slices", "series-geometry"],
        with_folds=True,
    ),
    # exp017（B3）の残りの fold（fold 0 は train-exp017）。exp016 とのアンサンブル用
    "train-exp017-f12": Job(
        commands=[[*_train(EXP017)[0], "--folds", "1"], [*_train(EXP017)[0], "--folds", "2"]],
        description="exp017 の学習（B3、fold 1・2、別々のプロセス、GPU T4×2）",
        gpu=True,
        timeout_sec=int(11.5 * 3600),  # fold 0 は 268分。2 fold で約 9時間
        input_jobs=["preprocess-z96-head", "localize-slices", "series-geometry"],
        with_folds=True,
    ),
    "train-exp017-f34": Job(
        commands=[[*_train(EXP017)[0], "--folds", "3"], [*_train(EXP017)[0], "--folds", "4"]],
        description="exp017 の学習（B3、fold 3・4、別々のプロセス、GPU T4×2）",
        gpu=True,
        timeout_sec=int(11.5 * 3600),  # fold 0 は 268分。2 fold で約 9時間
        input_jobs=["preprocess-z96-head", "localize-slices", "series-geometry"],
        with_folds=True,
    ),
    # exp016 の残りの fold（fold 0 は train-exp016）。1段目は train-exp015-f12 / -f34 の fold{1..4}.pt
    "train-exp016-f1234": Job(
        commands=[
            [
                "bash",
                "-c",
                "set -e; mkdir -p /kaggle/working/outputs/exp015_cnn25d_z96_headcrop; for f in $(find /kaggle/input -path '*/"
                + COMPETITION
                + "' -prune -o -path '*exp015_cnn25d_z96_headcrop/fold*.pt' -print);"
                ' do ln -sf "$f" /kaggle/working/outputs/exp015_cnn25d_z96_headcrop/$(basename "$f"); done; ls -l /kaggle/working/outputs/exp015_cnn25d_z96_headcrop;'
                " for k in 1 2 3 4; do test -e /kaggle/working/outputs/exp015_cnn25d_z96_headcrop/fold$k.pt; done",
            ],
            *[[*_train(EXP016)[0], "--folds", str(k)] for k in (1, 2, 3, 4)],
        ],
        description="exp016 の学習（fold 1〜4、別々のプロセス、GPU T4×2）",
        gpu=True,
        timeout_sec=int(8 * 3600),  # 1 fold 約 1.25時間
        input_jobs=[
            "preprocess-z96-head",
            "localize-slices",
            "series-geometry",
            "train-exp015-f12",
            "train-exp015-f34",
        ],
        with_folds=True,
    ),
    "audit-series": Job(
        commands=[
            [
                "python",
                "-m",
                "rsna_aneurysm.audit",
                "--exp",
                EXP012,
                *KAGGLE_PATHS,
                "--n-jobs",
                "4",
            ]
        ],
        description="シリーズに他と違うスライスが混ざっていないかをヘッダーだけで調べる（CPU）",
        timeout_sec=6 * 3600,  # 全ファイルのヘッダー（約100万枚）。前処理の 1.9時間より短いはず
    ),
    "eval-tta-exp009": Job(
        # train-exp009 の出力（outputs/exp009_cnn25d_crop_rot25/fold0.pt）と前処理済みのボリュームを入力にする
        commands=[
            [
                "bash",
                "-c",
                "python scripts/eval_tta.py "
                + EXP009
                + " "
                + KAGGLE_PATHS[1]
                + " $(find /kaggle/input"
                " -path '*/"
                + COMPETITION
                + "' -prune -o -path '*exp009_cnn25d_crop_rot25/fold0.pt'"
                " -print | head -1) 0",
            ]
        ],
        description="左右反転の TTA が効くか、fold 0 の検証データで確かめる（exp009 の重み、CPU）",
        timeout_sec=6 * 3600,
        input_jobs=["train-exp009", "preprocess-crop", "series-geometry"],
        with_folds=True,
    ),
    # 拡大・縮小の TTA（倍率 0.9 / 1.1。どれも左右反転との平均）が効くかを fold 0 で確かめる。
    # CPU だと 1 シリーズ × 1 回の予測が約 20秒で、2 モデル × 6 回 × 870 件は 12時間に収まらないので GPU で回す
    "eval-tta-zoom": Job(
        commands=[
            [
                "bash",
                "-c",
                "python scripts/eval_tta_zoom.py "
                + EXP016
                + " "
                + KAGGLE_PATHS[1]
                + " $(find /kaggle/input -path '*/"
                + COMPETITION
                + "' -prune -o -path '*exp016_cnn25d_z96_headcrop_gru2stage/fold0.pt' -print | head -1)"
                " /kaggle/working/outputs/tta_zoom_exp016_fold0.csv 0 1.0,0.9,1.1",
            ],
            [
                "bash",
                "-c",
                "python scripts/eval_tta_zoom.py "
                + EXP017
                + " "
                + KAGGLE_PATHS[1]
                + " $(find /kaggle/input -path '*/"
                + COMPETITION
                + "' -prune -o -path '*exp017_cnn25d_z96_headcrop_b3/fold0.pt' -print | head -1)"
                " /kaggle/working/outputs/tta_zoom_exp017_fold0.csv 0 1.0,0.9,1.1",
            ],
        ],
        description="拡大・縮小の TTA を fold 0 で確かめる（exp016・exp017 の fold0 の重み、GPU T4×2）",
        gpu=True,
        timeout_sec=int(3 * 3600),
        input_jobs=["train-exp016", "train-exp017", "preprocess-z96-head", "series-geometry"],
        with_folds=True,
    ),
    "eval-clean-exp016": Job(
        commands=[["python", "scripts/eval_clean.py", EXP016, KAGGLE_PATHS[1]]],
        description="スライスの掃除で予測が変わるかを、向きが混ざった・位置が重なったシリーズだけで確かめる（exp016 の重み、CPU）",
        timeout_sec=2 * 3600,
        input_jobs=["train-exp016", "train-exp016-f1234", "audit-series"],
        with_folds=True,
    ),
    "diag-memory": Job(
        commands=[["python", "scripts/diag_memory.py", EXP006, KAGGLE_PATHS[1]]],
        description="メモリがたまる原因の診断（DataLoader だけを3エポック、CPU）",
        timeout_sec=3600,
        input_jobs=["preprocess", "localize-slices", "series-geometry"],
        with_folds=True,
    ),
    "diag-memory-train": Job(
        commands=[["python", "scripts/diag_memory.py", "--train", EXP006, KAGGLE_PATHS[1], "200"]],
        description="メモリがたまる原因の診断（CPU で本物のデータを学習。ふつう / スレッドの中で各200ステップ）",
        timeout_sec=3 * 3600,
        input_jobs=["preprocess", "localize-slices", "series-geometry"],
        with_folds=True,
    ),
    "diag-memory-arena": Job(
        commands=[
            ["python", "scripts/diag_memory.py", "--train", EXP006, KAGGLE_PATHS[1], "150", "2"]
        ],
        description="直し方の確認：arena の数を 2 までにして、スレッドの中で 150 ステップ（CPU）",
        timeout_sec=3 * 3600,
        input_jobs=["preprocess", "localize-slices", "series-geometry"],
        with_folds=True,
    ),
    "train-exp006-f1234": Job(
        commands=[[*_train(EXP006)[0], "--folds", "1", "2", "3", "4"]],
        description="exp006 の残りの fold 1〜4（1プロセスで連続。fold 2 の途中でメモリ不足で止まった）",
        gpu=True,
        timeout_sec=int(5.5 * 3600),
        input_jobs=["preprocess", "localize-slices", "series-geometry"],
        with_folds=True,
    ),
    "train-exp006-f234": Job(
        # fold ごとに別プロセスで回して、メモリが fold をまたいでたまらないようにする。
        # oof.csv は毎回上書きされるので、fold ごとの名前でコピーして残す
        commands=[
            cmd
            for k in ("2", "3", "4")
            for cmd in (
                [*_train(EXP006)[0], "--folds", k],
                [
                    "cp",
                    "/kaggle/working/outputs/exp006_cnn25d_flip_8ep/oof.csv",
                    f"/kaggle/working/oof_exp006_fold{k}.csv",
                ],
            )
        ],
        description="exp006 の残りの fold 2〜4（fold ごとに別プロセス、GPU T4×2）",
        gpu=True,
        timeout_sec=int(4.5 * 3600),  # 1 fold 約73分 × 3
        input_jobs=["preprocess", "localize-slices", "series-geometry"],
        with_folds=True,
    ),
    **{
        f"train-exp009-f{''.join(ks)}": Job(
            # fold ごとに別プロセス（メモリが fold をまたいでたまらないように）。2つのノートブックに分けて並行に回す。
            # oof.csv は毎回上書きされるので、fold ごとの名前でコピーして残す
            commands=[
                cmd
                for k in ks
                for cmd in (
                    [*_train(EXP009)[0], "--folds", k],
                    [
                        "cp",
                        "/kaggle/working/outputs/exp009_cnn25d_crop_rot25/oof.csv",
                        f"/kaggle/working/oof_exp009_fold{k}.csv",
                    ],
                )
            ],
            description=f"exp009 の fold {'・'.join(ks)}（fold ごとに別プロセス、GPU T4×2）",
            gpu=True,
            timeout_sec=int(4.5 * 3600),  # 1 fold 約100分 × 2
            input_jobs=["preprocess-crop", "localize-slices", "series-geometry"],
            with_folds=True,
        )
        for ks in (("1", "2"), ("3", "4"))
    },
    "predict-check-exp007": Job(
        # train-exp007 の出力（outputs/exp007_cnn25d_b2/fold0.pt）を入力にする。
        # コンペのデータの下は大きいので find で飛ばす
        commands=[
            [
                "bash",
                "-c",
                "python -m rsna_aneurysm.cli predict --exp "
                + EXP007
                + " "
                + " ".join(KAGGLE_PATHS)
                + " --fold 0 --device cpu --checkpoints $(find /kaggle/input"
                " -path '*/" + COMPETITION + "' -prune -o -path '*exp007_cnn25d_b2/fold0.pt' -print"
                " | head -1)",
            ]
        ],
        description="DICOM から直接の推論で fold 0 のスコアが CV と同じか確かめる（exp007 の重み、CPU）",
        timeout_sec=4 * 3600,
        input_jobs=["train-exp007"],
        with_folds=True,
    ),
    "predict-check-exp009": Job(
        # DICOM から直接の推論（左右反転の TTA つき）で、fold 0 のスコアが eval-tta-exp009 の 0.7707 と同じか確かめる
        commands=[
            [
                "bash",
                "-c",
                "python -m rsna_aneurysm.cli predict --exp "
                + EXP009
                + " "
                + " ".join(KAGGLE_PATHS)
                + " --fold 0 --device cpu --checkpoints $(find /kaggle/input"
                " -path '*/"
                + COMPETITION
                + "' -prune -o -path '*exp009_cnn25d_crop_rot25/fold0.pt'"
                " -print | head -1)",
            ]
        ],
        description="DICOM から直接の推論（TTA つき）で fold 0 のスコアを確かめる（exp009 の重み、CPU）",
        timeout_sec=8 * 3600,
        input_jobs=["train-exp009"],
        with_folds=True,
    ),
    "profile-predict": Job(
        commands=[
            [
                "bash",
                "-c",
                "python scripts/profile_predict.py "
                + EXP007
                + " "
                + KAGGLE_PATHS[1]
                + " $(find /kaggle/input"
                " -path '*/" + COMPETITION + "' -prune -o -path '*exp007_cnn25d_b2/fold0.pt' -print"
                " | head -1) 30",
            ]
        ],
        description="推論の工程ごとの時間を測る（exp007 の重み、30 シリーズ、CPU）",
        timeout_sec=3600,
        input_jobs=["train-exp007"],
    ),
    "profile-predict-gpu": Job(
        commands=[
            [
                "bash",
                "-c",
                "python scripts/profile_predict.py "
                + EXP007
                + " "
                + KAGGLE_PATHS[1]
                + " $(find /kaggle/input"
                " -path '*/" + COMPETITION + "' -prune -o -path '*exp007_cnn25d_b2/fold0.pt' -print"
                " | head -1) 60 8",
            ]
        ],
        description="提出と同じ条件（GPU、DICOM を 8 スレッドで読む）で推論の工程ごとの時間を測る（60 シリーズ）",
        gpu=True,
        timeout_sec=3600,
        input_jobs=["train-exp007"],
    ),
    "profile-workers": Job(
        commands=[
            ["python", "scripts/profile_predict.py", "--workers", EXP007, KAGGLE_PATHS[1], "80"]
        ],
        description="DICOM を並行に読む数ごとの時間と、結果が同じかを確かめる（80 シリーズ、CPU）",
        timeout_sec=3600,
    ),
    "submit-exp007-check": Job(
        commands=[],
        description="提出用ノートブックの確認（exp007 の重み、インターネットなし、CPU、評価用 API で数シリーズ）",
        internet=False,
        timeout_sec=3600,
        input_jobs=["train-exp007"],
        submit_exp=EXP007,
    ),
    "submit-exp007": Job(
        commands=[],
        description="提出用ノートブック（exp007 の重み、インターネットなし、GPU T4）。提出は人間の許可を取ってから",
        gpu=True,
        internet=False,
        timeout_sec=3600,
        input_jobs=["train-exp007"],
        submit_exp=EXP007,
    ),
    "submit-exp009-check": Job(
        commands=[],
        description="提出用ノートブックの確認（exp009 の重み・左右反転の TTA、インターネットなし、CPU、評価用 API で数シリーズ）",
        internet=False,
        timeout_sec=3600,
        input_jobs=["train-exp009"],
        submit_exp=EXP009,
    ),
    "submit-exp009": Job(
        commands=[],
        description="提出用ノートブック（exp009 の重み・左右反転の TTA、インターネットなし、GPU T4）。提出は人間の許可を取ってから",
        gpu=True,
        internet=False,
        timeout_sec=3600,
        input_jobs=["train-exp009"],
        submit_exp=EXP009,
    ),
    "submit-exp009-5fold": Job(
        commands=[],
        description="提出用ノートブック（exp009 の 5 fold の重みの平均・左右反転の TTA、インターネットなし、GPU T4）。提出は人間の許可を取ってから",
        gpu=True,
        internet=False,
        timeout_sec=3600,
        input_jobs=["train-exp009", "train-exp009-f12", "train-exp009-f34"],
        submit_exp=EXP009,
    ),
    "submit-exp016-check": Job(
        commands=[],
        description="提出用ノートブックの確認（exp016 の 5 fold・左右反転の TTA、インターネットなし、CPU、評価用 API で数シリーズ）",
        internet=False,
        timeout_sec=3600,
        input_jobs=["train-exp016", "train-exp016-f1234"],
        submit_exp=EXP016,
    ),
    "submit-exp016-5fold": Job(
        commands=[],
        description="提出用ノートブック（exp016 の 5 fold の重みの平均・左右反転の TTA、インターネットなし、GPU T4）。提出は人間の許可を取ってから",
        gpu=True,
        internet=False,
        timeout_sec=3600,
        input_jobs=["train-exp016", "train-exp016-f1234"],
        submit_exp=EXP016,
    ),
    "submit-ens016-017-check": Job(
        commands=[],
        description="提出用ノートブックの確認（exp016 ＋ exp017 の 5 fold ずつ・左右反転の TTA、インターネットなし、CPU、評価用 API で数シリーズ）",
        internet=False,
        timeout_sec=3600,
        input_jobs=ENS016_017_INPUTS,
        submit_exp=EXP016,
        submit_extra_exps=[EXP017],
    ),
    "submit-ens016-017": Job(
        commands=[],
        description="提出用ノートブック（exp016 ＋ exp017 の 5 fold ずつ、10 個の重みの平均・左右反転の TTA、インターネットなし、GPU T4）。提出は人間の許可を取ってから",
        gpu=True,
        internet=False,
        timeout_sec=3600,
        input_jobs=ENS016_017_INPUTS,
        submit_exp=EXP016,
        submit_extra_exps=[EXP017],
    ),
    # 拡大・縮小の TTA（倍率 1.0 / 0.9 / 1.1 の平均、どれも左右反転つき）。fold 0 の OOF で 0.8135 → 0.8198（2026-12-13）
    "submit-ens016-017-zoom-check": Job(
        commands=[],
        description="提出用ノートブックの確認（exp016 ＋ exp017・左右反転 ＋ 拡大・縮小の TTA、インターネットなし、CPU、評価用 API で数シリーズ）",
        internet=False,
        timeout_sec=3 * 3600,
        input_jobs=ENS016_017_INPUTS,
        submit_exp=EXP016,
        submit_extra_exps=[EXP017],
        submit_tta_scales=[1.0, 0.9, 1.1],
    ),
    "submit-ens016-017-zoom": Job(
        commands=[],
        description="提出用ノートブック（exp016 ＋ exp017 の 5 fold ずつ・左右反転 ＋ 拡大・縮小 0.9 / 1.1 の TTA、"
        "インターネットなし、GPU T4）。送ると train の 30 シリーズで時間を測る。提出は人間の許可を取ってから",
        gpu=True,
        internet=False,
        timeout_sec=3600,
        input_jobs=ENS016_017_INPUTS,
        submit_exp=EXP016,
        submit_extra_exps=[EXP017],
        submit_tta_scales=[1.0, 0.9, 1.1],
        submit_n_local=30,
    ),
    "submit-ens016-017-009": Job(
        commands=[],
        description="提出用ノートブック（exp016・exp017・exp009 の 5 fold ずつ、重み 0.4 / 0.4 / 0.2・左右反転の TTA、"
        "exp009 だけ前処理が違うので DICOM を2回読む、インターネットなし、GPU T4）。提出は人間の許可を取ってから",
        gpu=True,
        internet=False,
        timeout_sec=3600,
        input_jobs=ENS016_017_009_INPUTS,
        submit_exp=EXP016,
        submit_extra_exps=[EXP017, EXP009],
        submit_weights=ENS016_017_009_WEIGHTS,
    ),
    **{
        f"submit-diag-{d}": Job(
            commands=[],
            description="時間切れの原因の診断用の提出（推論なし・陽性率だけ、/kaggle/shared を"
            + ("毎回消す" if d == "rmtree" else "消さない")
            + "、CPU）",
            internet=False,
            timeout_sec=3600,
            input_jobs=["train-exp007"],
            submit_exp=EXP007,
            submit_diag=d,
        )
        for d in ("rmtree", "keep")
    },
}
FOLDS_CSV = REPO_ROOT / "data" / "processed" / "folds.csv"

RUNNER_TEMPLATE = '''\
"""rsna-aneurysm のジョブ「{job}」（scripts/kaggle_job.py が自動生成。手で編集しない）"""
import base64, importlib.util, io, json, os, subprocess, sys, tarfile, time

PAYLOAD = "{payload}"
COMMANDS = {commands}
FOLDS_CSV = "{folds}"
VOLUME_INPUT = {volume_input}
WORK = "/tmp/repo"
LOG = "/kaggle/working/job_log.txt"

def log(msg):
    print(msg, flush=True)
    with open(LOG, "a") as f:
        f.write(msg + "\\n")

with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD)), mode="r:gz") as tar:
    tar.extractall(WORK, filter="data")

# Kaggle に無い・古い依存だけ入れる（インターネットが必要）
need = []
try:
    import pydicom
    if int(pydicom.__version__.split(".")[0]) < 3:
        need.append("pydicom>=3")
except ImportError:
    need.append("pydicom>=3")
for mod, pkg in [("pytest", "pytest"), ("timm", "timm")]:
    if importlib.util.find_spec(mod) is None:
        need.append(pkg)
if need:
    log(f"pip install {{need}}")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=False)

env = dict(os.environ, PYTHONPATH=os.path.join(WORK, "src"))

# 前処理済みボリューム（読み取り専用の入力）と folds.csv を /tmp/processed にまとめる
if FOLDS_CSV or VOLUME_INPUT:
    import glob
    proc_root = "/tmp/processed"
    os.makedirs(proc_root, exist_ok=True)
    env["RSNA_PROCESSED_ROOT"] = proc_root
    if FOLDS_CSV:
        with open(os.path.join(proc_root, "folds.csv"), "wb") as f:
            f.write(base64.b64decode(FOLDS_CSV))
        log("folds.csv を配置しました")
    if VOLUME_INPUT:
        hits = set()
        for depth in range(1, 5):
            hits.update(h for h in glob.glob("/kaggle/input/" + "*/" * depth + "volumes_z*_s*") if os.path.isdir(h))
        groups = {{}}
        for h in sorted(hits):
            groups.setdefault(os.path.basename(h), []).append(h)
            log(f"入力のボリューム: {{h}}（{{len(glob.glob(os.path.join(h, '*.npz')))}} 件）")
        for name, hs in groups.items():
            dst = os.path.join(proc_root, name)
            if len(hs) == 1:
                os.symlink(hs[0], dst)
                continue
            # 同じ名前のフォルダが複数（前処理を分けたジョブ）→ npz を 1 つずつリンクしてまとめる
            os.makedirs(dst, exist_ok=True)
            n = 0
            for h in hs:
                for f in glob.glob(os.path.join(h, "*.npz")):
                    link = os.path.join(dst, os.path.basename(f))
                    if not os.path.exists(link):
                        os.symlink(f, link)
                        n += 1
            log(f"まとめたボリューム: {{dst}}（{{len(hs)}} フォルダ、{{n}} 件）")
        if not hits:
            log("警告: 入力に前処理済みボリュームが見つかりません")
        for name in ("localizer_slices.csv", "series_geometry.csv"):
            found = sorted(
                h for d in range(1, 5) for h in glob.glob("/kaggle/input/" + "*/" * d + name)
            )
            for h in found[:1]:
                os.symlink(h, os.path.join(proc_root, name))
                log(f"入力の表: {{h}}")
versions = subprocess.run(
    [sys.executable, "-c",
     "import sys, torch, timm, pydicom, numpy, sklearn; "
     "print('python', sys.version.split()[0], '| torch', torch.__version__, '| cuda', torch.cuda.is_available(), "
     "'| timm', timm.__version__, '| pydicom', pydicom.__version__, '| numpy', numpy.__version__, "
     "'| sklearn', sklearn.__version__)"],
    capture_output=True, text=True, env=env,
)
log((versions.stdout or versions.stderr).strip())

summary = {{"job": "{job}", "commands": []}}
status = 0
for cmd in COMMANDS:
    cmd = [sys.executable if c == "python" else c for c in cmd]
    log("$ " + " ".join(cmd))
    start = time.time()
    proc = subprocess.Popen(cmd, cwd=WORK, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        log(line.rstrip())
    rc = proc.wait()
    summary["commands"].append({{"cmd": " ".join(cmd), "returncode": rc, "seconds": round(time.time() - start, 1)}})
    log(f"終了コード {{rc}}（{{time.time() - start:.0f}}秒）")
    if rc != 0:
        status = rc
        break
summary["status"] = "ok" if status == 0 else "failed"
results = os.path.join(WORK, "experiments", "results.jsonl")
if os.path.exists(results):  # Kaggle の上で記録された実験結果（手元で import-results で取り込む）
    with open(results) as src, open("/kaggle/working/results_new.jsonl", "w") as dst:
        dst.write(src.read())
with open("/kaggle/working/job_summary.json", "w") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
log(f"ジョブ全体: {{summary['status']}}")
'''

SUBMIT_TEMPLATE = '''\
"""rsna-aneurysm の提出用ノートブック「{job}」（scripts/kaggle_job.py が自動生成。手で編集しない）

インターネットなしで動く（torch・timm・pydicom は Kaggle に入っているものを使う）。
重みは入力（学習ジョブの出力）の fold*.pt。評価用 API（kaggle_evaluation）にシリーズを1つずつ渡されて推論する。
"""
import base64, glob, io, os, sys, tarfile, time

PAYLOAD = "{payload}"
EXP = "{exp}"
ENTRIES = {entries}  # 混ぜる実験：設定ファイル・重みのフォルダ名（実験名）・実験の重み
TTA_SCALES = {tta_scales}  # 拡大・縮小の TTA の倍率（None なら設定ファイルのまま）
N_LOCAL = {n_local}
WORK = "/tmp/repo"

with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD)), mode="r:gz") as tar:
    tar.extractall(WORK, filter="data")
sys.path.insert(0, os.path.join(WORK, "src"))


def find(pattern, max_depth=5):
    """/kaggle/input の下を浅い順に探す（コンペのデータの下は大きいので深く潜らない）。"""
    for d in range(1, max_depth + 1):
        hits = sorted(glob.glob("/kaggle/input/" + "*/" * d + pattern))
        if hits:
            return hits
    return []


comp_dir = os.path.dirname(find("kaggle_evaluation/rsna_inference_server.py", 3)[0].rsplit("/", 1)[0])
sys.path.insert(0, comp_dir)
import kaggle_evaluation.rsna_inference_server  # noqa: E402

from rsna_aneurysm.config import load_config  # noqa: E402
from rsna_aneurysm.predict import build_ensemble, kaggle_predict_fn, submission_columns  # noqa: E402

os.chdir(WORK)  # configs/base.yaml を相対パスで読むため
cfg = load_config(EXP, paths="configs/paths/kaggle.yaml")


def make_predictor():
    # 学習ジョブの出力 outputs/<実験名>/fold*.pt を探す（コンペのデータの下は大きいので入らない）
    t0 = time.monotonic()
    ckpts = {{e["name"]: [] for e in ENTRIES}}
    for root, dirs, files in os.walk("/kaggle/input"):
        dirs[:] = sorted(d for d in dirs if os.path.join(root, d) != comp_dir)
        name = os.path.basename(root)
        if name in ckpts:
            ckpts[name] += [os.path.join(root, f) for f in sorted(files) if f.startswith("fold") and f.endswith(".pt")]
    entries = [
        (load_config(e["exp"], paths="configs/paths/kaggle.yaml"), ckpts[e["name"]], e["weight"])
        for e in ENTRIES
    ]
    predictor = build_ensemble(entries, tta_scales=TTA_SCALES)
    print(f"重みの読み込み: {{time.monotonic() - t0:.1f}}秒、拡大・縮小の TTA: {{TTA_SCALES}}", flush=True)
    return predictor


# 時間の上限：1シリーズ 60秒、全体 7.5時間（超えたら陽性率を返し、実行時間の制限を必ず守る）
# 列の順番は公式と同じにする（公式の評価指標は列を位置で突き合わせる）
COLUMNS = submission_columns(cfg)
fn = kaggle_predict_fn(make_predictor, series_timeout=60, total_budget=7.5 * 3600, columns=COLUMNS)
DIAG = "{diag}"
if DIAG:  # 診断用：全体の上限 0秒で、全シリーズを推論せず陽性率で返す（上限を超えた後と同じ流れ）
    fn = kaggle_predict_fn(
        make_predictor, shared_dir="/kaggle/shared" if DIAG == "rmtree" else None, total_budget=0,
        columns=COLUMNS,
    )
server = kaggle_evaluation.rsna_inference_server.RSNAInferenceServer(fn)

if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):
    server.serve()
else:
    # 確認用：train の先頭 N_LOCAL シリーズを、本番と同じ API の流れで推論する（スコアは見ない。動作確認だけ）
    import pandas as pd

    train = pd.read_csv(os.path.join(comp_dir, "train.csv"))
    test_csv = "/tmp/local_test.csv"
    train[["SeriesInstanceUID"]].head(N_LOCAL).to_csv(test_csv, index=False)
    os.chdir("/kaggle/working")
    t_local = time.monotonic()
    server.run_local_gateway((test_csv, os.path.join(comp_dir, "series")))
    print(f"手元の確認: {{N_LOCAL}} シリーズで {{time.monotonic() - t_local:.1f}}秒（重みの読み込みを含む）", flush=True)
    sub = pd.read_parquet("/kaggle/working/submission.parquet")
    print("submission.parquet:", sub.shape, list(sub.columns))
    assert list(sub.columns) == ["SeriesInstanceUID", *COLUMNS], "提出の列の順番が公式と違います"
    print("列の順番: 公式と同じ（13部位 → Aneurysm Present）")
    print(sub.drop(columns="SeriesInstanceUID").describe().loc[["min", "max"]].round(3).to_string())
    print("時間の上限で飛ばした件数:", fn.state)
'''


def kaggle(*args: str, check: bool = True) -> str:
    cmd = [sys.executable, "-m", "kaggle", *args]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = (proc.stdout + proc.stderr).strip()
    if check and proc.returncode != 0:
        raise SystemExit(f"kaggle {' '.join(args)} が失敗しました:\n{out}")
    return out


def username() -> str:
    m = re.search(r"username:\s*(\S+)", kaggle("config", "view"))
    if not m or m.group(1) == "None":
        raise SystemExit(
            "Kaggle のユーザー名が取れません。`kaggle auth login` などでログインしてください"
        )
    return m.group(1)


def slug(job: str) -> str:
    return f"rsna-aneurysm-{job}"


def missing_scripts(job: Job) -> list[str]:
    """ジョブのコマンドが使う scripts/*.py のうち、ノートブックに埋め込まれないもの。"""
    used = set()
    for cmd in job.commands:
        for part in cmd:
            used.update(re.findall(r"scripts/[\w.-]+\.py", part))
    return sorted(u for u in used if u not in PAYLOAD_PATHS)


def build_payload() -> str:
    buf = io.BytesIO()

    def skip(info: tarfile.TarInfo):
        parts = Path(info.name).parts
        if "__pycache__" in parts or info.name.endswith((".pyc", ".pyo")):
            return None
        return info

    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel in PAYLOAD_PATHS:
            tar.add(REPO_ROOT / rel, arcname=rel, filter=skip)
    return base64.b64encode(buf.getvalue()).decode()


def submit_entries(job: Job) -> list[dict]:
    """提出で混ぜる実験の一覧（設定ファイル・重みを探すフォルダ名＝実験名・実験の重み）。"""
    from rsna_aneurysm.config import load_config

    exps = [job.submit_exp, *job.submit_extra_exps]
    unknown = set(job.submit_weights) - set(exps)
    if unknown:
        raise SystemExit(f"submit_weights に混ぜない実験があります: {sorted(unknown)}")
    entries = []
    for exp in exps:
        weight = float(job.submit_weights.get(exp, 1.0))
        if weight <= 0:
            raise SystemExit(f"実験の重みは正の値にしてください: {exp}={weight}")
        name = load_config(REPO_ROOT / exp).experiment_name
        entries.append({"exp": exp, "name": name, "weight": weight})
    return entries


def build(job_name: str) -> Path:
    job = JOBS[job_name]
    missing = missing_scripts(job)
    if missing:
        raise SystemExit(f"コマンドが使うスクリプトが PAYLOAD_PATHS にありません: {missing}")
    job_dir = JOBS_ROOT / job_name
    job_dir.mkdir(parents=True, exist_ok=True)
    payload = build_payload()
    folds = ""
    if job.with_folds:
        if not FOLDS_CSV.exists():
            raise SystemExit(f"folds.csv がありません: {FOLDS_CSV}（先に `rsna-aneurysm split`）")
        folds = base64.b64encode(FOLDS_CSV.read_bytes()).decode()
    if job.submit_exp:
        runner = SUBMIT_TEMPLATE.format(
            job=job_name,
            payload=payload,
            exp=job.submit_exp,
            entries=json.dumps(submit_entries(job), ensure_ascii=False),
            n_local=job.submit_n_local,
            diag=job.submit_diag,
            tta_scales=repr(job.submit_tta_scales),
        )
    else:
        runner = RUNNER_TEMPLATE.format(
            job=job_name,
            payload=payload,
            commands=json.dumps(job.commands),
            folds=folds,
            volume_input=bool(job.input_jobs),
        )
    (job_dir / "run.py").write_text(runner, encoding="utf-8")
    user = username()
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=REPO_ROOT
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, cwd=REPO_ROOT
        ).stdout.strip()
    )
    (job_dir / "push_info.json").write_text(
        json.dumps({"git_commit": commit or None, "git_dirty": dirty}), encoding="utf-8"
    )
    meta = {
        "id": f"{user}/{slug(job_name)}",
        "title": slug(job_name),
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": job.gpu,
        "enable_tpu": False,
        "enable_internet": job.internet,
        "dataset_sources": [],
        "kernel_sources": [f"{user}/{slug(j)}" for j in job.input_jobs],
        "competition_sources": [COMPETITION],
        "model_sources": [],
    }
    (job_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"作成: {job_dir}（埋め込んだコード {len(payload) / 1024:.0f} KB）")
    return job_dir


PUSH_TRIES = 3
STATUS_MAX_FAILURES = 240  # 30秒ごとなら約2時間（その間にログインし直せば続きから見張れる）


def push(job_name: str, *, yes_gpu: bool) -> None:
    job = JOBS[job_name]
    if job.gpu and not yes_gpu:
        raise SystemExit(
            f"ジョブ「{job_name}」は GPU を使います。人間の許可を取ってから --yes-gpu を付けて実行してください"
        )
    job_dir = build(job_name)
    args = ["kernels", "push", "-p", str(job_dir), "-t", str(job.timeout_sec)]
    if job.gpu:
        args += ["--accelerator", "NvidiaTeslaT4"]
    # 送るときに一時的なエラー（「Expecting value」、Kaggle が JSON 以外を返す）が続けて出たことがあるので、少し待って送り直す
    for attempt in range(1, PUSH_TRIES + 1):
        try:
            print(kaggle(*args))
            return
        except SystemExit as e:
            if attempt == PUSH_TRIES:
                raise
            print(
                f"送るのに失敗（{attempt}/{PUSH_TRIES} 回目）。60秒後に送り直します: {e}",
                flush=True,
            )
            time.sleep(60)


def status(job_name: str) -> str:
    out = kaggle("kernels", "status", f"{username()}/{slug(job_name)}")
    m = re.search(r'status "?(?:KernelWorkerStatus\.)?(\w+)', out)
    return (m.group(1) if m else out).upper()


def wait(job_name: str, interval: int = 30) -> str:
    start = time.monotonic()
    last = None
    failures = 0
    while True:
        try:
            st = status(job_name)
            failures = 0
        except SystemExit as e:  # ログインの期限切れや一時的なエラー。しばらくは待ち続ける
            failures += 1
            if failures > STATUS_MAX_FAILURES:
                raise
            print(
                f"  状態を取れません（{failures} 回目）: {str(e).splitlines()[-1][:120]}",
                flush=True,
            )
            time.sleep(interval)
            continue
        if st != last:
            print(f"  [{time.monotonic() - start:5.0f}秒] {st}", flush=True)
            last = st
        if st in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED"):
            return st
        time.sleep(interval)


def output(job_name: str) -> Path:
    out_dir = JOBS_ROOT / job_name / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    args = ["kernels", "output", f"{username()}/{slug(job_name)}", "-p", str(out_dir), "-o", "-q"]
    args += [
        "--file-pattern",
        SMALL_FILES,
        "--page-size",
        "200",
    ]  # 1000 だと Kaggle が毎回 400 を返す。200 なら通る（CLI が自動でページを送る）
    for attempt in range(5):
        out = kaggle(*args, check=False)
        # 出力が多いと 429（制限）や 400 が一時的に返ることがあるので、待って再挑戦する
        if not any(k in out for k in ("rate limited", "Client Error", "Server Error")):
            break
        wait_sec = 60 * (attempt + 1)
        print(
            f"  Kaggle のエラー（{out.splitlines()[-1][:80]}）。{wait_sec}秒待って再挑戦（{attempt + 1}/5）"
        )
        time.sleep(wait_sec)
    else:
        raise SystemExit(
            "アクセス制限が続いたので中止しました。時間をおいて output を実行してください"
        )
    files = sorted(p.relative_to(out_dir) for p in out_dir.rglob("*") if p.is_file())
    print(f"受け取ったファイル（{out_dir}）: {[str(f) for f in files]}")
    return out_dir


def import_results(job_name: str) -> int:
    """Kaggle で記録された実験結果を experiments/results.jsonl に追記する（git の情報は送った時点のもの）。"""
    job_dir = JOBS_ROOT / job_name
    src = job_dir / "output" / "results_new.jsonl"
    if not src.exists():
        raise SystemExit(f"結果がありません: {src}（先に output を実行）")
    info = json.loads((job_dir / "push_info.json").read_text(encoding="utf-8"))
    dst = REPO_ROOT / "experiments" / "results.jsonl"
    lines = [
        json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    with dst.open("a", encoding="utf-8") as f:
        for rec in lines:
            rec.update(info, notes=(rec.get("notes") or "") + f"（Kaggle ジョブ {job_name}）")
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"{len(lines)} 件を {dst} に追記しました")
    return len(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "action",
        choices=["build", "push", "status", "wait", "output", "run", "list", "import-results"],
    )
    parser.add_argument("job", nargs="?", choices=list(JOBS))
    parser.add_argument(
        "--yes-gpu", action="store_true", help="GPU を使うジョブを送る（許可を取ってから）"
    )
    args = parser.parse_args(argv)
    if args.action == "list":
        for name, job in JOBS.items():
            print(f"{name:<18} {'GPU' if job.gpu else 'CPU'}  {job.description}")
        return 0
    if args.job is None:
        parser.error("ジョブ名を指定してください（list で一覧）")
    if args.action == "build":
        build(args.job)
    elif args.action == "push":
        push(args.job, yes_gpu=args.yes_gpu)
    elif args.action == "status":
        print(status(args.job))
    elif args.action == "wait":
        print(wait(args.job))
    elif args.action == "output":
        output(args.job)
    elif args.action == "import-results":
        import_results(args.job)
    elif args.action == "run":
        push(args.job, yes_gpu=args.yes_gpu)
        time.sleep(20)  # 送った直前のバージョンの状態を拾わないように
        st = wait(args.job)
        output(args.job)
        return 0 if st == "COMPLETE" else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
