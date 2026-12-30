<p align="center"><img alt="rsna-aneurysm banner" src="docs/images/banner.svg" width="100%"></p>

# rsna-aneurysm

[English](README.md) | 日本語

[RSNA Intracranial Aneurysm Detection](https://www.kaggle.com/competitions/rsna-intracranial-aneurysm-detection)（Kaggle 2025）の解法です。
前処理・学習・推論を、`pip install` したあと、それぞれコマンド1つで実行できます。

**Kaggle の Private LB：0.804**（Public 0.779、コンペ終了後の Late Submission）

解法は 2.5D CNN 2 種類の平均です。
- **exp016**：EfficientNet-B2。画像の部分を学習したあと固定し、スライス方向の双方向 GRU を後から学習する（2段階）
- **exp017**：EfficientNet-B3。1段
- どちらも、シリーズごとの頭の外枠に合わせた切り出し（96 スライス × 256px）と、強めのデータ拡張を使います
- 推論では、左右反転と拡大・縮小（0.9 / 1.0 / 1.1 倍）の TTA をかけます

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/architecture-dark.svg">
  <img alt="推論の流れ：DICOM、前処理、2 つの 2.5D CNN、反転と拡大・縮小の TTA、14 個の確率" src="docs/images/architecture-light.svg" width="100%">
</picture>

5fold CV は 0.813（TTA なし）です。詳しくは「結果」を、再現の手順は「ベスト解法の再現」を見てください。

## タスクと評価

- 脳の CTA / MRA / MRI のシリーズごとに、動脈瘤があるかどうかと、13部位それぞれにあるかどうかを予測します
- 評価：14ラベルの AUC の加重平均（「動脈瘤がある」に重み 13、各部位に重み 1）

## インストール

```bash
pip install "rsna-aneurysm[train] @ git+https://github.com/t5kit/rsna-intracranial-aneurysm-detection"
```

- `[train]` を付けると、画像モデルに必要な torch と timm も入ります。メタデータだけのベースラインなら不要です
- 設定（ラベル・評価・実験ごとの設定）はパッケージに同梱しています。`--exp exp007` のように短い名前で指定できます

開発する場合は、リポジトリを clone して [uv](https://docs.astral.sh/uv/) を使います。

```bash
git clone https://github.com/t5kit/rsna-intracranial-aneurysm-detection && cd rsna-intracranial-aneurysm-detection
uv sync --extra train
uv run pytest
```

- テストは偽のデータだけを使うので、コンペのデータや GPU がなくても動きます（ノート PC の CPU で約 5分）
- Kaggle の公式の評価指標と比べるテストは、公式のコード（コンペの評価指標の Notebook）を
  `data/external/official_metric.py` に保存するか、環境変数 `RSNA_OFFICIAL_METRIC` で場所を指定したときだけ動きます

## データ

データはこのリポジトリに含まれません。

1. Kaggle のコンペページで参加し、ルールに同意する
2. Kaggle の Settings → API でトークンを作る（`kaggle auth login` か `~/.kaggle/kaggle.json`）
3. `rsna-aneurysm download` で CSV を取得する。画像を含む全データは `--all` で取得できます（非常に大きい）

データの場所は、既定では今いるフォルダの `data/raw/` です。
ほかの場所にあるときは、環境変数 `RSNA_DATA_ROOT` で指定します。
前処理の結果を置く場所は `RSNA_PROCESSED_ROOT`、学習の成果物を置く場所は `RSNA_OUTPUT_ROOT` で変えられます。

## 使い方

上から順に実行すると、最初から最後まで再現できます。画像を扱う処理は GPU のある環境（Kaggle Notebook など）で実行してください。

```bash
rsna-aneurysm split                              # CV の分割（folds.csv）を作って固定する（最初の1回だけ）
rsna-aneurysm preprocess --exp exp007 --n-jobs 4 # DICOM を 64枚 × 256px のボリュームにする
rsna-aneurysm localize-slices --exp exp007       # 動脈瘤の位置（train_localizers.csv）をスライス番号に直す
rsna-aneurysm series-geometry --exp exp007       # 患者の左右が画像のどの軸かを調べる（左右反転に使う）
rsna-aneurysm train --exp exp007                 # CV で学習・評価する（重みは outputs/<実験名>/fold*.pt）
rsna-aneurysm predict --exp exp007 --series-root <DICOM のフォルダ> --out submission.csv
rsna-aneurysm results                            # 記録した実験の一覧
```

- `predict` は、`--series-root` の下にあるシリーズのフォルダを1つずつ推論します。学習と同じ前処理をその場で行い、fold ごとのモデルの平均を出します
- `predict --fold 0` とすると、train の fold 0 で推論して、正解と比べたスコアも表示します。DICOM から直接推論したときに CV と同じスコアが出るかを確かめられます
- Kaggle Notebook の上では、`--paths kaggle` を付けると Kaggle 用のパスになります

### ベスト解法の再現

Private 0.804 の形（exp016 ＋ exp017）を作る手順です。時間は Kaggle Notebook（GPU T4 × 2、CPU 4 コア）で測ったものです。

```bash
rsna-aneurysm split                                   # 最初の1回だけ
rsna-aneurysm preprocess --exp exp015 --n-jobs 4      # 96 枚 × 256px、頭の外枠で切り出し（CPU 約 2時間、約 16GB）
rsna-aneurysm localize-slices --exp exp015
rsna-aneurysm series-geometry --exp exp015

# fold ごとに別のプロセスで学習する（下の「学習のメモリについて」を参照）
for k in 0 1 2 3 4; do
  rsna-aneurysm train --exp exp015 --folds $k   # 1段目：EfficientNet-B2（fold 1つ 約 2.8時間）
  rsna-aneurysm train --exp exp016 --folds $k   # 2段目：exp015 の画像の部分を固定して GRU を学習（約 1.2時間）
  rsna-aneurysm train --exp exp017 --folds $k   # EfficientNet-B3、1段（約 4時間）
done
```

実行ごとに、その fold のスコアが記録されます。5 fold の CV は、OOF の予測をまとめて出します
（`rsna-aneurysm merge-oof --exp exp016 outputs/exp016_cnn25d_z96_headcrop_gru2stage/oof_fold*.csv`）。

- 学習の GPU 時間は合わせて **約 40時間**です（exp015：14時間、exp016：6時間、exp017：20時間）。
  Kaggle の無料 GPU 枠（週 30時間）では 2 週に分けるか、fold ごとに別の Notebook で回してください
- 軽く試すなら、exp015 ＋ exp016 だけ（約 20時間）で Private 0.793 になります（左右反転の TTA のみ）
- exp016 は、1段目の重みを `<RSNA_OUTPUT_ROOT>/exp015_cnn25d_z96_headcrop/fold{fold}.pt`（既定は `outputs/` の下）から読みます。
  上の順に実行すれば、そのまま見つかります。どの fold も同じ fold の 1段目の重みを使うので、検証データが学習に漏れません
- 学習の結果は、乱数や GPU の違いで少しぶれます

推論では、2 つの実験の重み（5 fold × 2 = 10 個）を等しく平均し、拡大・縮小の TTA をかけます。

```python
from rsna_aneurysm.config import load_config
from rsna_aneurysm.predict import build_ensemble

predictor = build_ensemble(
    [
        (load_config("exp016"), ["outputs/exp016_cnn25d_z96_headcrop_gru2stage"], 0.5),
        (load_config("exp017"), ["outputs/exp017_cnn25d_z96_headcrop_b3"], 0.5),
    ],
    tta_scales=[1.0, 0.9, 1.1],  # 拡大・縮小の TTA（どの倍率も左右反転との平均）
)
```

`rsna-aneurysm predict --exp ...` で 1 つの実験だけを推論するときは、設定ファイルの `predict:` に
`tta_scales: [1.0, 0.9, 1.1]` を書くと、拡大・縮小の TTA がかかります。

### Kaggle への提出

このコンペはコード提出型で、評価用 API（`kaggle_evaluation`）がシリーズのフォルダを1つずつ渡してきます。
`rsna_aneurysm.predict.kaggle_predict_fn` で作った関数を、API のサーバーに渡します。

```python
import kaggle_evaluation.rsna_inference_server
from rsna_aneurysm.config import load_config
from rsna_aneurysm.predict import Predictor, kaggle_predict_fn, submission_columns

cfg = load_config("exp007", paths="kaggle")
fn = kaggle_predict_fn(
    lambda: Predictor.from_config(cfg, ["<重みのフォルダ>"]),  # 重みは最初のシリーズで読み込む
    # ベスト解法なら、上の build_ensemble(..., tta_scales=[1.0, 0.9, 1.1]) を返す関数を渡す
    series_timeout=60,  # 1シリーズ 60秒を超えたら、学習データの陽性率を返す
    total_budget=7.5 * 3600,  # 全体で 7.5時間を超えたら、残りは陽性率を返す
    columns=submission_columns(cfg),  # 必ず渡す：公式の評価指標は列を名前ではなく位置で突き合わせる
)
server = kaggle_evaluation.rsna_inference_server.RSNAInferenceServer(fn)
server.serve()
```

- インターネットなしで動きます（torch・timm・pydicom は Kaggle に最初から入っているものを使います）
- 推論の速さ（Kaggle の GPU）：EfficientNet-B2 1つなら 1シリーズ平均 約1.8秒。ベスト解法（重み 10 個 × TTA 6 通り）は約 14秒で、採点は 6時間以内に終わります。DICOM は 8 スレッドで並行に読みます
- 時間の上限は、実行時間の制限を超えて提出が失敗するのを防ぐためのものです。上限で飛ばしたシリーズの数はログに出ます

### 学習のメモリについて

GPU 2枚で学習するとき（`DataParallel`）、学習が進むにつれてメモリが増え続ける問題がありました（EfficientNet-B2 で 1エポック約 2.6GB）。
原因は、`DataParallel` が forward のたびに作るスレッドごとに、glibc がメモリ置き場（arena）を作って断片化することでした。
`DataParallel` を使うときは arena の数を 2 までに制限し、エポックごとに `malloc_trim` で OS に返すようにしています（学習の結果は変わりません）。
CPU での再現では増えなくなりましたが、GPU 2枚での学習ではまだ増え続けます（別の原因があり調査中）。fold ごとに別のプロセスで学習してください（例：`rsna-aneurysm train --exp exp007 --folds 1`）。

## 結果

fold 0 のスコア（評価指標は上の「タスクと評価」のとおり）。1回の実験で変えるのは1か所だけです。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/scores-dark.svg">
  <img alt="fold 0 のスコアの伸び（0.635 から 0.820 まで）" src="docs/images/scores-light.svg" width="100%">
</picture>

| 実験 | 変更 | fold 0 |
|---|---|---|
| exp000 | メタデータ（年齢・性別・モダリティ）のロジスティック回帰 | 0.635（5fold CV 0.641） |
| exp001 | 2.5D EfficientNet-B0、64スライス × 256px、10エポック | 0.656 |
| exp002 | 5エポック | 0.663 |
| exp003 | スライスごとの補助の損失（位置の情報を使う） | 0.663 |
| exp004 | 補助の損失で陽性の重みを 50 に | 0.709 |
| exp005 | 左右反転（ラベルの左右も入れ替える） | 0.705 |
| exp006 | 8エポック | 0.738（5fold CV 0.723） |
| exp007 | EfficientNet-B2 | 0.744 |
| exp008 | 頭部のあたりを切り出してから 256px | 0.753 |
| exp009 | 画像の面内で回転（±25°、半分の確率） | 0.762（5fold CV 0.768） |
| exp009 ＋ TTA | 推論で左右反転の TTA（学習はそのまま） | 0.771 |
| exp010 | スライスを 64 → 96 枚に（TTA なし） | 0.771 |
| exp011 | スライスのまとめ方を双方向 GRU に（効かなかった） | 0.757 |
| exp012 | 補助の正解をなめらかに（ガウス、TTA なし） | 0.774 |
| exp013 | データ拡張を強める（拡大縮小・ずらし・明るさ、TTA なし） | 0.783 |
| exp014 | exp013 の画像の部分を固定し、GRU だけを後から学習（2段階） | 0.786 |
| exp015 | 切り出しをシリーズごとの頭の外枠に合わせる（exp013 から。1段） | 0.788 |
| exp016 | exp015 の画像の部分を固定し、GRU だけを後から学習（2段階） | 0.794（5fold CV 0.799） |
| exp017 | exp015 を EfficientNet-B3 に（1段） | 0.792（5fold CV 0.794） |
| exp016 ＋ exp017 | 2 つの確率の平均 | 0.811（5fold CV 0.813） |
| exp016 ＋ exp017 ＋ 拡大・縮小 TTA | 推論で 0.9 / 1.0 / 1.1 倍の平均（学習はそのまま） | **0.820** |

試したが今の形に入れなかったもの（fold 0）：

| 実験 | 変更 | fold 0 | 入れなかった理由 |
|---|---|---|---|
| exp018 | exp017（B3）の上に 2段階の GRU | 0.789 | exp017 より下がった |
| exp019 | exp017 を 6 エポックに | 0.780 | 下がった |
| exp020 | 画像のモデルを ConvNeXt-nano に | 0.753 | 下がった |
| exp021 | スライスを 96 → 128 枚に | 0.794 | アンサンブルで +0.001〜0.004 だが、学習・推論の時間が約 2 倍 |
| exp022 | exp016 の GRU を Transformer に | 0.797 | exp016 とほぼ同じ予測で、混ぜても伸びない |

Kaggle への提出（コンペ終了後の Late Submission、どれも左右反転の TTA つき）：

| モデル | 重み | Public | Private |
|---|---|---|---|
| exp009 | fold 0 の1つ | 0.694 | 0.737 |
| exp009 | 5 fold の平均 | 0.732 | 0.768 |
| exp016 | 5 fold の平均 | 0.766 | 0.793 |
| exp016 ＋ exp017 | 5 fold × 2 の平均 | 0.773 | 0.801 |
| exp016 ＋ exp017 ＋ exp009 | 重み 0.4 / 0.4 / 0.2（変わらず） | 0.773 | 0.801 |
| exp016 ＋ exp017 ＋ 拡大・縮小 TTA | 5 fold × 2 の平均、0.9 / 1.0 / 1.1 倍 | **0.779** | **0.804** |

方針・決めたこと・効かなかったことは [experiments/strategy.md](experiments/strategy.md) にまとめています。

## 構成

```
├── src/rsna_aneurysm/
│   ├── cli.py              # rsna-aneurysm コマンド
│   ├── config.py           # base → paths → exp の順に設定を重ねる
│   ├── dataio/             # CSV・DICOM の読み込み
│   ├── models/             # モデル（model.type で選ぶ）
│   ├── evaluation/         # 評価指標・CV 分割（固定）
│   ├── preprocess.py / localizer.py / geometry.py
│   └── train.py / predict.py / tracking.py
├── configs/                # wheel に同梱される
│   ├── base.yaml           # ラベル、評価指標、CV
│   ├── paths/              # local.yaml / kaggle.yaml
│   └── exp/                # 実験ごとの設定
├── experiments/            # results.jsonl、strategy.md
├── scripts/kaggle_job.py   # 手元から Kaggle Notebook でテスト・前処理・学習を回す開発用ツール
├── tests/                  # 偽のデータだけを使うテスト
└── data/                   # データ置き場（コミットしない）
```

## CV について

DICOM タグを調べたところ、PatientID と StudyInstanceUID はすべてのシリーズで別々の値でした（匿名化のため）。
そのため、CV はシリーズ単位で「動脈瘤があるかどうか」を層化した5分割にしています（seed 固定で再現できます）。

## ライセンス

コードは [Apache-2.0](LICENSE) です。コンペのデータと、それを使って学習した重みは含みません。
データの利用は、コンペの規約に従ってください。
