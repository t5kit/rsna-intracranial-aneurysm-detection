# rsna-aneurysm

[RSNA Intracranial Aneurysm Detection](https://www.kaggle.com/competitions/rsna-intracranial-aneurysm-detection)（Kaggle 2025）の解法です。
前処理・学習・推論を、`pip install` したあとコマンド1つで実行できることを目指しています。

> 開発中です。現在はメタデータのみのベースラインで、パイプラインを端から端まで通した段階です。

## タスクと評価

- 脳のCTA / MRA / MRI のシリーズごとに、動脈瘤の有無と13部位それぞれの有無を予測します
- 評価：14ラベルのAUCの加重平均（有無に13、各部位に1）＝ 0.5 ×（有無のAUC ＋ 13部位のAUC平均）

## セットアップ

```bash
git clone <this repo> && cd rsna-intracranial-aneurysm-detection
uv sync
uv run pytest
```

データの取得（データはこのリポジトリに含まれません）:
1. Kaggleのコンペページで参加し、ルールに同意する
2. Kaggleの Settings → API でトークンを作り、`~/.kaggle/kaggle.json` に置く
3. `uv run rsna-aneurysm download`（CSVのみ）。画像を含む全データは `--all`（非常に大きい）

## 使い方

```bash
uv run rsna-aneurysm split                                              # CVの分割を作って固定
uv run rsna-aneurysm train --exp configs/exp/exp000_metadata_baseline.yaml
uv run rsna-aneurysm results                                            # 実験の一覧
```

Kaggle Notebook 上で実行するときは `--paths configs/paths/kaggle.yaml` を付けるか、
環境変数 `RSNA_DATA_ROOT` でデータの場所を指定します。

## 構成

```
├── src/rsna_aneurysm/
│   ├── cli.py              # rsna-aneurysm コマンド
│   ├── config.py           # base → paths → exp の順に設定を重ねる
│   ├── dataio/             # CSV・DICOMの読み込み
│   ├── models/             # モデル（model.type で選択）
│   ├── evaluation/         # 評価指標・CV分割（固定）
│   ├── train.py / predict.py / tracking.py
├── configs/
│   ├── base.yaml           # ラベル、評価指標、CV
│   ├── paths/              # local.yaml / kaggle.yaml
│   └── exp/                # 実験ごとの設定
├── experiments/            # results.jsonl、strategy.md
├── notebooks/              # Kaggle提出用の薄いNotebook
├── tests/
└── data/                   # データ置き場（コミットしない）
```

## CVについて

DICOMタグを調べたところ、PatientID と StudyInstanceUID はすべてのシリーズで別々の値でした（匿名化のため）。
そのため、CVはシリーズ単位で「動脈瘤の有無」を層化した5分割にしています（seed固定で再現可能）。

## ライセンス

コードは Apache-2.0 です。コンペのデータと、それを使って学習した重みは含みません。
データの利用は、コンペの規約に従ってください。
