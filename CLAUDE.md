# CLAUDE.md

RSNA Intracranial Aneurysm Detection（Kaggle 2025、終了済み）の解法を、Pythonパッケージとして作るリポジトリです。
目的は「精度の高い解法を、pip install してコマンド1つで再現できる形でOSS配布する」ことです。

## 絶対に守るルール

1. **`src/rsna_aneurysm/evaluation/` は変更しない**。評価指標とCV分割はスコアの基準です。
   変更が必要だと思ったら、理由を書いて提案するだけにしてください。
2. **`folds.csv` を作り直さない**（`rsna-aneurysm split --force` を使わない）。
3. **データをコミットしない、外部に送らない**。DICOMや画像の中身をLLMやWebに送らないこと。
   扱ってよいのはメタデータ（件数、サイズ、ラベル分布）、スコア、エラーログだけです。
   データ由来のファイル（folds.csv、series_tags.csv、OOF予測など）もコミットしません。
4. **秘密情報をコミットしない**（`kaggle.json`、APIキー、トークン）。
5. **GPUを使う実行（Kaggle / Colab / Modal）や Kaggle への提出は、人間の許可を取ってから**行う。
   無料のGPU枠（Kaggleは週30時間）を無駄にしないため。
6. CVだけが急に跳ね上がったらリークを疑い、`status="suspicious"` で記録して報告する。

## 構成

- `src/rsna_aneurysm/`：パッケージ本体
  - `cli.py`（`rsna-aneurysm` コマンド）、`config.py`（設定の読み込み）
  - `dataio/`：CSV・DICOMの読み込み（データそのものは置かない）
  - `models/`：モデル。`model.type` で選ぶ。新しいモデルは `MODELS` に登録する
  - `train.py`（CV学習）、`predict.py`（推論、未実装）、`tracking.py`（結果の記録）
  - `evaluation/`：★固定（評価指標・CV分割）
- `configs/`：`base.yaml`（コンペ共通）、`paths/`（実行場所ごとのパス）、`exp/`（実験ごと）
- `experiments/`：`results.jsonl`（実験の記録）、`strategy.md`（方針と決定事項）
- `data/`：データ置き場（中身は .gitignore 対象）

## 実験の進め方

- 新しい実験は `configs/exp/expNNN_<短い説明>.yaml` を追加して `rsna-aneurysm train --exp ...` で回す
- 1回の実験では変更を1つに絞る。実験ごとにコミットし、効いた／効かなかったを strategy.md に残す
- データのパスはコードに書かない。`configs/paths/*.yaml` か環境変数（`RSNA_DATA_ROOT` など）で渡す

## よく使うコマンド

```bash
uv sync                                   # 依存関係のインストール
uv run pytest                             # テスト
uv run ruff check . && uv run ruff format .
uv run rsna-aneurysm download             # CSVのみ取得
uv run rsna-aneurysm split                # folds.csv作成（初回のみ・人間が実行）
uv run rsna-aneurysm train --exp configs/exp/exp000_metadata_baseline.yaml
uv run rsna-aneurysm results
```
