# 戦略メモ：RSNA Intracranial Aneurysm Detection

実験の方針、決定事項、試したこと・効かなかったことを残すメモ。

## コンペの要点
- タスク：頭蓋内動脈瘤の有無と、13部位それぞれの有無を予測（シリーズ単位）
- 評価：重み付きマルチラベルAUC（有無に13、各部位に1）＝ 0.5 ×（有無のAUC ＋ 13部位のAUC平均）
- データ：4,348シリーズ。CTA 1,808 / MRA 1,252 / MRI T2 983 / MRI T1post 305
  - 動脈瘤あり 1,863 / なし 2,485
  - 一部のMRIには13部位の3Dセグメンテーションあり。train_localizers.csv（2,254行）に位置情報
- 2025年10月に終了済み。上位の解法が公開されている → 比較対象として使う
  - Educational Merit Award（コードの質で選出）：6位「Ian, Theo & Bartley」、7位「MIC-DKFZ」

## 決定事項
- **CVの分割単位はシリーズ（SeriesInstanceUID）**（2026-11-28）
  - DICOMタグを全シリーズで抽出した結果、PatientID も StudyInstanceUID も 4,348 件すべて別々の値だった
    （読み取りエラー 0、フォルダ名と SeriesInstanceUID の食い違いも 0）
  - 匿名化でシリーズごとに振り直されているため、同一患者の複数シリーズは判別できない
  - 残るリスク：同じ患者の CTA と MRA が学習と検証に分かれる可能性はゼロではない。
    CVとLBの差が大きければ、まずこれを疑う
- **計算資源は無料枠のみ**（2026-11-28）
  - Kaggle Notebook（T4×2 / P100、週30時間）と Colab 無料枠を使う。課金が必要な作業はユーザーが手作業で行う
  - ベース候補：2.5D の2D-CNN ＋ max / 系列モデルで集約（8位・6位の軽量版）。負例の間引きで学習時間を抑える
  - 推論は 2×T4・12時間以内に収める（スライスの間引きなど）
- train.csv の列名は configs/base.yaml と完全一致を確認済み。
  「Aneurysm Present = 13部位のどれかが1」も全行で成立

## 現状
- [x] CSVのダウンロード、列名の確認
- [x] DICOMタグの確認と、分割単位の決定
- [x] `rsna-aneurysm split` で folds.csv を作って固定（2026-11-28、各fold 869〜870件、陽性率 0.428〜0.429）
- [x] 評価指標が公式実装と一致するか確認（2026-11-28、一致。下の「評価指標：公式との違い」）
- [x] メタデータのみのベースライン（exp000）でパイプラインを通す → CV 0.6411
- [x] 計算資源の方針を決める → 無料枠のみ（決定事項を参照）
- [x] 上位の解法を読む（下の「上位解法の調査」）
- [ ] ベースにする手法を決める
- [ ] 画像ベースライン（exp001：2.5D EfficientNet-B0 ＋ max 集約）
  - [x] コード（前処理・モデル・学習）と合成データのテスト。Kaggle（CPU）でも torch 込みで全テスト通過
  - [ ] 前処理のお試し（50シリーズ）→ 全シリーズ
  - [ ] fold 0 の学習（GPU、要許可）
- 手元に torch を入れず、`scripts/kaggle_job.py` で Kaggle Notebook にコードを送って実行する（結果はログと小さいファイルだけ受け取る）

## 評価指標：公式との違い（2026-11-28 調査、evaluation/ は未変更）
- 公式は Kaggle の「Mean Weighted Columnwise AUCROC」（Apache-2.0）。列ごとに roc_auc_score → 重み（Present=13、部位=1）を合計1に正規化して加重和
- 違い1：片方のクラスしかない列があると、公式はスコアが出ない（古い sklearn ではエラー、sklearn 1.9 では NaN）。こちらはその列を飛ばして重みを付け直す
  → 全体CVでは同じ値。fold ごとのスコアでは差が出うる
- 違い2：公式は列を名前でなく位置で突き合わせる（gateway の列順は 13部位 → Aneurysm Present）。提出物の列順に注意
- 確認用テスト：tests/test_metric_official.py（公式コードを data/external/official_metric.py に置くと実行、無ければ skip）
- 公式の score() は class_weights を省略すると全列同じ重みになる（exp000 で 0.6219 になり、正しい 0.6411 とずれる）。公式と比べるときは [1]*13 + [13]（Present が最後）を必ず渡す
- **検証結果（2026-11-28）**：乱数データ 600通り + 正例の少ないケースで差 1e-9 未満。exp000 の OOF でも全体・5fold すべて差 1e-16 以下で一致
  - 公式コードは `kaggle kernels pull metric/mean-weighted-columnwise-aucroc` で取得（コミットしない）

## 上位解法の調査（2026-11-28、公開writeup・GitHubより）
| 順位 | Private | 方式 | 学習GPU | ライセンス |
|---|---|---|---|---|
| 1 | 0.879 | 3D：nnU-Net 血管セグでROI → セグ事前学習エンコーダで3D分類 | RTX 4090 ×1 | LICENSEなし |
| 2 | 0.867 | 2D nnU-NetでROI → 3D nnU-Net マルチタスク（セグ+分類） | A100 80GB ×1 | Apache-2.0（重み公開） |
| 3 | 0.84 | MIP+YOLOでROI → 3D ResNet-18 ×11 | A100 40GB | Apache-2.0（YOLOはAGPLの可能性） |
| 6★ | 0.840 | 2.5D：頭クロップ → 2D分類 → 系列モデル集約（maxだけでCV 0.87） | 不明（8GPUと推測） | LICENSEなし、WIP |
| 7★ | 0.83 | 3D nnU-Net でブロブ回帰、固定mmクロップ | A100 ×4 で4.5日 | Apache-2.0（重み公開） |
| 8 | 不明 | 2.5D：ConvNeXt スライス分類 → Transformer 集約 | 不明 | MIT |

★ Educational Merit Award
- コンペの制約：推論は 2×T4・12時間以内・1シリーズ30分以内。2位・7位でも8〜9時間かかり、上限はきつい
- 共通して効いた工夫：左右反転時のラベル入れ替え、TTA。CVとLBの差が大きく、Public LBに合わせすぎない
- 計算資源ごとの候補（見立て）
  - 無料枠のみ：2.5D 2D-CNN + max/系列集約（8位・6位の軽量版）。負例の間引きが必須。Private 0.80〜0.83 見込み
  - 少額課金：1位の軽量版（ROI → 96×192×192 の3D分類）。コード再利用には作者確認が必要（LICENSEなし）
  - A100クラス：2位 または 7位（どちらも Apache-2.0）
- 未確認：8位のスコア、4・5・8位の学習時間、6位の学習GPU、1位の重みのライセンス

## 実験結果
- exp000_metadata_baseline（年齢・性別・モダリティのロジスティック回帰）：**CV 0.6411**
  - fold：0.6345 / 0.6570 / 0.6527 / 0.6614 / 0.6318
  - Aneurysm Present 0.664。部位は 0.535（Other Posterior Circulation）〜 0.705（Right PComm）
  - 画像なしの下限の目安。パイプライン（読み込み → CV → 評価 → 記録）が端から端まで動くことを確認

## 仮説・試したいこと

## 効かなかったこと
