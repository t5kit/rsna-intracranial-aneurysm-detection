# 9位 Vibes and Genius Trade-Off（Private 0.82300）

- Writeup: https://www.kaggle.com/competitions/rsna-intracranial-aneurysm-detection/writeups/9th-place-solution
- GitHub: https://github.com/tom99763/9th-place-solution-yolo-RSNA-IAD
- 最終提出: https://www.kaggle.com/code/tom99763/2x-yolo-flayer-meta-classifier-final-ver?scriptVersionId=267890122
- メタ分類器の学習: https://www.kaggle.com/code/tom99763/2x-yolo-flayer-meta-training-final-ver
- モデル: https://www.kaggle.com/models/tom99763/9th-place-models-rsna-iad
- 血管セグ: https://www.kaggle.com/code/tom99763/rsna-iad-vessel-segmentation

## 一言で
3系統の組み合わせ: (1) YOLO 2.5D（13部位を bbox クラスに）、(2) 2D EfficientNetV2-S エンコーダ + 浅い 3D ヘッドの CenterNet（"Flayer"）、(3) それらの予測を入力にした GBDT メタ分類器（LightGBM / XGBoost / CatBoost）。

## YOLO 2.5D（BYU コンペ由来）
- YOLOv11m と、timm `tf_efficientnetv2_s.in21k_ft_in1k` をバックボーンにしたカスタム YOLO
- 13部位をそれぞれ bbox クラスに
- 512×512、min-max 正規化、R/G/B = スライス i-1 / i / i+1。Z spacing は揃えない（Z リサイズは1〜2週間試したが一貫して悪化）。2.5D 化で CV +0.02 以上
- 陰性: シリーズから等間隔に10スライス。陽性: アノテのある全スライス
- mixup 0.4、mosaic 0.4、AdamW。fitness = 0.5×mAP50 + 0.25×mAP50-95 + 0.25×mAUC
- 推論: SliceLocation → ImagePositionPatient → InstanceNumber の順でソート、クラスごとの最大 confidence、Present は部位の max
- CV（combined）: YOLO11m 0.806、EffV2S 0.814、両者アンサンブル 0.832
- 初期の YOLO は Present の AUROC が約0.58と低かった → 原因は陰性サンプル不足

## Flayer（EffV2S + 3D CenterNet）
- スライスごとに 2D EfficientNetV2-S（features_only）→ (B, C, D, H', W') に組み直して Conv3d-BN-ReLU×2
- 出力: 13部位の 3D ヒートマップ + 3ch サブボクセルオフセット。stride は depth 1、面内 16
- 中間特徴に補助 2D ヘッド（DynUNet で作った血管マスクで Dice+BCE）
- 損失: CenterNet focal（α=2, β=4）+ L1 offset + シリーズレベル BCE（ヒートマップの空間 max）+ 補助 0.5
- D=64、AdamW 2e-4、cosine、16 epoch
- CV: 補助ヘッドなし 0.775 → あり 0.783

## メタ分類器
- 入力: YOLO11m(14) + YOLO-EffV2S(14) + Flayer(14) + 年齢・性別(2) = 44 特徴（"parallel"）
- 直列（30特徴）より並列のほうが良い: 5fold CV 0.852（Nelder-Mead で最適化すると 0.858）
- 最終日のトラブルで 2 fold 平均で提出 → Public 0.831 / Private 0.823

## 効かなかったこと
- ConvNeXtV2 は半精度で NaN（ConvNeXt 系でよくある）
- YOLO の neck/head の変更
- 3D セグで YOLO の部位予測をフィルタ → recall が大きく低下
- YOLO パッチの wavelet / log-polar 変換
- BYU の Keypoint-Based Dual-Graph は CV は良いが前処理が重くタイムアウト
