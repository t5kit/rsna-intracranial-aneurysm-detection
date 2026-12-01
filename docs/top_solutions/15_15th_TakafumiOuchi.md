# 15位 TakafumiOuchi（Private 0.80592）

- Writeup: https://www.kaggle.com/competitions/rsna-intracranial-aneurysm-detection/writeups/15th-place-solution
- ライブラリ: https://kaggle.com/datasets/takafumiouchi/rsna2025-aneudetect-library

## 一言で
放射線科医によるソロ解法。向きに依存しないよう 3 断面全てで学習した 2.5D Faster R-CNN で RoI を出し、その RoI 特徴を DeiT-Small Transformer で集約。

## 方針
- データには axial / coronal / sagittal が混在し、方向余弦行列が誤っている volume もある → DICOM タグだけでは向きが決まらないので向き非依存のモデルにした

## データ
- 全 volume をスライス厚 2.0mm、面内 0.5mm にリサンプル、ルールベースで depth×384×384 にクロップ/パディング
- 学習: 3 断面すべて抽出。推論: 補間の少ない最も細かい断面のみ

## Stage 1: 2.5D Faster R-CNN
- 共通: torchvision の既定 loss、AdamW、OneCycleLR、batch 32、陽性全スライス + 陰性 3〜10 枚（学習中に徐々に増やす）
- aug: Affine、Elastic、GridDistortion、MotionBlur、明るさ/コントラスト、ノイズ、左右反転 + ラベル入れ替え
- Model 1: `fasterrcnn_resnet50_fpn_v2`、3ch、GT は中心周りの 96px（48mm）box、anchor 5サイズ × 3比率
- Model 2: `convnextv2_tiny` バックボーン、5ch、64px（32mm）box、anchor 3サイズ × 3比率

## Stage 2: DeiT-Small Transformer
- 1024次元の RoI 特徴 → 384次元に射影 → Faster R-CNN の出力位置に基づく 3D sinusoidal 位置エンコーディング
- 部位ヘッド（13マルチラベル）+ Present ヘッド、BCE + label smoothing、重み 1.0 : 0.1
- ViT を凍結して学習 → 全体を解凍、層ごとに学習率を変える
- 20倍 aug した RoI 特徴をキャッシュして学習

## スコア（Public / Private）
| モデル | Public | Private |
|---|---|---|
| Model1 Faster R-CNN のみ | 0.786 | 0.775 |
| Model2 Faster R-CNN のみ | 0.782 | 0.758 |
| Model1 + Transformer | 0.804 | 0.787 |
| Model2 + Transformer | 0.801 | 0.780 |
| 加重平均アンサンブル | 0.825 | 0.806 |
