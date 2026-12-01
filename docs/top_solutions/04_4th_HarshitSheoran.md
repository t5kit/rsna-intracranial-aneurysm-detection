# 4位 Harshit Sheoran（Private 0.84750、ソロ）

- Writeup: https://www.kaggle.com/competitions/rsna-intracranial-aneurysm-detection/writeups/4th-place-solution
- 推論: https://www.kaggle.com/code/harshitsheoran/rsna-aneurysm-detection-demo-submission
- 学習コード: https://www.kaggle.com/datasets/harshitsheoran/rsna2025-training-code
- 重み: https://www.kaggle.com/datasets/harshitsheoran/rsna2025-raw-models

## 一言で
残り14日で参加して8日で金圏に入った、シンプルな 2.5D 解法。ROI 座標回帰 → スライス単位の 2D 分類 → 全スライスの max 集約。

## ROI クロップ
- セグモデルは短期間では Dice 0.6 止まりで断念
- DINOv3 ViT に等間隔 48 スライス（48×1×128×128）を入力し、患者単位でクロップ境界 x1, x2, y1, y2 を回帰 → 信頼性・効率とも良好
- ROI は大きめに取り、座標データで動脈瘤の 95%+ が収まることを確認

## 分類モデル
- train_localizers の約2.2k陽性スライス + 陰性患者の全スライス → 約545kサンプル（陽性は約250枚に1枚、14ラベルで見ると約1/1700）
- 重み付きサンプリングは効かず、なしでも学習が進む構成を見つけた
- ベースライン: CoaT-Lite-Medium、AdamW lr 1e-4 → cosine で約3e-5、HFlip/VFlip、384×384、global batch 192、TTAなし

| 改善 | CV | Public/Private |
|---|---|---|
| CoaT-Lite-Medium（ROI crop） | 0.805 | 0.78/0.78 |
| + Rotate ±25° | 0.83 | 0.80/0.81 |
| + 2.5D（-2, 0, +2 スライス） | 0.86 | 0.86/0.83 |
| + 残り約500kの陽性候補スライスに soft pseudo-label 蒸留 | 0.89 | 0.86/0.84 |
| + MaxViT とアンサンブル | 0.896 | 0.87/0.84 |

- 推論: 患者の全スライスで予測して max 集約
