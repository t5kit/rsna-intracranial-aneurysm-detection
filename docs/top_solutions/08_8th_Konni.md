# 8位 Konni（Private 0.82471）

- Writeup: https://www.kaggle.com/competitions/rsna-intracranial-aneurysm-detection/writeups/8th-place-solution
- 学習: https://github.com/KonradHabel/rsna
- 推論: https://www.kaggle.com/code/khabel/rsna-dual-gpu-ensemble-2step
- 重み: https://www.kaggle.com/datasets/khabel/rsna-2025-weights-4xbase

## 一言で
リサンプル・3D・セグを使わない2段構成。Stage1 で 2.5D 画像分類器 → Stage2 でシーケンス全体の特徴を Transformer で分類。問題を「外れ値検出」とみなし、大量の陰性サンプリングで学習。

## Stage 1: 画像単位の分類器
- train_localizers から陽性/陰性のスポットをサンプリング
- 前後のスライスを R/B チャンネルにして3ch化。step 1（連続）と step 2（1枚飛ばし）の2種類
- バックボーン: ConvNeXt Base（DINOv3）+ シンプルな分類ヘッド
- 前処理で 512×512 にリサイズ、学習は 448 ランダムクロップ
- aug: ShiftScaleRotate ±5°、RandomRotate90（回転不変に学習）、GridDropout / CoarseDropout / GridDistortion のどれか
- 左右反転 + ラベル反転
- 陰性: 陰性シリーズ + 陽性シリーズの動脈瘤から離れた位置。初期モデルの OOF で偽陽性になりやすいスポットを多めにサンプリング

## Stage 2: シーケンス Transformer
- Stage1 の特徴を UID ごとのシーケンスにして Transformer で分類
- aug として step-1 / step-2 のシーケンスを両方使う

## アンサンブル・推論
- ConvNeXt Base × 4（2種類の step）
- 192枚を超えるシーケンスは n 枚おきに間引き（n は長さから動的に決定）。12時間制限とランタイムのばらつき対策
