# 5位 more CV challenge pls（Private 0.84746）

- Writeup: https://www.kaggle.com/competitions/rsna-intracranial-aneurysm-detection/writeups/5th-place-solution
- GitHub: https://github.com/hoanghuyen797/RSNA-Intracranial-Aneurysm-Detection
- 推論: https://www.kaggle.com/code/longb173/rsna-iad-final-nb?scriptVersionId=266774552
- デモ: https://github.com/hoanghuyen797/RSNA-Intracranial-Aneurysm-Detection/blob/main/src/demo-test/test.ipynb

## 一言で
2.5D（t-1, t, t+1）の 2D 分類モデル（ViT-L / EVA-L / MiT-B4 FPN）のアンサンブル。**動脈瘤 bbox の手アノテ**で陽性スライスを絞り、外部 TOF-MRA データの擬似ラベルと train のラベル修正で底上げ。

## 構成要素
- **Exp0 動脈瘤検出**: train_localizers の中心から ±10 スライスで LabelImg を使い bbox を手アノテ（中心が分かっているので医学知識は不要）。クラスは aneurysm（CTA/MRA/T1post）と aneurysm_mri_t2 の2つ。YOLOv11x 1280、5 fold（mAP50 0.65〜0.77）
- **Exp1 脳検出**: シリーズ全スライスの平均画像に脳 bbox を手アノテ（axial の brain / それ以外の abnormal）。YOLOv5n 640（mAP50-95 0.948）。脳でクロップすると肺などの背景が消えて +0.03〜0.05
- **aug**: RandomResizedCrop、ShiftScaleRotate、各種ブラー/ノイズ、CLAHE、HSV、明るさ・コントラスト
- **左右反転 + 左右ラベル入れ替え**（ICA infra/supra、MCA、ACA、PComm）で +0.01
- **Exp2**: 14クラスのマルチラベル分類（384）。陰性シリーズは全スライス、陽性シリーズは bbox のあるスライスのみ（ラベルはシリーズラベル）。ViT-L OOF AUC 0.850、EVA-L 0.855（時間がなく、ほぼ全データで学習した単モデル）
- **Exp3**: MiT-B4 FPN でマルチタスク（分類＋bboxから作ったマスクでセグ）、推論は分類出力のみ。OOF 0.855
- **外部データ**: Lausanne TOF-MRA（https://openneuro.org/datasets/ds003949/versions/1.0.1）、Royal Brisbane TOF-MRA（https://openneuro.org/datasets/ds005096/versions/1.0.3）。シリーズラベルは Exp2+Exp3 の予測、位置は Exp0 の検出で擬似ラベル化
- **train のラベル修正**: 陰性シリーズで Present 予測 > 0.9 のものは陽性に変更し、Exp0 で位置ラベルを付与
- **Exp4/5**: 修正済み train + 外部擬似ラベルで再学習 → ViT-L 0.856、EVA-L 0.858、MiT-B4 0.863

## 最終アンサンブル
- MiT-B4 2本に重み 0.25 ずつ、ViT-L/EVA-L に 0.125 ずつ → OOF AUC 0.882、Public 0.89
