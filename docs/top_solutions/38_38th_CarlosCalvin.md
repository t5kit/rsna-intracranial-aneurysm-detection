# 38位 Carlos Calvin（Private 0.73171、銀）

- Writeup: https://www.kaggle.com/competitions/rsna-intracranial-aneurysm-detection/writeups/38nd-place-solution

## 一言で
3D U-Net（ResNet3D バックボーン、5 fold）で13チャンネルのヒートマップを予測 → ヒューリスティックで確率化する2段構成。

## 詳細
- 直接の 3D 分類が不調だったのでセグ型に切り替え
- GT: 各チャンネルで動脈瘤座標に Gaussian カーネルを置く
- 後処理: ヒートマップに NMS してチャンネルごとのピークを取得 → 多くの症例で動脈瘤は3個以下なので上位3候補を残し、それ以下は指数 1.5 で抑制
- Present = 1 − Π(1 − p_i)（p_i は抑制後の上位 k 候補）
- CV 約0.75 / Public 0.73 / Private 0.73。CV と LB が一致していた
