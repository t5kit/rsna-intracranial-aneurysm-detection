# 18位 CE²⛰️Toyama🌊（Private 0.79979）

- Writeup: https://www.kaggle.com/competitions/rsna-intracranial-aneurysm-detection/writeups/18th-place-solution
- （コードのリンクなし）

## 一言で
2.5D セグ（smp.Unet + EfficientNet-B0）で血管クラスごとの ROI を作り → ROI 分類 → 血管クラス確率と掛け合わせて Top-k 平均で集約。

## Stage 1: 血管セグ + ROI 抽出
- smp.Unet（EfficientNet-B0）でスライス単位のマスク予測。入力 3×512×512（3ch のほうが 1ch より良い）
- CT はウィンドウ処理、MRI はパーセンタイル正規化
- 陰性/陽性/血管別の不均衡にはスライス単位で重み付けしたサンプラー。Dice 約0.66
- 血管クラスごとに予測マスクの外接矩形 + マージンで ROI。同一クラスの離れた領域は別 ROI に
- 陽性 ROI のヒット率は約94%。陰性 ROI は陰性シリーズ + 陽性シリーズで動脈瘤から 40mm 以上離れた領域

## Stage 2: ROI 分類
- 同じ bbox を隣接スライスにも適用して 2.5D 入力、アスペクト比を保って 224 にリサイズ + パディング
- EfficientNet-B0 / V2-S。ROI 単位の AUC 約0.94

## Stage 3: 集約
- 13 クラススコア = ROI の動脈瘤確率 × セグの血管クラス確率、Present は ROI 確率そのまま
- シリーズ単位は ROI スコアの Top-k 平均 → ローカル AUC 約0.81

## 提出
- LPS 座標系に揃え、z 軸の頭側 150mm だけ使用、最大 200 スライス

## 反省
- シリーズ単位に集約するとスコアが落ちた。偽陽性 ROI を除く後処理はどれも効かず
- 空間文脈を使う手法（2.5D LSTM、3D CNN）を検討すべきだった
- MRI T2 はずっと低く、専用モデルでも改善せず
