# 3位 BTYND（Private 0.85065）

- Writeup: https://www.kaggle.com/competitions/rsna-intracranial-aneurysm-detection/writeups/3rd-place-solution
- 推論: https://www.kaggle.com/code/tamotamo/rsna2025-3rd-place-inference
- 学習: https://github.com/tamotamo17/RSNA2025-3rd-place-solution

## 一言で
YOLO で血管領域を 2D 検出 → 3D ROI を切り出し → **stride を減らして特徴マップを大きくした 3D ResNet-18** で位置ごとに14クラス分類 → Top-N 平均で集約。11モデルのアンサンブル。

## Stage 1: 血管領域検出
- 血管セグは症例によって安定しなかったので検出に切り替え
- 動脈瘤の位置は axial の XY で比較的そろっている → sagittal・coronal の中央スライスを入力
- セグマスクの MIP から 2D bbox を作り、YOLOv8n / YOLOv8m で学習（val mAP@0.5 > 0.95）
- sagittal と coronal の検出を組み合わせて 3D ROI を作り、90mm³ または 120mm³ の固定サイズで切り出し

## Stage 2: 3D ROI 分類
- timm-3d の 3D ResNet-18。BYU コンペ 4 位解法がヒント
- 特徴マップの各位置に14クラスの分類ヘッドを付け、weighted BCE（マルチラベル）
- 128³ 入力で 4×4×4 の特徴マップだと不調 → 一部の conv の stride を 2→1 にして特徴マップを拡大
- 特徴マップ 8³→25³、入力 128³→196³ で単 fold LB が 0.77→0.81
- 推論: 各クラスで、空間位置ごとのスコアを並べて上位 N 個を平均（N はモデル設定次第）

## アンサンブル
- クロップサイズ・解像度・stride 変更の組み合わせで 11 モデル（全て 3D ResNet-18）→ Public 0.86 / Private 0.84

## 欠損 DICOM タグ対策（Private 0.84→0.85）
- test でタグ欠損が多い → 画像の見た目から voxel spacing を回帰するモデルを作成
- 512×512 に pad/center crop、Z 中央の 10 スライスを隣接スライスと 2.5D RGB 化 → EfficientNetV2-S で回帰し 10 枚平均
- MAE: X 0.015mm / Y 0.020mm / Z 0.071mm

## 効かなかったこと
- 血管セグ
- モダリティ・撮像面の補助ヘッド
- MIL、LSTM、デコーダヘッドなどの複雑なモデル
