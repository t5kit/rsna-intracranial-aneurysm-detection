# 2位 BraveCoWCoW（Private 0.86732 / Public 0.90035＝Public 1位）

- Writeup: https://www.kaggle.com/competitions/rsna-intracranial-aneurysm-detection/writeups/2nd-place-solution
- 論文: https://arxiv.org/abs/2606.26706
- コード: https://github.com/PengchengShi1220/RSNA2025_Intracranial-Aneurysm-Detection
- 推論デモ: https://www.kaggle.com/code/pengchengshi/bravecowcow-2nd-place-inference-demo
- 最終提出: https://www.kaggle.com/code/pengchengshi/bravecowcow-2nd-place-inference-final-submission
- Stage1 モデル: https://www.kaggle.com/models/pengchengshi/dataset180_2d_vessel_box_seg_stable
- Stage2 モデル: https://www.kaggle.com/models/pengchengshi/dataset660_26classes_resize224_4661
- セグラベル（26クラス）: https://huggingface.co/datasets/spc819/rsna2025-aneurysm-26class-seg
- 3D Slicer プラグイン: https://github.com/murong-xu/SlicerBraveCowCow

## チーム
TopCoW / TopBrain（MICCAI の Circle of Willis・脳血管セグ課題）の主催者を含む研究者チーム。nnU-Net ベース。

## 一言で
2D 三軸スライスで素早く ROI → 224³ にリサイズした 3D nnU-Net でマルチタスク学習（血管＋動脈瘤セグ + 分類）。**セグラベルの品質改善**と **左右反転＋ラベル入れ替え（aug と TTA）** が大きく効いた。

## データ処理
- multi-frame DICOM、test で欠けたタグなどで dicom2nifti が壊れる → pydicom に切り替え、スライス数から spacing を当てる（例: 45枚未満なら 5mm）
- T2 専用の向き分類器を学習して向きを補正
- 最終推論では try-except で 0.5 を返すフォールバックを使わず、全件を正しく通すことを重視

## Stage 1: 2D 三軸 ROI 抽出
- 各軸の 1/4・1/2・3/4 位置から 3 枚ずつ、計 9 スライス
- nnU-Net 2D で血管領域を二値セグ → bbox
- sliding window のパッチを batch 次元にまとめて推論し高速化。train 全件で正しく動作

## Stage 2: 3D マルチタスク
- 全データを 224×224×224 にリサイズ（spacing・モダリティを統一）
- nnU-Net 3D + 血管/動脈瘤セグヘッド + 分類ヘッド、スクラッチ学習
- Cross-attention pooling（平均プーリングより収束が速い）
- モダリティ4クラス分類ヘッド（学習が安定）
- 推論はエンコーダ＋分類ヘッドのみ実行して高速化
- 左右反転時にラベルとマスクの左右を入れ替え → データ実質2倍
- 希少クラスはオーバーサンプリング + CE 重み増
- 損失: 動脈瘤中心のヒートマップで重み付けした CE
- TTA 8x（flip、出力の左右ラベルを入れ替え）
- 最終は2 fold アンサンブル（T4×2 で約9時間、タイムアウト回避で控えめに）

## ラベル作成・外部データ
- 動脈瘤マスク: 中心座標 + 軽い手動アノテ → 自前セグモデルで反復的に生成・修正
- 13クラス血管セグと中心点からの距離ヒートマップで動脈瘤マスクを精緻化
- 公式ラベルの左右取り違え、supra/infra-clinoid ICA の取り違え等を見つけ次第手で修正
- 血管マスク: 公式 cow-seg + TopCoW + TopBrain を統合、T2・T1post の難例は手修正
- 外部データ: TopCoW（https://zenodo.org/records/15692630、LargeIA は除外）、TopBrain（https://zenodo.org/records/16878417）

## アブレーション（Public / Private）
| 設定 | Public | Private |
|---|---|---|
| Baseline（初版セグラベル, fold0, 100ep） | 0.844 | 0.813 |
| + TTA 4x | 0.871 | 0.825 |
| + セグラベル改善 | 0.888 | 0.857 |
| + 左右aug（ラベル入替）+ TTA 8x | 0.898 | 0.862 |
| + 2 fold アンサンブル | 0.900 | 0.867 |

## 知見
- 2D 三軸 ROI で推論が大幅に高速化
- 血管セグを入れると動脈瘤セグ・分類とも明確に改善
- 0.5 フォールバックをやめた後、Public と Private に一貫して 3〜4% の差 → 両 test セットで異常症例の分布が違う可能性
