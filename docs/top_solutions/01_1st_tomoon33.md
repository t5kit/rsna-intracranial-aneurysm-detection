# 1位 tomoon33（Private 0.87912）

- Writeup: https://www.kaggle.com/competitions/rsna-intracranial-aneurysm-detection/writeups/1st-place-solution
- 学習コード: https://github.com/uchiyama33/rsna2025_1st_place
- 提出Notebook: https://www.kaggle.com/code/tomoon33/rsna2025-submission-1st-place

## 一言で
nnU-Netで血管をセグメンテーション → 血管マスクで ROI と「部位ごとの特徴プーリング」を行う 3D 分類器。**血管セグを事前学習したエンコーダを分類バックボーンに流用**したのが最大の効き所。

## パイプライン
1. **前処理**
   - 品質不良の約60シリーズを除外（向きの異常、壊れたDICOM、不自然なスライス間隔）
   - シリーズ内で多数派の Rows×Cols / PixelSpacing のスライスだけ残し、外れたスライス間隔も除去
   - `dcm2niix` で NIfTI 化（失敗時は `gdcmconv --raw` してリトライ）
   - nnU-Net の `SimpleITKIOWithReorient` で向きを統一、volume 単位 z-score
   - CV: multilabel-stratified 5-fold
2. **血管セグ（coarse-to-fine, nnU-Net v2 `nnUNetResEncUNetMPlans` 3d_fullres ×3）**
   - Model1（粗）: 1.0mm 等方、3 血管グループ（後方循環+脳底 / MCA / その他）、Dice+CE。sliding window（overlap 0.2）→ 二値化 → DBSCAN で外れ除去 → 最大クラスタ重心で 140mm 立方を切り出し
   - Model2（精・バランス型）: spacing (0.80, 0.45, 0.44)、Dice+CE+SkeletonRecall(w=1)
   - Model3（精・recall型）: 同 spacing、Tversky+CE+SkeletonRecall(w=3)
   - 精モデルは左右反転augを無効化（解剖の左右差を守る）、強めの強度・幾何aug、低解像度シミュレーション
   - Model2 の血管マスクから bbox を取り、マージン付きで分類用 ROI を再クロップ
3. **ROI 分類（13部位 + Aneurysm Present）**
   - 入力 128×256×256。バックボーンは**血管セグで事前学習済みの nnU-Net**（timm の 2.5D/3D より精度・学習速度とも上）
   - デコーダ最終ブロックを削除（性能低下なし）
   - 補助タスク: 各動脈瘤位置に半径5pxの球を再構成するセグ
   - 部位ヘッド: 血管マスク（Model2/3 両方）で部位ごとに Masked Pooling → エンコーダ GAP と結合 → Location-Aware Transformer → MLP
   - Present ヘッド: 全血管マスクの union でプーリング + GAP → 別 MLP
   - 14ラベルはそれぞれ独立した二値分類
   - 損失: 部位・Present は BCE、補助セグは Balanced BCE + Focal-Tversky++。重みは 部位 0.1 / Present 0.05 / 補助 1.0（分類の重みを上げると過学習）
   - aug: ノイズ、平滑化、強度シフト、コントラスト、シャープ化、反転、3軸flip、±10°回転、±10%拡縮・シア、グリッド歪み、低解像度
   - AdamW lr 1e-4、実効 batch 8（勾配累積）、cosine + warmup、EMA
   - 推論: 5fold のうち 4 fold 平均 + 左右反転 TTA
4. **その他**
   - フェイルセーフ: セグ/ROI で異常があれば各クラスの OOF 平均値を出力
   - 3 血管グループの位置関係から軸の入れ替えを推定して向きを補正（train では効いたが LB 変化なし）

## 計算時間
- 学習（RTX 4090 1枚）: nnU-Net Model2 14h、分類器 128×256×256 が 12h
- 推論（T4×2）: 1シリーズあたり 前処理 約4s、血管セグ 約10.7s、分類 約3.3s

## アブレーション（fold0-2、96×192×192）
| 設定 | Score |
|---|---|
| 最終モデル（128×256×256） | 0.916 |
| 最終モデル（96×192×192） | 0.902 |
| Location-Aware Transformer なし | 0.896 |
| FocalTversky++ → Dice | 0.899 |
| 損失重みを全部 1.0 | 0.884 |
| **バックボーン事前学習なし** | **0.794** |
| Model3 なし | 0.891 |
| 補助セグ損失なし | 0.876 |

## 試行錯誤から得た教訓
- end-to-end 3D 分類器（補助ヘッド付き）では Present は取れても 13 部位が取れなかった
- nnU-Net の血管セグは全モダリティで素直に学習・汎化する → 「血管ファースト」の2段構成へ
- 「画像＋部位マスク」の2ch入力で14回推論する案は重すぎ → 1回の forward で Masked Pooling する形に落ち着いた
