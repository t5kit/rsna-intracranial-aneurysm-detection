# RSNA Intracranial Aneurysm Detection (2025) 上位解法まとめ

Kaggle: https://www.kaggle.com/competitions/rsna-intracranial-aneurysm-detection
タスク: CTA / MRA / MRI(T1post, T2) のシリーズごとに、動脈瘤の有無（Aneurysm Present）と13部位の有無を予測。評価は AUC 系（Present と13部位の重み付き平均）。1,147チーム参加。推論は Kaggle Notebook（T4×2、12時間）で、test では一部 DICOM タグが欠けている。

収集日: 2026-12-01。各ファイルは Kaggle の公式 Writeup を日本語で要約したもの（原文の転載ではない）。数値の詳細は各 Writeup のリンク先を参照。

## 一覧

| 順位 | チーム | Private | 方式 | 公開コード | ファイル |
|---|---|---|---|---|---|
| 1 | tomoon33 | 0.879 | 3D: nnU-Net 血管セグ → 血管マスクで部位別プーリングする 3D 分類 | GitHub + Notebook | [01](01_1st_tomoon33.md) |
| 2 | BraveCoWCoW | 0.867 | 3D: 2D 三軸 ROI → 224³ nnU-Net マルチタスク（セグ + 分類） | GitHub + 論文 + モデル + セグラベル | [02](02_2nd_BraveCoWCoW.md) |
| 3 | BTYND | 0.851 | 3D: YOLO で ROI → stride を減らした 3D ResNet-18 + Top-N 平均 | GitHub + Notebook | [03](03_3rd_BTYND.md) |
| 4 | Harshit Sheoran | 0.848 | 2.5D: ViT で ROI 座標回帰 → CoaT/MaxViT スライス分類 → max | Kaggle Dataset + Notebook | [04](04_4th_HarshitSheoran.md) |
| 5 | more CV challenge pls | 0.847 | 2.5D: YOLO で脳クロップ → ViT-L/EVA-L/MiT-B4 分類 + 外部データ擬似ラベル | GitHub + Notebook | [05](05_5th_moreCVchallengepls.md) |
| 6 | Ian, Theo & Bartley | 0.840 | 2.5D: 頭蓋クロップ → CoAtNet/MaxViT(rmlp) → シーケンスモデル | なし | [06](06_6th_IanTheoBartley.md) |
| 7 | MIC-DKFZ | 0.832 | 3D: nnU-Net ResEnc で14ch blob 回帰（TopK BCE）、単モデル | GitHub + Notebook | [07](07_7th_MIC-DKFZ.md) |
| 8 | Konni | 0.825 | 2.5D: ConvNeXt(DINOv3) スライス分類 → Transformer | GitHub + Notebook | [08](08_8th_Konni.md) |
| 9 | Vibes and Genius Trade-Off | 0.823 | 2.5D YOLO ×2 + 2D→3D CenterNet + GBDT スタッキング | GitHub + Notebook | [09](09_9th_VibesAndGeniusTradeOff.md) |
| 11 | ←→AB | 0.822 | 2.5D: TotalSegmentator → CoW セグ + 動脈瘤特徴 → RNN 群 | 参考コードのみ | [11](11_11th_AB.md) |
| 15 | TakafumiOuchi | 0.806 | 2.5D Faster R-CNN（3断面）→ RoI 特徴を DeiT で集約 | Kaggle Dataset | [15](15_15th_TakafumiOuchi.md) |
| 18 | CE²⛰️Toyama🌊 | 0.800 | 2.5D セグで血管別 ROI → ROI 分類 → Top-k | なし | [18](18_18th_CE2Toyama.md) |
| 38 | Carlos Calvin | 0.732 | 3D U-Net ヒートマップ + NMS ヒューリスティック | なし | [38](38_38th_CarlosCalvin.md) |

10・12〜14・16・17位は Writeup の投稿なし（2026-12-01 時点）。

## 横断的な知見

### 1. 2段構成（ROI → 分類）がほぼ全チーム共通
- 頭部の一部（Circle of Willis 周辺）だけに絞ると精度・速度とも上がる
- ROI の出し方はいろいろ: 3D 血管セグ（1位）、2D 三軸セグ（2位）、MIP + YOLO（3位）、ViT で座標回帰（4位）、平均画像 + YOLO（5位）、3D U-Net 頭蓋/脳セグ（6・11位）、固定 ROI（7位）

### 2. 3D と 2.5D はどちらでも上位に入れる
- **3D 系（1・2・3・7位）**: nnU-Net が強い。1・2・7位はいずれも nnU-Net ベース
- **2.5D 系（4・5・6・8・9位）**: 隣接スライスを3ch化した 2D 分類 + 集約（max / シーケンスモデル / Transformer）。ImageNet 事前学習の大きなバックボーン（CoAtNet, MaxViT, ViT-L, EVA-L, ConvNeXt）を使える

### 3. 血管セグの活用
- 1位: 血管セグで事前学習したエンコーダを分類に流用（なしだと 0.902 → 0.794 と最大の差）+ 部位マスクで特徴をプーリング
- 2位: 血管/動脈瘤セグを補助タスクに。外部の TopCoW / TopBrain ラベルで強化
- 6位: 陰性サンプルを選ぶためだけに使用
- 3位・4位は血管セグが安定せず不採用 → チームの実装力次第

### 4. 位置ラベルを密な教師に変える
- 球 / Gaussian / EDT blob / ヒートマップ（1・2・7・9・38位）、bbox の手アノテ（5位）、動脈瘤マスクの反復生成（2・6位）
- シリーズラベルだけの学習より位置情報を使うほうが良いという報告が多い

### 5. 左右反転 + 左右ラベル入れ替え
- 2・5・6・8・15位が採用（2位はこれと TTA 8x で Private +0.005）。1・7位は左右 flip を切っている（左右差を保つ方針）。どちらにするかは要検証

### 6. 陰性サンプリングと不均衡対策
- hard negative mining（8・11位）、OOF で偽陽性を多めにサンプリング（8位）、陰性を等間隔に抜き出す（9位）
- 4位は重み付きサンプリングが効かず、残りのスライスに soft pseudo-label 蒸留で +0.03 CV

### 7. データ品質・堅牢性
- 向きの異常（1・2・7・15位で対処）、DICOM タグ欠損（2位はスライス数から spacing を推定、3位は画像から spacing を回帰して +0.01）、品質不良シリーズの除外（1位約60件、7位10件）
- フォールバック: 1位は OOF 平均を返す。2位はフォールバックなしで全件を通す方針
- ラベルの誤り（左右・ICA 区分の取り違え）の手修正（2位）、高確信度の陰性を陽性に修正（5位）

### 8. Kaggle 推論環境の制約
- 12時間制限とランタイムのばらつきで多くのチームがタイムアウト（2・7・8・9・11位が言及）
- 対策: エンコーダ＋分類ヘッドだけ実行（2位）、GPU 2枚にパッチや volume を分配（7・11位）、長いシーケンスを間引く（6・8位）、MONAI の GPU 前処理（11位）

### 9. Public と Private の差
- 多くのチームで Private が Public より 0.02〜0.05 低い（11位は 0.877 → 0.822）。2位は test セット間で異常症例の分布が違う可能性を指摘

## 外部データ（Writeup で言及されたもの）
- TopCoW: https://zenodo.org/records/15692630（2位）
- TopBrain: https://zenodo.org/records/16878417（2位）
- Lausanne TOF-MRA: https://openneuro.org/datasets/ds003949/versions/1.0.1（5・7位）
- Royal Brisbane TOF-MRA: https://openneuro.org/datasets/ds005096/versions/1.0.3（5・7位）
- 注意: 7位によると ADAM と Large IA Segmentation dataset はコンペで使用不可だった

## Claude Code での使い方の例
- `@docs/top_solutions/SUMMARY.md を読んで、1位の構成でベースラインを実装する計画を立てて`
- `@docs/top_solutions/02_2nd_BraveCoWCoW.md の左右反転＋ラベル入れ替えを今の dataloader に追加して`
- 公開コードを読ませたいときは、該当の GitHub リポジトリを clone して `third_party/` に置くと参照しやすい
