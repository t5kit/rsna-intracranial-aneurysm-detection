# 7位 MIC-DKFZ（Private 0.83173、Educational Merit Award）

- Writeup: https://www.kaggle.com/competitions/rsna-intracranial-aneurysm-detection/writeups/7th-place-solution
- GitHub: https://github.com/MIC-DKFZ/kaggle-rsna-intracranial-aneurysm-detection-2025-solution
- 推論 Notebook: https://www.kaggle.com/code/st3v3d/7th-place-solution-3d-nnu-net-blob-regression
- チェックポイント: https://www.kaggle.com/datasets/st3v3d/rsna-2025-7th-place-checkpoint
- パッケージ: https://www.kaggle.com/datasets/st3v3d/rsna-2025-7th-place-packages

## チーム
nnU-Net の開発元（ドイツがん研究センター DKFZ の Medical Image Computing / Helmholtz Imaging）。

## 一言で
**多チャンネル blob 回帰**として定式化。nnU-Net ResEnc 3D U-Net をスクラッチで学習し、TopK(20%) BCE で最適化、チャンネルごとの max を確率にする。単モデル・TTA なしで 0.83/0.83。BYU 2025 の自分たちの2位解法を流用。

## データ
- pydicom で NIfTI 化（2D DICOM は並列処理）、SimpleITK で RAS に揃える
- 頭頂側中央に 200×160×160 mm の ROI（train の動脈瘤が全部入ることを確認）
- 向きの異常は flip で修正、完全に空の画像など重度の不良10件は除外

## 前処理・モデル
- nnU-Net 3d_fullres、train の中央値 spacing (0.70, 0.47, 0.47) にリサンプル、global mean/std で z-score
- リサンプルは PyTorch の高速実装（scipy.ndimage.zoom より速い）
- ResEnc U-Net、6ステージ [32, 64, 128, 256, 320, 320]
- CV は血管クラスでなくモダリティで層化した 5 fold（チューニングは fold0 のみ）

## Blob 回帰
- GT は半径5voxel の球（値＝血管クラス）としてセグマップに保存 → nnU-Net の通常の aug を通す（左右ラベルがあるので左右ミラーはなし）
- dataloader の最後で各動脈瘤を該当チャンネルの blob に変換。14ch（14番目 Present は13チャンネルの画素ごと max）
- 「EDT blob」: 球にユークリッド距離変換をかけて [0,1] にスケール。最適半径 65 voxel（15〜95 で探索）
- batch 32、patch 96×160×128、SGD lr 0.01 + polyLR、3000 epoch × 250 iter
- 損失: バッチ全体で損失上位20%の voxel だけで BCE
- 4×A100 40GB で 4.5 日

## 推論
- パッチごとに blob 回帰 → チャンネルごと max → パッチ間で max
- T4×2 にパッチを均等に分配、単モデル、約8時間

## 結果と反省
- 提出が通ったのは 1500 epoch のチェックポイントまで（それ以降はタイムアウト）
- 内部検証では後半のチェックポイント、TTA、パッチの Gaussian 重み付けでさらに伸びる見込みだった
- 内部 CV は 0.9 近くまで上がったが LB には出ず原因不明
- セグマスクを補助出力に使わなかった（他チームでは効いていた）

## 効かなかったこと
- nnDetection（Retina U-Net）による検出: Public は良かったが Private と内部検証で劣った
- 1mm 等方リサンプル: 大きく悪化
- 外部動脈瘤データとの co-training（許可外データ除外後も効果なし）
- 大きいパッチサイズ
