# 6位 Ian, Theo & Bartley（Private 0.84007、Educational Merit Award）

- Writeup: https://www.kaggle.com/competitions/rsna-intracranial-aneurysm-detection/writeups/6th-place-solution
- パイプライン図: https://ibb.co/Lzqg59YK
- （Writeup にコードのリンクはなし）

## 一言で
2.5D パイプライン: 頭蓋クロップ → 2D フレーム分類（CoAtNet / MaxViT の rmlp 系）→ シーケンスモデルで集約。2年前の RSNA で Theo が2位を取った解法がベース。CV 0.895 / Public 0.84 / Private 0.84。

## モデル
- **頭蓋 ROI クロップ**: ネット上のオープンデータで学習したシンプルな 3D U-Net。全ての向きで動く
- **血管セグ（学習時のみ）**: axial のみ対応。左右情報を与える position encoding、マスク膨張 + Dice で不均衡対策。用途は 2D モデル用の良い陰性サンプルを選ぶこと（血管クロップ分類は不調）
- **2D 分類（主力）**: `coatnet_rmlp_2_rw_384`、`maxvit_rmlp_base_rw_384`
  - 相対位置エンコーディング MLP（rmlp）が効く（13部位の区別には位置情報が重要）
  - logits 層の前で左右情報を失わないカスタムプーリング
  - coronal と axial を扱う。推論時は sagittal を axial に変換、学習時は sagittal を無視
- **シーケンスモデル**: 2D 予測の単純な max で CV 0.87、カスタムのシーケンスモデルで 0.88、3モデルアンサンブルで 0.895
  - 推論時間削減: モダリティごとにフレーム数の上限、64枚超は半分、128枚超は 1/4 だけ推論（3枚隣接入力なので情報は失われにくい）

## それぞれ CV +0.01 程度効いたもの
- 動脈瘤が出る範囲に固定比率でさらにクロップ
- 強めの ShiftScaleRotate と色 aug
- CutMix / Mixup
- 左右反転 + ターゲットも反転
- 隣接2フレームを使って3ch化
- SliceSpacing が小さいときは隣接フレームを離して取る
- Ian が localizer を手で精緻化してセグマスクを作成 → 陽性フレームのサンプリング精度向上

## CV は上がらなかったが堅牢性のため残したもの
- OpenNeuro の外部データ
- axial → coronal 変換 aug

## メモ
- 3D パイプラインも LB 0.79 まで出ていたが、CV の伸びが小さく（<0.01）提出の実行時間も不安定だったのでブレンドを見送り
