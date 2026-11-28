# 提出用Notebook

このコンペはコード提出型で、提出物はインターネット接続なしで動く Kaggle Notebook である必要がある。

方針:
- このパッケージ（`src/rsna_aneurysm/`）と学習済みの重みを、非公開の Kaggle Dataset / Kaggle Models としてアップロードする
- 提出用Notebookは、それを `pip install --no-deps` で入れて `rsna_aneurysm.predict` を呼ぶだけの薄いものにする
- ロジックを Notebook に書かない（差分が追えず、テストもできないため）
