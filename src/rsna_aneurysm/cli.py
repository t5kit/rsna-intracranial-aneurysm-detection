"""コマンドライン：rsna-aneurysm <command>

  rsna-aneurysm download [--all]          コンペのデータを取得（既定はCSVのみ）
  rsna-aneurysm split                     CVの分割（folds.csv）を作って固定する（初回のみ）
  rsna-aneurysm preprocess --exp <yaml>   DICOMを縮小ボリューム（npz）にする（Kaggle上で実行）
  rsna-aneurysm localize-slices --exp <yaml>  localizer をスライス番号に直す（Kaggle上で実行）
  rsna-aneurysm series-geometry --exp <yaml>  患者の左右がどの軸かを調べる（Kaggle上で実行）
  rsna-aneurysm train --exp <yaml>        CVで学習・評価し、結果を記録する
  rsna-aneurysm merge-oof --exp <yaml> <oof.csv>...  別々に回した fold の OOF をまとめて CV を出す
  rsna-aneurysm predict --exp <yaml>      DICOM のフォルダから推論して CSV に書き出す
  rsna-aneurysm tags --series-root <dir>  DICOMタグ（IDのみ）をCSVに書き出す（Kaggle上で実行）
  rsna-aneurysm results                   記録済みの実験を一覧表示する

共通オプション: --paths kaggle（既定は local）。--exp・--paths は短い名前でもファイルのパスでもよい
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

from rsna_aneurysm.config import load_config


def cmd_download(args: argparse.Namespace) -> int:
    import importlib.util

    if importlib.util.find_spec("kaggle") is None:
        print("kaggle パッケージが必要です: `uv sync`（開発環境）または `pip install kaggle six`")
        return 1
    cfg = load_config(paths=args.paths)
    slug = cfg["competition"]["kaggle_slug"]
    out = cfg.data_root
    out.mkdir(parents=True, exist_ok=True)
    base = [sys.executable, "-m", "kaggle", "competitions", "download", "-c", slug, "-p", str(out)]
    if args.all:
        print(f"全データをダウンロードします（非常に大きいので注意）: {out}")
        cmds = [base]
    else:
        files = [cfg["competition"]["train_csv"], cfg["competition"]["localizers_csv"]]
        cmds = [[*base, "-f", f] for f in files]
    for cmd in cmds:
        if subprocess.run(cmd, check=False).returncode != 0:
            print(
                "ダウンロードに失敗しました。コンペへの参加・ルールへの同意と ~/.kaggle/kaggle.json を確認してください"
            )
            return 1
    for z in out.glob("*.zip"):
        with zipfile.ZipFile(z) as zf:
            zf.extractall(out)
        print(f"展開しました: {z.name}（zipは残しています）")
    return 0


def cmd_split(args: argparse.Namespace) -> int:
    from rsna_aneurysm.dataio.tables import load_train
    from rsna_aneurysm.evaluation import check_no_group_leak, make_folds

    cfg = load_config(paths=args.paths)
    if cfg.folds_csv.exists() and not args.force:
        print(f"既に存在します（固定済み）: {cfg.folds_csv}")
        return 0
    df = load_train(cfg)
    cv = cfg["cv"]
    folds = make_folds(
        df,
        id_column=cfg.id_column,
        group_column=cv["group_column"],
        stratify_on=cv["stratify_on"],
        n_splits=cv["n_splits"],
        seed=cv["seed"],
    )
    check_no_group_leak(df, folds, id_column=cfg.id_column, group_column=cv["group_column"])
    cfg.folds_csv.parent.mkdir(parents=True, exist_ok=True)
    folds.to_csv(cfg.folds_csv, index=False)
    print(f"作成しました: {cfg.folds_csv}")
    summary = folds.merge(df[[cfg.id_column, cv["stratify_on"]]], on=cfg.id_column)
    print(summary.groupby("fold")[cv["stratify_on"]].agg(["count", "mean"]).to_string())
    return 0


def cmd_preprocess(args: argparse.Namespace) -> int:
    from rsna_aneurysm.preprocess import parse_shard, run_preprocess

    cfg = load_config(args.exp, paths=args.paths)
    n_err = run_preprocess(
        cfg,
        limit=args.limit,
        n_jobs=args.n_jobs,
        overwrite=args.overwrite,
        shard=parse_shard(args.shard),
    )
    return 0 if n_err == 0 or not args.strict else 1


def cmd_localize_slices(args: argparse.Namespace) -> int:
    from rsna_aneurysm.localizer import run_localize_slices

    cfg = load_config(args.exp, paths=args.paths)
    n_err = run_localize_slices(cfg, n_jobs=args.n_jobs, limit=args.limit)
    return 0 if n_err == 0 or not args.strict else 1


def cmd_series_geometry(args: argparse.Namespace) -> int:
    from rsna_aneurysm.geometry import run_series_geometry

    cfg = load_config(args.exp, paths=args.paths)
    n_err = run_series_geometry(cfg, n_jobs=args.n_jobs, limit=args.limit)
    return 0 if n_err == 0 or not args.strict else 1


def cmd_train(args: argparse.Namespace) -> int:
    from rsna_aneurysm.train import run_cv

    cfg = load_config(args.exp, paths=args.paths)
    run_cv(cfg, log=not args.no_log, folds=args.folds)
    return 0


def cmd_merge_oof(args: argparse.Namespace) -> int:
    from rsna_aneurysm.train import merge_oof

    cfg = load_config(args.exp, paths=args.paths)
    merge_oof(cfg, args.oof, log=not args.no_log, notes=args.notes)
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    from rsna_aneurysm.dataio.tables import find_data_root, load_train_with_folds
    from rsna_aneurysm.predict import Predictor, run_predict

    cfg = load_config(args.exp, paths=args.paths)
    series_root = args.series_root or find_data_root(cfg) / "series"
    if not series_root.is_dir():
        print(f"フォルダがありません: {series_root}")
        return 1
    ids, truth = None, None
    if args.fold is not None:  # train の1 fold を擬似テストにする（正解と比べてスコアを出す）
        df = load_train_with_folds(cfg)
        truth = df[df["fold"] == args.fold].reset_index(drop=True)
        ids = truth[cfg.id_column].tolist()
    if args.limit is not None:
        if ids is None:
            ids = sorted(p.name for p in series_root.iterdir() if p.is_dir())
        ids = ids[: args.limit]
        truth = truth.iloc[: args.limit] if truth is not None else None
    out = args.out or cfg.output_root / cfg.experiment_name / (
        "submission.csv" if args.fold is None else f"predict_fold{args.fold}.csv"
    )
    predictor = Predictor.from_config(
        cfg, args.checkpoints, device=args.device, n_workers=args.n_workers
    )
    preds = run_predict(predictor, series_root, ids=ids, out=out, id_column=cfg.id_column)
    if truth is not None:
        from rsna_aneurysm.evaluation import per_label_auc, score

        labels = cfg.all_labels
        s = score(truth[labels], preds[labels], cfg)
        aucs = per_label_auc(truth[labels], preds[labels], labels)
        print(f"fold {args.fold}（DICOM から直接推論、{len(ids)} シリーズ）: スコア {s:.5f}")
        print(f"  {cfg.presence_label}: {aucs[cfg.presence_label]:.4f}")
    return 0


def cmd_tags(args: argparse.Namespace) -> int:
    from rsna_aneurysm.dataio.dicom_tags import extract

    if not args.series_root.is_dir():
        print(f"フォルダがありません: {args.series_root}")
        return 1
    extract(args.series_root, args.out)
    return 0


def cmd_results(args: argparse.Namespace) -> int:
    from rsna_aneurysm.tracking import load_results

    rows = load_results()
    if not rows:
        print("まだ記録がありません")
        return 0
    for r in rows:
        cv = "-" if r.get("cv_score") is None else f"{r['cv_score']:.5f}"
        print(
            f"{r['timestamp']}  {r['status']:<10} {cv:>8}  {r['experiment']}  ({r.get('git_commit')})"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rsna-aneurysm", description="RSNA Intracranial Aneurysm Detection"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_paths(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--paths",
            type=Path,
            default=None,
            help="configs/paths/*.yaml か短い名前（kaggle / local。既定: local）",
        )

    p = sub.add_parser("download", help="コンペのデータを取得")
    add_paths(p)
    p.add_argument("--all", action="store_true", help="画像を含む全データ（非常に大きい）")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("split", help="folds.csv を作って固定する")
    add_paths(p)
    p.add_argument(
        "--force", action="store_true", help="既存の folds.csv を上書き（通常は使わない）"
    )
    p.set_defaults(func=cmd_split)

    p = sub.add_parser("preprocess", help="DICOMを縮小ボリューム（npz）にする")
    add_paths(p)
    p.add_argument(
        "--exp", type=Path, required=True, help="configs/exp/*.yaml（volume の設定を読む）"
    )
    p.add_argument("--limit", type=int, default=None, help="先頭の N シリーズだけ（お試し用）")
    p.add_argument("--n-jobs", type=int, default=1, help="並列に処理するプロセス数")
    p.add_argument("--overwrite", action="store_true", help="既存の npz も作り直す")
    p.add_argument(
        "--shard", default=None, help="K/N：シリーズを N 個に分けた K 番目（0 から）だけを処理する"
    )
    p.add_argument("--strict", action="store_true", help="1件でも失敗したら終了コード 1")
    p.set_defaults(func=cmd_preprocess)

    p = sub.add_parser("localize-slices", help="localizer を前処理と同じ並びのスライス番号に直す")
    add_paths(p)
    p.add_argument(
        "--exp", type=Path, required=True, help="configs/exp/*.yaml か短い名前（例: exp007）"
    )
    p.add_argument("--limit", type=int, default=None, help="先頭の N シリーズだけ（お試し用）")
    p.add_argument("--n-jobs", type=int, default=1, help="並列に処理するプロセス数")
    p.add_argument("--strict", action="store_true", help="1行でも失敗したら終了コード 1")
    p.set_defaults(func=cmd_localize_slices)

    p = sub.add_parser("series-geometry", help="患者の左右がボリュームのどの軸かを調べる")
    add_paths(p)
    p.add_argument(
        "--exp", type=Path, required=True, help="configs/exp/*.yaml か短い名前（例: exp007）"
    )
    p.add_argument("--limit", type=int, default=None, help="先頭の N シリーズだけ（お試し用）")
    p.add_argument("--n-jobs", type=int, default=1, help="並列に処理するプロセス数")
    p.add_argument("--strict", action="store_true", help="1件でも失敗したら終了コード 1")
    p.set_defaults(func=cmd_series_geometry)

    p = sub.add_parser("train", help="CVで学習・評価する")
    add_paths(p)
    p.add_argument(
        "--exp", type=Path, required=True, help="configs/exp/*.yaml か短い名前（例: exp007）"
    )
    p.add_argument("--no-log", action="store_true", help="results.jsonl に記録しない")
    p.add_argument(
        "--folds",
        type=int,
        nargs="+",
        default=None,
        help="回す fold（設定の train.folds より優先）",
    )
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("merge-oof", help="別々に回した fold の OOF をまとめて CV を出す")
    add_paths(p)
    p.add_argument("--exp", type=Path, required=True, help="configs/exp/*.yaml（実験名とラベル）")
    p.add_argument(
        "oof", type=Path, nargs="+", help="oof.csv（fold 列つき）。fold が重なれば後のものを使う"
    )
    p.add_argument("--no-log", action="store_true", help="results.jsonl に記録しない")
    p.add_argument("--notes", default="", help="results.jsonl の notes に書く")
    p.set_defaults(func=cmd_merge_oof)

    p = sub.add_parser("predict", help="DICOM のフォルダから推論して CSV に書き出す")
    add_paths(p)
    p.add_argument("--exp", type=Path, required=True, help="configs/exp/*.yaml（学習と同じもの）")
    p.add_argument(
        "--series-root",
        type=Path,
        default=None,
        help="シリーズのフォルダが並ぶ場所（既定: コンペのデータの series/）",
    )
    p.add_argument(
        "--checkpoints",
        nargs="+",
        default=None,
        help="重み（ファイル・フォルダ・ワイルドカード）。既定: outputs/<実験名>/fold*.pt",
    )
    p.add_argument("--out", type=Path, default=None, help="書き出す CSV")
    p.add_argument(
        "--fold",
        type=int,
        default=None,
        help="train のこの fold を推論し、正解と比べてスコアを出す",
    )
    p.add_argument("--limit", type=int, default=None, help="先頭の N シリーズだけ（お試し用）")
    p.add_argument("--device", default="auto", help="auto / cpu / cuda")
    p.add_argument(
        "--n-workers", type=int, default=8, help="DICOM を並行に読むスレッド数（結果は変わらない）"
    )
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("tags", help="DICOMタグ（IDのみ）をCSVに書き出す")
    p.add_argument("--series-root", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("series_tags.csv"))
    p.set_defaults(func=cmd_tags)

    p = sub.add_parser("results", help="記録済みの実験を一覧表示")
    p.set_defaults(func=cmd_results)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
