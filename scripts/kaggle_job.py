"""手元からコードを Kaggle Notebook に送って実行し、小さい結果ファイルだけを受け取る。

手元に torch や画像データが無くても、Kaggle の上でテスト・前処理・学習を回すための開発用ツール
（パッケージには含めない）。

  uv run python scripts/kaggle_job.py run test         # 送る → 終わるまで待つ → 結果を受け取る
  uv run python scripts/kaggle_job.py push preprocess-trial
  uv run python scripts/kaggle_job.py status test
  uv run python scripts/kaggle_job.py output test

仕組み:
- src/・configs/・tests/・pyproject.toml を tar.gz にして、実行用スクリプト（run.py）に埋め込む
- Kaggle の上では /tmp に展開し、PYTHONPATH=src でジョブのコマンドを実行する
- 作業フォルダは kaggle_jobs/<job>/（Kaggle のユーザー名が入るので .gitignore 対象）
- Notebook は常に非公開。GPU を使うジョブは --yes-gpu を付けたときだけ送る（人間の許可を取ってから）
- 受け取るのはログと小さいファイル（*.log / *.txt / *.json / *.csv）だけ。npz や重みは Kaggle に残す
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import subprocess
import sys
import tarfile
import time
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
JOBS_ROOT = REPO_ROOT / "kaggle_jobs"
PAYLOAD_PATHS = ["src", "configs", "tests", "pyproject.toml"]
COMPETITION = "rsna-intracranial-aneurysm-detection"
SMALL_FILES = r".*\.(log|txt|json|csv)$"


@dataclass
class Job:
    commands: list[list[str]]
    description: str
    gpu: bool = False
    internet: bool = True
    timeout_sec: int = 3600
    kernel_sources: list[str] = field(default_factory=list)  # 前のジョブの出力を入力にする


KAGGLE_PATHS = ["--paths", "configs/paths/kaggle.yaml"]
EXP001 = "configs/exp/exp001_cnn25d_baseline.yaml"

JOBS: dict[str, Job] = {
    "test": Job(
        commands=[["python", "-m", "pytest", "-q", "-rs"]],
        description="テスト一式（合成データのみ。torch のテストを含む）",
        timeout_sec=1800,
    ),
    "preprocess-trial": Job(
        commands=[
            [
                "python",
                "-m",
                "rsna_aneurysm.cli",
                "preprocess",
                "--exp",
                EXP001,
                *KAGGLE_PATHS,
                "--limit",
                "50",
                "--n-jobs",
                "4",
            ],
        ],
        description="前処理のお試し（先頭50シリーズ）",
        timeout_sec=3600,
    ),
    "preprocess": Job(
        commands=[
            [
                "python",
                "-m",
                "rsna_aneurysm.cli",
                "preprocess",
                "--exp",
                EXP001,
                *KAGGLE_PATHS,
                "--n-jobs",
                "4",
            ],
        ],
        description="前処理（全シリーズ）",
        timeout_sec=12 * 3600,
    ),
}

RUNNER_TEMPLATE = '''\
"""rsna-aneurysm のジョブ「{job}」（scripts/kaggle_job.py が自動生成。手で編集しない）"""
import base64, importlib.util, io, json, os, subprocess, sys, tarfile, time

PAYLOAD = "{payload}"
COMMANDS = {commands}
WORK = "/tmp/repo"
LOG = "/kaggle/working/job_log.txt"

def log(msg):
    print(msg, flush=True)
    with open(LOG, "a") as f:
        f.write(msg + "\\n")

with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD)), mode="r:gz") as tar:
    tar.extractall(WORK, filter="data")

# Kaggle に無い・古い依存だけ入れる（インターネットが必要）
need = []
try:
    import pydicom
    if int(pydicom.__version__.split(".")[0]) < 3:
        need.append("pydicom>=3")
except ImportError:
    need.append("pydicom>=3")
for mod, pkg in [("pytest", "pytest"), ("timm", "timm")]:
    if importlib.util.find_spec(mod) is None:
        need.append(pkg)
if need:
    log(f"pip install {{need}}")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=False)

env = dict(os.environ, PYTHONPATH=os.path.join(WORK, "src"))
versions = subprocess.run(
    [sys.executable, "-c",
     "import sys, torch, timm, pydicom, numpy, sklearn; "
     "print('python', sys.version.split()[0], '| torch', torch.__version__, '| cuda', torch.cuda.is_available(), "
     "'| timm', timm.__version__, '| pydicom', pydicom.__version__, '| numpy', numpy.__version__, "
     "'| sklearn', sklearn.__version__)"],
    capture_output=True, text=True, env=env,
)
log((versions.stdout or versions.stderr).strip())

summary = {{"job": "{job}", "commands": []}}
status = 0
for cmd in COMMANDS:
    cmd = [sys.executable if c == "python" else c for c in cmd]
    log("$ " + " ".join(cmd))
    start = time.time()
    proc = subprocess.Popen(cmd, cwd=WORK, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        log(line.rstrip())
    rc = proc.wait()
    summary["commands"].append({{"cmd": " ".join(cmd), "returncode": rc, "seconds": round(time.time() - start, 1)}})
    log(f"終了コード {{rc}}（{{time.time() - start:.0f}}秒）")
    if rc != 0:
        status = rc
        break
summary["status"] = "ok" if status == 0 else "failed"
with open("/kaggle/working/job_summary.json", "w") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
log(f"ジョブ全体: {{summary['status']}}")
'''


def kaggle(*args: str, check: bool = True) -> str:
    cmd = [sys.executable, "-m", "kaggle", *args]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = (proc.stdout + proc.stderr).strip()
    if check and proc.returncode != 0:
        raise SystemExit(f"kaggle {' '.join(args)} が失敗しました:\n{out}")
    return out


def username() -> str:
    m = re.search(r"username:\s*(\S+)", kaggle("config", "view"))
    if not m or m.group(1) == "None":
        raise SystemExit(
            "Kaggle のユーザー名が取れません。`kaggle auth login` などでログインしてください"
        )
    return m.group(1)


def slug(job: str) -> str:
    return f"rsna-aneurysm-{job}"


def build_payload() -> str:
    buf = io.BytesIO()

    def skip(info: tarfile.TarInfo):
        parts = Path(info.name).parts
        if "__pycache__" in parts or info.name.endswith((".pyc", ".pyo")):
            return None
        return info

    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel in PAYLOAD_PATHS:
            tar.add(REPO_ROOT / rel, arcname=rel, filter=skip)
    return base64.b64encode(buf.getvalue()).decode()


def build(job_name: str) -> Path:
    job = JOBS[job_name]
    job_dir = JOBS_ROOT / job_name
    job_dir.mkdir(parents=True, exist_ok=True)
    payload = build_payload()
    runner = RUNNER_TEMPLATE.format(
        job=job_name, payload=payload, commands=json.dumps(job.commands)
    )
    (job_dir / "run.py").write_text(runner, encoding="utf-8")
    meta = {
        "id": f"{username()}/{slug(job_name)}",
        "title": slug(job_name),
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": job.gpu,
        "enable_tpu": False,
        "enable_internet": job.internet,
        "dataset_sources": [],
        "kernel_sources": job.kernel_sources,
        "competition_sources": [COMPETITION],
        "model_sources": [],
    }
    (job_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"作成: {job_dir}（埋め込んだコード {len(payload) / 1024:.0f} KB）")
    return job_dir


def push(job_name: str, *, yes_gpu: bool) -> None:
    job = JOBS[job_name]
    if job.gpu and not yes_gpu:
        raise SystemExit(
            f"ジョブ「{job_name}」は GPU を使います。人間の許可を取ってから --yes-gpu を付けて実行してください"
        )
    job_dir = build(job_name)
    args = ["kernels", "push", "-p", str(job_dir), "-t", str(job.timeout_sec)]
    if job.gpu:
        args += ["--accelerator", "NvidiaTeslaT4"]
    print(kaggle(*args))


def status(job_name: str) -> str:
    out = kaggle("kernels", "status", f"{username()}/{slug(job_name)}")
    m = re.search(r'status "?(?:KernelWorkerStatus\.)?(\w+)', out)
    return (m.group(1) if m else out).upper()


def wait(job_name: str, interval: int = 30) -> str:
    start = time.monotonic()
    last = None
    while True:
        st = status(job_name)
        if st != last:
            print(f"  [{time.monotonic() - start:5.0f}秒] {st}", flush=True)
            last = st
        if st in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED"):
            return st
        time.sleep(interval)


def output(job_name: str) -> Path:
    out_dir = JOBS_ROOT / job_name / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    kaggle(
        "kernels",
        "output",
        f"{username()}/{slug(job_name)}",
        "-p",
        str(out_dir),
        "-o",
        "-q",
        "--file-pattern",
        SMALL_FILES,
    )
    files = sorted(p.relative_to(out_dir) for p in out_dir.rglob("*") if p.is_file())
    print(f"受け取ったファイル（{out_dir}）: {[str(f) for f in files]}")
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "action", choices=["build", "push", "status", "wait", "output", "run", "list"]
    )
    parser.add_argument("job", nargs="?", choices=list(JOBS))
    parser.add_argument(
        "--yes-gpu", action="store_true", help="GPU を使うジョブを送る（許可を取ってから）"
    )
    args = parser.parse_args(argv)
    if args.action == "list":
        for name, job in JOBS.items():
            print(f"{name:<18} {'GPU' if job.gpu else 'CPU'}  {job.description}")
        return 0
    if args.job is None:
        parser.error("ジョブ名を指定してください（list で一覧）")
    if args.action == "build":
        build(args.job)
    elif args.action == "push":
        push(args.job, yes_gpu=args.yes_gpu)
    elif args.action == "status":
        print(status(args.job))
    elif args.action == "wait":
        print(wait(args.job))
    elif args.action == "output":
        output(args.job)
    elif args.action == "run":
        push(args.job, yes_gpu=args.yes_gpu)
        time.sleep(20)  # 送った直前のバージョンの状態を拾わないように
        st = wait(args.job)
        output(args.job)
        return 0 if st == "COMPLETE" else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
