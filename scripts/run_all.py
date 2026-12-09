# -*- coding: utf-8 -*-
"""实验流水线（两阶段）：训练（qrun）与评估（evaluate.py）分进程执行，支持断点续跑与资源监控。

用法（项目根目录）：
    .venv/Scripts/python.exe -u scripts/run_all.py [实验名 ...] [--smoke] [--force]
产物（每个实验）：
    runs/<name>/attempts/<时间戳>/    （--smoke 时在 smoke/runs 下，与正式产物隔离）
        train_config.yaml  run.log  eval.log  resources.csv  stages.json
        mlruns/  TRAIN_DONE.json  DONE  eval_summary.json
断点续跑：
    DONE 且指纹一致 → 跳过；TRAIN_DONE 有效且指纹一致 → 只重做评估；否则新建 attempt。
    --force 强制新建 attempt。
"""
import csv
import ctypes
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import psutil
import yaml

PROJ = Path(__file__).resolve().parents[1]
SCRIPTS = PROJ / "scripts"
DATA = PROJ / "data" / "qlib_bin"
QRUN = PROJ / ".venv" / "Scripts" / "qrun.exe"
PY = PROJ / ".venv" / "Scripts" / "python.exe"
REDIS_EXE = shutil.which("redis-server")
REDIS_DIR = PROJ / ".redis"

ORDER = [
    "ridge_alpha158", "lightgbm_alpha158", "gru_alpha158", "tcn_alpha158", "transformer_alpha158",
    "ridge_alpha360", "lightgbm_alpha360", "gru_alpha360", "tcn_alpha360", "transformer_alpha360",
]

STAGE_TOKENS = ["Recorder", "Load database", "fit", "prepare", "training", "Epoch",
                "predict", "Signal", "backtest", "Portfolio"]


# ---------------------------------------------------------------- 基础设施

class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def sys_mem():
    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    gb = 2 ** 30
    return {
        "commit_used_gb": round((m.ullTotalPageFile - m.ullAvailPageFile) / gb, 2),
        "commit_limit_gb": round(m.ullTotalPageFile / gb, 2),
        "avail_ram_gb": round(m.ullAvailPhys / gb, 2),
    }


def redis_ping(timeout=1.0) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", 6379), timeout=timeout) as s:
            s.sendall(b"PING\r\n")
            return s.recv(16).startswith(b"+PONG")
    except OSError:
        return False


def ensure_redis():
    """本地 Redis：qlib 磁盘缓存的前置依赖。使用专用空目录与无持久化配置，避免残留锁。"""
    if redis_ping():
        return
    if REDIS_EXE is None:
        print("[warn] Redis 可执行文件不存在，qlib 磁盘缓存将被禁用", flush=True)
        return
    REDIS_DIR.mkdir(parents=True, exist_ok=True)
    conf = REDIS_DIR / "qlib_redis.conf"
    conf.write_text(
        "port 6379\nbind 127.0.0.1\nsave \"\"\nappendonly no\n"
        f'dir "{REDIS_DIR.as_posix()}"\n', encoding="utf-8")
    subprocess.Popen([str(REDIS_EXE), str(conf)],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     creationflags=subprocess.DETACHED_PROCESS)
    for _ in range(30):
        if redis_ping():
            print("[redis] 本地缓存服务已启动", flush=True)
            return
        time.sleep(0.5)
    print("[warn] Redis 未就绪，qlib 磁盘缓存将被禁用（速度会变慢）", flush=True)


def atomic_write_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def pkg_versions() -> dict:
    import importlib.metadata as md
    out = {}
    for p in ("pyqlib", "mlflow", "pandas", "numpy", "scikit-learn", "scipy",
              "lightgbm", "torch", "tables", "psutil"):
        try:
            out[p] = md.version(p)
        except Exception:
            out[p] = "n/a"
    return out


def fingerprint(cfg_path: Path) -> dict:
    h = hashlib.sha256()
    h.update(cfg_path.read_bytes())
    for f in ("make_configs.py", "run_all.py", "evaluate.py", "ridge_lsqr.py"):
        h.update((SCRIPTS / f).read_bytes())
    cal = (DATA / "calendars/day.txt").read_bytes()
    h.update(cal[:2048] + cal[-2048:])
    h.update((DATA / "instruments/csi300.txt").read_bytes())
    return {"sha256": h.hexdigest(), "versions": pkg_versions()}


# ---------------------------------------------------------------- 资源与阶段监控

class Sampler(threading.Thread):
    """每 2 秒采样系统提交内存、本项目进程内存与 GPU 显存；同时解析 run.log 的阶段时间点。"""

    def __init__(self, watch_log: Path, csv_path: Path, stages_path: Path):
        super().__init__(daemon=True)
        self.watch_log = watch_log
        self.csv_path = csv_path
        self.stages_path = stages_path
        self.stop_event = threading.Event()
        self.offset = 0
        self.stages = {}
        self.venv_prefix = str(PROJ / ".venv").lower()

    def _project_mem(self):
        rss = private = 0.0
        procs = 0
        for p in psutil.process_iter(["name", "exe"]):
            try:
                exe = (p.info["exe"] or "").lower()
                if p.info["name"] in ("python.exe", "qrun.exe") and exe.startswith(self.venv_prefix):
                    mi = p.memory_info()
                    rss += mi.rss
                    private += getattr(mi, "private", 0)
                    procs += 1
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return {"proc_rss_gb": round(rss / 2 ** 30, 2),
                "proc_private_gb": round(private / 2 ** 30, 2), "proc_count": procs}

    def _gpu_mb(self):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5)
            return out.stdout.strip().splitlines()[0].strip()
        except Exception:
            return ""

    def _scan_stages(self):
        try:
            with open(self.watch_log, "r", encoding="utf-8", errors="ignore") as f:
                f.seek(self.offset)
                for line in f:
                    for tok in STAGE_TOKENS:
                        if tok in line and tok not in self.stages:
                            self.stages[tok] = datetime.now().isoformat(timespec="seconds")
                self.offset = f.tell()
        except OSError:
            pass

    def run(self):
        tick = 0
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["time", "commit_used_gb", "commit_limit_gb", "avail_ram_gb",
                        "proc_rss_gb", "proc_private_gb", "proc_count", "gpu_used_mb"])
            while not self.stop_event.is_set():
                row = [datetime.now().isoformat(timespec="seconds")]
                try:
                    sm = sys_mem()
                    pm = self._project_mem()
                    gpu = self._gpu_mb() if tick % 5 == 0 else ""
                    row += [sm["commit_used_gb"], sm["commit_limit_gb"], sm["avail_ram_gb"],
                            pm["proc_rss_gb"], pm["proc_private_gb"], pm["proc_count"], gpu]
                except Exception:
                    row += ["", "", "", "", "", "", ""]
                w.writerow(row)
                f.flush()
                self._scan_stages()
                tick += 1
                self.stop_event.wait(2)
        self._scan_stages()
        atomic_write_json(self.stages_path, self.stages)


def make_env() -> dict:
    """qrun / evaluate 子进程的统一环境变量（mlflow 文件后端放行、BLAS 限线程、自定义模型导入）。"""
    env = os.environ.copy()
    env["MLFLOW_ALLOW_FILE_STORE"] = "true"
    env["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    env["NUMEXPR_MAX_THREADS"] = "4"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "4"
    env["PYTHONPATH"] = str(SCRIPTS) + os.pathsep + env.get("PYTHONPATH", "")
    return env


def venv_pids() -> set:
    prefix = str(PROJ / ".venv").lower()
    pids = set()
    for p in psutil.process_iter(["name", "exe"]):
        try:
            exe = (p.info["exe"] or "").lower()
            if p.info["name"] in ("python.exe", "qrun.exe") and exe.startswith(prefix):
                pids.add(p.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return pids


def wait_descendants(baseline: set, stage: str, timeout: float = 120.0):
    """等待本阶段新产生的 venv 进程退出（baseline 为阶段开始前的快照，避免误等历史残留）。"""
    t0 = time.time()
    left = set()
    while time.time() - t0 < timeout:
        left = venv_pids() - baseline - {os.getpid()}
        if not left:
            return
        time.sleep(1.0)
    print(f"[warn] {stage}: 等待残留子进程超时（pid={sorted(left)}）", flush=True)


def run_process(cmd, cwd: Path, log_path: Path, attempt: Path, stage: str):
    baseline = venv_pids()
    sampler = Sampler(log_path, attempt / f"resources_{stage}.csv", attempt / f"stages_{stage}.json")
    sampler.start()
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as f:
        rc = subprocess.call([str(c) for c in cmd], cwd=str(cwd), stdout=f,
                             stderr=subprocess.STDOUT, env=make_env())
    dt = time.time() - t0
    sampler.stop_event.set()
    sampler.join(timeout=10)
    wait_descendants(baseline, stage)
    return rc, dt


# ---------------------------------------------------------------- recorder 发现与校验

def find_recorder(attempt: Path):
    mlruns = attempt / "mlruns"
    best = None
    for exp in mlruns.iterdir():
        if not exp.is_dir() or exp.name == ".trash":
            continue
        for run in exp.iterdir():
            if not run.is_dir():
                continue
            mtime = run.stat().st_mtime
            if best is None or mtime > best[0]:
                best = (mtime, exp.name, run.name, run)
    if best is None:
        raise RuntimeError(f"未在 {mlruns} 下找到任何 recorder")
    return best[1], best[2], best[3]


def validate_artifacts(run_dir: Path) -> dict:
    import pickle
    import pandas as pd
    art_dir = run_dir / "artifacts"
    info = {}
    for name in ("pred.pkl", "label.pkl", "params.pkl"):
        p = art_dir / name
        if not p.exists() or p.stat().st_size == 0:
            raise RuntimeError(f"训练产物缺失或为空: {p}")
        if name != "params.pkl":
            with open(p, "rb") as f:
                obj = pickle.load(f)
            if isinstance(obj, pd.DataFrame):
                if obj.empty:
                    raise RuntimeError(f"训练产物为空表: {p}")
                info[name] = {"rows": int(len(obj)), "cols": list(map(str, obj.columns))}
            elif isinstance(obj, pd.Series):
                if obj.empty:
                    raise RuntimeError(f"训练产物为空序列: {p}")
                info[name] = {"rows": int(len(obj))}
            else:
                info[name] = {"type": type(obj).__name__}
    pred = pickle.load(open(art_dir / "pred.pkl", "rb"))
    idx = pred.index
    if getattr(idx, "duplicated", None) and idx.duplicated().sum() > 0:
        raise RuntimeError("预测索引存在重复 (datetime, instrument)")
    return info


# ---------------------------------------------------------------- 单实验流水线

def attempt_state(attempt: Path, fp: dict):
    d = load_json(attempt / "DONE")
    if d and d.get("fingerprint", {}).get("sha256") == fp["sha256"]:
        return "done"
    td = load_json(attempt / "TRAIN_DONE.json")
    if td and td.get("fingerprint", {}).get("sha256") == fp["sha256"]:
        return "train_done"
    return "new"


def run_experiment(name: str, cfg_path: Path, runs_root: Path, force: bool) -> bool:
    att_root = runs_root / name / "attempts"
    att_root.mkdir(parents=True, exist_ok=True)
    fp = fingerprint(cfg_path)

    attempt, state = None, "new"
    attempts = sorted(p for p in att_root.iterdir() if p.is_dir())
    if attempts and not force:
        latest = attempts[-1]
        st = attempt_state(latest, fp)
        if st == "done":
            print(f"[done] {name}: 已完成，跳过（--force 可重跑）", flush=True)
            return True
        if st == "train_done":
            attempt, state = latest, "train_done"

    if attempt is None:
        attempt = att_root / datetime.now().strftime("%Y%m%d_%H%M%S")
        attempt.mkdir()
        train_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        qlib_init = train_cfg["qlib_init"]
        qlib_init["provider_uri"] = str((PROJ / qlib_init["provider_uri"]).resolve())
        (attempt / "train_config.yaml").write_text(
            yaml.safe_dump(train_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        state = "new"

    print(f"[{name}] attempt={attempt.name} state={state}", flush=True)

    if state == "new":
        rc, dt = run_process([QRUN, attempt / "train_config.yaml"], attempt,
                             attempt / "run.log", attempt, "train")
        if rc != 0:
            atomic_write_json(attempt / "TRAIN_FAILED.json",
                              {"rc": rc, "seconds": round(dt, 1), "fingerprint": fp})
            print(f"[FAIL] {name}: 训练阶段失败 rc={rc} {dt/60:.1f}min", flush=True)
            return False
        exp_id, run_id, run_dir = find_recorder(attempt)
        artifacts = validate_artifacts(run_dir)
        atomic_write_json(attempt / "TRAIN_DONE.json", {
            "status": "ok", "experiment_id": exp_id, "recorder_id": run_id,
            "tracking_uri": "file:" + str((attempt / "mlruns").resolve()),
            "fingerprint": fp, "artifacts": artifacts, "train_seconds": round(dt, 1),
        })
        print(f"[train] {name}: 训练完成 {dt/60:.1f}min recorder={run_id}", flush=True)

    td = load_json(attempt / "TRAIN_DONE.json")
    rc, dt = run_process(
        [PY, SCRIPTS / "evaluate.py", "--name", name, "--attempt", attempt,
         "--config", cfg_path, "--recorder-id", td["recorder_id"]],
        attempt, attempt / "eval.log", attempt, "eval")
    if rc != 0:
        atomic_write_json(attempt / "EVAL_FAILED.json",
                          {"rc": rc, "seconds": round(dt, 1), "fingerprint": fp})
        print(f"[FAIL] {name}: 评估阶段失败 rc={rc} {dt/60:.1f}min", flush=True)
        return False

    summary = load_json(attempt / "eval_summary.json") or {}
    atomic_write_json(attempt / "DONE", {
        "status": "ok", "fingerprint": fp, "eval_seconds": round(dt, 1),
        "headline": summary.get("headline", {}),
    })
    print(f"[ok] {name}: 全流程完成（评估 {dt/60:.1f}min）", flush=True)
    return True


# ---------------------------------------------------------------- 入口

def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    force = "--force" in sys.argv[1:]
    smoke = "--smoke" in sys.argv[1:]
    names = args or ORDER

    cfg_dir = (PROJ / "smoke" / "configs") if smoke else (PROJ / "configs")
    runs_root = (PROJ / "smoke" / "runs") if smoke else (PROJ / "runs")
    runs_root.mkdir(parents=True, exist_ok=True)

    lock = runs_root / ".pipeline.lock"
    if lock.exists():
        try:
            pid = int(lock.read_text().strip())
            if pid != os.getpid() and psutil.pid_exists(pid):
                print(f"[abort] 另一个运行器（pid={pid}）正在使用同一产物目录", flush=True)
                sys.exit(2)
        except ValueError:
            pass
        lock.unlink()
    lock.write_text(str(os.getpid()), encoding="utf-8")

    env_backup = None
    try:
        ensure_redis()
        failed = []
        for name in names:
            cfg = cfg_dir / f"{name}.yaml"
            if not cfg.exists():
                print(f"[skip] {name}: 配置不存在（{cfg}）", flush=True)
                failed.append(name)
                continue
            ok = run_experiment(name, cfg, runs_root, force)
            if not ok:
                failed.append(name)
        if failed:
            print("失败/跳过:", ", ".join(failed), flush=True)
            sys.exit(1)
        print("全部完成", flush=True)
    finally:
        try:
            lock.unlink()
        except OSError:
            pass


if __name__ == "__main__":
    main()
