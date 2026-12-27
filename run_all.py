#!/usr/bin/env python3
"""One-command clean run: official raw CSVs -> private panels -> public aggregate evidence."""
import argparse, datetime, importlib.metadata, json, os, platform, shutil, subprocess, sys, time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True, help="Private directory containing official click/like/comment/gift/user CSVs")
    ap.add_argument("--work-dir", required=True, help="Private writable directory for user-level panels and logs; never commit it")
    ap.add_argument("--skip-build", action="store_true", help="Reuse existing private panels, explicitly not a raw-event clean run")
    args = ap.parse_args(); repo = Path(__file__).resolve().parent; work = Path(args.work_dir).resolve(); work.mkdir(parents=True, exist_ok=True)
    logs = work / "logs"; logs.mkdir(exist_ok=True)
    raw = Path(args.raw_dir).resolve()
    if not args.skip_build:
        missing = [f"{name}.csv" for name in ["click", "like", "comment", "gift", "user"] if not (raw / f"{name}.csv").is_file()]
        if missing:
            raise SystemExit(f"Missing official raw CSV inputs in {raw}: {', '.join(missing)}")
    # Prevent stale aggregate files from being mistaken for products of this run.
    outputs = repo / "outputs"
    if outputs.exists():
        # Keep the directory inode stable on network-backed filesystems. Removing
        # and immediately recreating it can make a child process see a stale path.
        for child in outputs.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    else:
        outputs.mkdir(parents=True)
    env = os.environ.copy(); env["PYTHONHASHSEED"] = "0"
    start = time.time(); records = []
    def run(name, command):
        t = time.time(); print("RUN", name, flush=True)
        with open(logs / f"{name}.log", "w", encoding="utf-8") as log:
            cp = subprocess.run(command, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, text=True)
        # Flush filesystem buffers before the next process consumes stage outputs.
        # This is harmless on local disks and prevents stale visibility on FUSE.
        subprocess.run(["sync"], check=False)
        rec = {"stage": name, "exit_code": cp.returncode, "seconds": round(time.time()-t, 3), "log": str(logs / f"{name}.log")}
        records.append(rec); print(json.dumps(rec), flush=True)
        return cp.returncode
    build_failed = False
    if not args.skip_build:
        build_failed |= bool(run("build_equal7d", [sys.executable, "scripts/build_equal7d.py", "--raw-dir", args.raw_dir, "--out-dir", str(work/"02_EQUAL_LENGTH_PANEL/PANELS")]))
        build_failed |= bool(run("build_historical", [sys.executable, "scripts/build_historical.py", "--raw-dir", args.raw_dir, "--out-dir", str(work/"01_HISTORICAL_PANEL/HISTORICAL_MAIN")]))
    if not build_failed:
        run("recompute_bootstrap", [sys.executable, "scripts/recompute.py", str(work)])
        run("extended_analysis", [sys.executable, "scripts/extended_analysis.py", "--panels-root", str(work), "--expected", str(repo/"expected/panel_certification.json"), "--out", str(repo/"outputs")])
        run("models_67", [sys.executable, "scripts/models_67.py", "--panels-root", str(work), "--out", str(repo/"outputs")])
        run("recovery_tables_v65", [sys.executable, "scripts/recovery_tables_v65.py", "--panels-root", str(work), "--out", str(repo/"outputs")])
        run("export_tables", [sys.executable, "scripts/export_tables.py", "--outputs", str(repo/"outputs")])
        run("export_figures", [sys.executable, "scripts/export_figures.py", "--outputs", str(repo/"outputs"), "--expected", str(repo/"expected")])
        run("validate", [sys.executable, "scripts/validate.py", "--outputs", str(repo/"outputs"), "--expected", str(repo/"expected")])
    packages = {name: importlib.metadata.version(name) for name in ["numpy", "pandas", "statsmodels", "matplotlib"]}
    report = {"started_unix": start, "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "runtime_seconds": round(time.time()-start, 3), "raw_event_clean_run": not args.skip_build,
              "raw_dir": str(raw), "work_dir": str(work), "python": sys.version, "platform": platform.platform(),
              "package_versions": packages, "build_failed": build_failed, "stages": records,
              "failed_stages": [r["stage"] for r in records if r["exit_code"] != 0]}
    (work / "clean_run_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["failed_stages"]: raise SystemExit(2)

if __name__ == "__main__": main()
