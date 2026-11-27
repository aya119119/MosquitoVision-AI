"""Run all notebook cells on the synthetic fixture with REAL Ultralytics training on CPU.
Only the harness rewrites environment-specific lines (pip install, GPU requirement, tiny training budget).
usage: python harness.py <repo> <run_dir> [--keep] [KEY=VALUE overrides of config lines]"""
import json, os, re, shutil, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
repo, run = Path(sys.argv[1]), Path(sys.argv[2])
keep = "--keep" in sys.argv
over = dict(a.split("=", 1) for a in sys.argv[3:] if "=" in a)
if not keep and run.exists(): shutil.rmtree(run)
fx = run / "fixture"
if not fx.exists():
    (run / "content").mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(HERE / "make_fixture.py"), str(fx)], check=True)
    rec = json.loads((fx / "zenodo_record.json").read_text()); rec["id"] = 15063886; rec["doi"] = "10.5281/zenodo.15063886"
    (fx / "zenodo_record.json").write_text(json.dumps(rec))
    shutil.copyfile(fx / "fixture_zip" / "mosquito_dataset_ai_v1.zip", run / "content" / "mosquito_dataset_ai_v1.zip")
script = run / "nb.py"
subprocess.run([sys.executable, str(repo / "notebooks" / "_build_01_mosquito_alert.py"), str(script)], check=True)
s = script.read_text(encoding="utf-8")
s, n = re.subn(r'subprocess\.check_call\(\[\s*sys\.executable, "-m", "pip".*?\]\)', "pass  # harness: pip skipped", s, flags=re.S); assert n >= 1
cfg = {"YOLO_DEVICE": '"cpu"', "YOLO_EPOCHS": "2", "YOLO_IMGSZ": "64", "YOLO_BATCH": "4", "YOLO_WORKERS": "0", **over}
for k, v in cfg.items():
    s, n = re.subn(rf'^{k}\s*=.*$', f'{k} = {v}', s, count=1, flags=re.M); assert n == 1, k
reps = [("torch.cuda.get_device_name(0)}.", "'CPU (harness)'}.")]
if "--no-gpu" not in sys.argv:
    reps.append(("elif not CUDA_AVAILABLE:", "elif False:"))
if "--interrupt" in sys.argv:
    anchor = "        model = YOLO(YOLO_MODEL)" + chr(10)
    inject = ["        def _boom(trainer):",
              "            if trainer.epoch >= 1: raise KeyboardInterrupt('simulated Colab disconnect')",
              "        model.add_callback('on_train_epoch_start', _boom)"]
    reps.append((anchor, anchor + chr(10).join(inject) + chr(10)))
for a, b in reps:
    assert a in s, a; s = s.replace(a, b)
script.write_text(s, encoding="utf-8")
env = {**os.environ, "MV_DRIVE_ROOT": str(fx / "drive" / "MyDrive" / "MosquitoVision"), "MA_LOCAL_ROOT": str(run / "content"),
       "MA_ZENODO_API": str(fx / "zenodo_record.json"), "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8",
       "YOLO_CONFIG_DIR": str(run.parent / "yolo_cfg")}
p = subprocess.run([sys.executable, str(script)], cwd=run, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
(run / "run.log").write_text(p.stdout + "\n--- stderr ---\n" + p.stderr, encoding="utf-8")
print("EXIT", p.returncode)
if p.returncode: print(p.stderr[-2500:])
