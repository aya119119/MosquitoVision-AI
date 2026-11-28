"""Run all cells of notebook 02 on the synthetic fixture, on CPU, with tiny settings and random initial weights.

usage: python tests/notebook_smoke/harness_02.py <repo> <run_dir> [--keep] [--interrupt]
Only this harness rewrites environment-specific config lines. The numbers produced are meaningless (synthetic data).
"""
import json, os, re, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
repo, run = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
if "--keep" not in sys.argv and run.exists():
    shutil.rmtree(run)
fx = run / "fixture"
if not fx.exists():
    (run / "content").mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(HERE / "make_fixture.py"), str(fx)], check=True)
    rec = json.loads((fx / "zenodo_record.json").read_text())
    rec["id"] = 15063886
    (fx / "zenodo_record.json").write_text(json.dumps(rec))
    shutil.copyfile(fx / "fixture_zip" / "mosquito_dataset_ai_v1.zip", run / "content" / "mosquito_dataset_ai_v1.zip")
script = run / "nb.py"
subprocess.run([sys.executable, str(repo / "notebooks" / "_build_02_classifier.py"), str(script)], check=True)
s = script.read_text(encoding="utf-8")
config = {"EPOCHS": "2", "BATCH": os.environ.get("MV_SMOKE_BATCH", "8"), "NUM_WORKERS": "0", "REQUIRE_GPU": "False",
          "SEEDS": "[0]", "DEDUP_TOP_K": "5", "ALLOW_FULL_DOWNLOAD": "True"}
for key, value in config.items():
    s, n = re.subn(rf"^{key}\s*=.*$", f"{key} = {value}", s, count=1, flags=re.M)
    assert n == 1, key
if "--interrupt" in sys.argv:      # stop in the middle of the first training run, like a Colab disconnect
    anchor = "    for epoch in range(start, EPOCHS):" + chr(10)
    assert anchor in s
    s = s.replace(anchor, anchor + "        if epoch == 1: raise KeyboardInterrupt('simulated disconnect')" + chr(10))
script.write_text(s, encoding="utf-8")
# The synthetic fixture is too small for every genus to appear in every split: give each genus extra images.
from PIL import Image, ImageDraw
import numpy as np
mv = fx / "drive" / "MyDrive" / "MosquitoVision" / "data" / "extracted" / "Mosquito_dataset"
for gi, genus in enumerate(["AEDES", "ANOPHELES", "CULEX"]):
    for k in range(12):
        rng = np.random.default_rng(500 + 100 * gi + k)
        im = Image.fromarray(rng.integers(150, 215, (224, 224, 3), dtype=np.uint8))
        d = ImageDraw.Draw(im)
        for _ in range(12):
            x, y = (int(v) for v in rng.integers(30, 190, 2))
            d.line([112, 112, x, y], fill=(30 + 60 * gi, 20, 15), width=2)
        im.save(mv / genus / f"extra_{k}.jpg", quality=92)
env = {**os.environ, "MV_DRIVE_ROOT": str(fx / "drive" / "MyDrive" / "MosquitoVision"),
       "MA_LOCAL_ROOT": str(run / "content"), "MA_ZENODO_API": str(fx / "zenodo_record.json"),
       "MV_PRETRAINED": "0", "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"}
p = subprocess.run([sys.executable, str(script)], cwd=run, env=env, capture_output=True, text=True, encoding="utf-8",
                   errors="replace")
(run / "run.log").write_text(p.stdout + "\n--- stderr ---\n" + p.stderr, encoding="utf-8")
print("EXIT", p.returncode)
if p.returncode:
    print(p.stderr[-3000:])
