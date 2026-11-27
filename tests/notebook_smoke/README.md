# End-to-end smoke test for notebook 01 (Mosquito Alert)

Runs every notebook cell on a 48-image synthetic dataset with real Ultralytics training on CPU. It is not part of
`pytest` because it needs `ultralytics` installed (use a separate virtual environment) and downloads `yolov8n.pt`.

```bash
python -m venv .venv-smoke --system-site-packages
.venv-smoke/Scripts/pip install numpy==2.4.6
.venv-smoke/Scripts/pip install --no-deps ultralytics==8.4.210 ultralytics-thop ultralytics-platform nvidia-ml-py
.venv-smoke/Scripts/python tests/notebook_smoke/harness.py . <empty-run-folder>
```
Options: `--keep` (re-run in the same folder), `--interrupt` (simulate a disconnect), `--no-gpu`,
`YOLO_EPOCHS=12 YOLO_PATIENCE=1` (early stopping). Success = `EXIT 0`; the log is `<run-folder>/run.log`.
The numbers it produces come from synthetic images and mean nothing scientifically.
