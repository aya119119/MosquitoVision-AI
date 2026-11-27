"""Offline structural checks for the Colab-only Mosquito Alert workflow."""
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "01_dataset_audit_mosquito_alert.ipynb"


def _source(cell):
    return "".join(cell.get("source", []))


def test_notebook_is_clean_colab_notebook_with_valid_python_cells():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))

    assert notebook["nbformat"] == 4
    assert notebook["metadata"]["colab"]["accelerator"] == "GPU"
    assert all(not cell.get("outputs") for cell in notebook["cells"] if cell["cell_type"] == "code")
    assert len({cell["id"] for cell in notebook["cells"]}) == len(notebook["cells"])

    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "\n".join(
            line for line in _source(cell).splitlines()
            if not line.lstrip().startswith(("%", "!"))
        )
        compile(source, f"{NOTEBOOK.name}:cell-{index}", "exec")


def test_notebook_contains_required_audit_training_and_export_workflows():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    content = "\n".join(_source(cell) for cell in notebook["cells"])

    required = (
        "15063886",
        "CC BY-NC-SA 4.0",
        "CUDA_AVAILABLE",
        "download_with_resume",
        "EXPECTED_MD5",
        "annotations.csv",
        "Unexpected duplicate image rows",
        "without an explicit taxonomy mapping",
        "sharpness_laplacian_variance",
        "near_duplicate_groups",
        "overlap_mosqvision",
        "assert_no_group_leakage",
        "data.yaml",
        "last.pt",
        "detector.val",
        "NUMPY_VERSION_BEFORE_INSTALL",
        "--no-deps",
        "Disconnect and delete runtime",
        "per_image_test_error_analysis.csv",
        "RESULTS_REPORT.md",
        "LICENSE_AND_ATTRIBUTION.txt",
        "mosquito_alert_results",
        "files.download",
    )
    assert all(token in content for token in required)
    assert re.search(r"EXCLUDE_MOSQVISION_OVERLAP\s*=\s*True", content)
    assert re.search(r"RESUME_TRAINING\s*=\s*True", content)


def test_notebook_keeps_the_fixes_found_by_the_end_to_end_run():
    """Regressions found by running the notebook (tests/notebook_smoke): each one crashed or stalled a Colab run."""
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    content = "\n".join(_source(cell) for cell in notebook["cells"])

    assert re.search(r'ULTRALYTICS_VERSION\s*=\s*"8\.4\.', content)       # 8.3.x calls np.trapz (gone in NumPy 2.4)
    assert 'glob("*.jpg"):\n        preview.unlink()' in content              # val previews broke the final ZIP step
    assert "_predict_in_chunks" in content                                      # a whole list is one GPU batch
    assert "mosquitovision_training_finished.json" in content                   # finished runs cannot be resumed
    assert "LOCAL_TRAIN_DIR" in content                                         # do not train from Google Drive
    assert re.search(r"EXCLUDE_EMBEDDING_CANDIDATES\s*=\s*False", content)
