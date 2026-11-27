# ===== Run in Colab after Phase 5 (needs: ckpt, best_model, CONF_THRESHOLD, test_acc, recalls, ...) =====
import json
from google.colab import files

def _tuple_to_list(d):
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()}

card = {
    "model_name": ckpt["name"],
    "version": "v1",
    "classes": CLASS_NAMES,
    "img_size": IMG_SIZE,
    "input": "RGB, resize 128x128 (Lanczos), divide by 255, no mean/std normalisation",
    "architecture": _tuple_to_list(ckpt["model_kwargs"]),
    "parameters": int(count_params(best_model)),
    "confidence_threshold": float(CONF_THRESHOLD),
    "threshold_selected_on": "validation set",
    "test_accuracy": float(test_acc),
    "per_class_recall": {k: float(v) for k, v in recalls.items()},
    "split_sizes": {"train": int(len(idx_train)), "val": int(len(idx_val)), "test": int(len(idx_test))},
    "limitations": ["genus-level only", "not pathogen detection",
                    "training data not Moroccan", "no field validation yet"],
}
path = PROJECT_DIR / "models" / "model_card.json"
path.write_text(json.dumps(card, indent=2))
print(json.dumps(card, indent=2))
files.download(str(path))
