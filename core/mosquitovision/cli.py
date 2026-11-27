import argparse
import json
import sys
from pathlib import Path

from .classification.v1_baseline import IMAGE_EXTENSIONS, MosquitoClassifier


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="mosquitovision",
        description="Identify mosquito genus (Aedes / Anopheles / Culex) from photos. Research prototype.")
    parser.add_argument("paths", nargs="+", help="image file(s) or folder(s)")
    parser.add_argument("--json", action="store_true", help="print results as JSON")
    parser.add_argument("--weights-dir", default=None, help="folder with inference_config.json + weights")
    parser.add_argument("--threshold", type=float, default=None, help="override the confidence threshold")
    parser.add_argument("--cpu", action="store_true", help="force CPU")
    args = parser.parse_args(argv)

    files = []
    for p in map(Path, args.paths):
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.suffix.lower() in IMAGE_EXTENSIONS)
        elif p.exists():
            files.append(p)
        else:
            print(f"warning: {p} not found", file=sys.stderr)
    if not files:
        sys.exit("No images found.")

    clf = MosquitoClassifier(weights_dir=args.weights_dir, device="cpu" if args.cpu else None,
                             threshold=args.threshold)
    results = clf.predict_batch([str(f) for f in files])
    for f, r in zip(files, results):
        r["file"] = str(f)

    if args.json:
        print(json.dumps(results, indent=2))
        return

    print(f"{'file':<40} {'prediction':<12} {'confidence':>10}  status")
    print("-" * 78)
    for r in results:
        status = "ok" if r["certain"] else "UNCERTAIN - expert verification recommended"
        print(f"{Path(r['file']).name[:39]:<40} {r['label']:<12} {r['confidence']:>9.1%}  {status}")
    print("\nNote: genus-level prediction only; not a pathogen test or a confirmed identification.")


if __name__ == "__main__":
    main()
