"""
Score a trained model on the TEST images (images it never trained on).

Usage:
    python scripts/evaluate.py "<path to best.pt>" "<path to data.yaml>"
"""
import sys
from pathlib import Path

from ultralytics import YOLO


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return
    weights, data_yaml = Path(sys.argv[1]), Path(sys.argv[2])
    for p in (weights, data_yaml):
        if not p.exists():
            print("File not found:", p)
            return

    model = YOLO(str(weights))
    metrics = model.val(data=str(data_yaml), split="test")

    print("\n===== TEST RESULTS (small test set, treat as rough) =====")
    print(f"Precision: {metrics.box.mp:.2f}")
    print(f"Recall:    {metrics.box.mr:.2f}")
    print(f"mAP50:     {metrics.box.map50:.2f}")
    print(f"mAP50-95:  {metrics.box.map:.2f}")
    for i, class_id in enumerate(metrics.box.ap_class_index):
        print(f"  {metrics.names[class_id]}: mAP50 = {metrics.box.ap50[i]:.2f}")


if __name__ == "__main__":
    main()
