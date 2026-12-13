"""
Task 3: Fine-tune a pretrained YOLO model on your elephant / dog / cat dataset.

Usage:
    python scripts/train.py "C:\\my_projcet\\first_vision\\yolo_dataset_v2\\data.yaml"

The script prints the exact folder where results and weights (best.pt) are saved.
"""
import sys
from pathlib import Path

from ultralytics import YOLO


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return
    data_yaml = Path(sys.argv[1])
    if not data_yaml.exists():
        print("data.yaml not found:", data_yaml)
        return

    # Start from a small model that already knows general objects (pretrained on COCO).
    # We only teach it our 3 animals, so we do NOT train from scratch.
    model = YOLO("yolo11n.pt")

    model.train(
        data=str(data_yaml),
        epochs=100,      # how many times the model studies the whole training set
        imgsz=640,       # images are resized to 640 x 640
        batch=8,         # images processed at once (lower this if you run out of memory)
        patience=30,     # stop early if validation stops improving for 30 epochs
        workers=0,       # 0 is safest on Windows
        project="runs/first_vision",
        name="train",
        exist_ok=True,   # re-running overwrites runs/first_vision/train only
    )

    # Test the best model on the TEST images (the model never trained on these).
    # Ultralytics decides the real save folder, so we ask it instead of guessing the path.
    best_path = model.trainer.best
    print("\nBest weights saved at:", best_path)
    best = YOLO(str(best_path))
    metrics = best.val(data=str(data_yaml), split="test", project=str(Path(best_path).parent.parent.parent), name="test", exist_ok=True)

    print("\n===== TEST RESULTS (only 12 test images, so treat as rough) =====")
    print(f"Precision: {metrics.box.mp:.2f}")
    print(f"Recall:    {metrics.box.mr:.2f}")
    print(f"mAP50:     {metrics.box.map50:.2f}")
    print(f"mAP50-95:  {metrics.box.map:.2f}")
    for i, name in metrics.names.items():
        print(f"  {name}: mAP50 = {metrics.box.ap50[i]:.2f}" if i < len(metrics.box.ap50) else "")


if __name__ == "__main__":
    main()
