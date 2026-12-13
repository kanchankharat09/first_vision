"""
Task 4: Detect elephant / dog / cat in a new image (or every image in a folder).

Usage:
    python scripts/detect_image.py "<best.pt>" "<image file or folder>"

Example:
    python scripts/detect_image.py "C:\\my_projcet\\first_vision\\models\\best.pt" "C:\\test_images\\cat1.jpg"

The picture with boxes, names and confidence scores is saved in the folder: detections/
"""
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp"}
MIN_CONFIDENCE = 0.25  # ignore detections the model is less than 25% sure about


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return
    weights, source = Path(sys.argv[1]), Path(sys.argv[2])
    if not weights.exists() or not source.exists():
        print("Weights or image not found:", weights, source)
        return

    if source.is_dir():
        images = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_TYPES)
    else:
        images = [source]
    if not images:
        print("No images found in", source)
        return

    model = YOLO(str(weights))
    out_folder = Path("detections")
    out_folder.mkdir(exist_ok=True)

    for image_path in images:
        result = model.predict(str(image_path), conf=MIN_CONFIDENCE, verbose=False)[0]

        print(f"\n{image_path.name}")
        if len(result.boxes) == 0:
            print("  no elephant, dog or cat found")
        for box in result.boxes:
            name = model.names[int(box.cls[0])]
            confidence = float(box.conf[0])
            print(f"  {name}: {confidence:.0%} sure")

        # result.plot() draws boxes, names and confidence on the picture
        picture = result.plot()
        save_path = out_folder / (image_path.stem + "_detected.jpg")
        cv2.imwrite(str(save_path), picture)
        print("  saved:", save_path.resolve())

        # show the picture in a window (press any key to continue)
        cv2.imshow("First Vision - press any key", picture)
        cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
