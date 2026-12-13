"""
Task 1: Inspect a LabelImg dataset. This script only READS. It never changes your files.

Usage:
    python scripts/check_dataset.py "C:/path/to/images" "C:/path/to/labels"
(The second folder is optional. Use it when labels are stored apart from images.)
"""
import sys
from pathlib import Path
import xml.etree.ElementTree as ET
from collections import Counter

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp"}


def main():
    if len(sys.argv) < 2:
        print('Usage: python scripts/check_dataset.py "<your dataset folder>"')
        return
    folder = Path(sys.argv[1])
    if not folder.exists():
        print("Folder not found:", folder)
        return

    # 1. Find images and annotation files (searches sub-folders too)
    images = [p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_TYPES]
    label_folder = Path(sys.argv[2]) if len(sys.argv) > 2 else folder
    xml_files = [p for p in label_folder.rglob("*.xml")]
    txt_files = [p for p in label_folder.rglob("*.txt") if p.name.lower() != "classes.txt"]
    classes_file = list(label_folder.rglob("classes.txt")) or list(folder.rglob("classes.txt"))

    print(f"Images found:          {len(images)}")
    print(f"Pascal VOC .xml files: {len(xml_files)}")
    print(f"YOLO .txt files:       {len(txt_files)}")
    print(f"classes.txt found:     {len(classes_file) > 0}")

    if xml_files and not txt_files:
        fmt = "xml"
        print("\nFormat: Pascal VOC XML (needs conversion to YOLO)")
    elif txt_files and not xml_files:
        fmt = "txt"
        print("\nFormat: YOLO TXT")
    elif xml_files and txt_files:
        fmt = "both"
        print("\nFormat: BOTH XML and TXT found - tell me which one is correct")
    else:
        print("\nNo annotation files found.")
        return

    # 2. Match each image with its annotation (same file name, different extension)
    ann_ext = ".xml" if fmt == "xml" else ".txt"
    problems = []
    class_count = Counter()
    boxes_per_image = []
    names_seen = set()

    for img in images:
        ann = label_folder / (img.stem + ann_ext)
        if not ann.exists():
            problems.append(f"MISSING annotation: {img.name}")
            continue

        if fmt == "xml":
            root = ET.parse(ann).getroot()
            w = int(root.findtext("size/width", "0"))
            h = int(root.findtext("size/height", "0"))
            objs = root.findall("object")
            if not objs:
                problems.append(f"EMPTY annotation (no boxes): {ann.name}")
            for o in objs:
                name = (o.findtext("name") or "").strip()
                names_seen.add(name)
                class_count[name] += 1
                b = o.find("bndbox")
                x1, y1 = float(b.findtext("xmin")), float(b.findtext("ymin"))
                x2, y2 = float(b.findtext("xmax")), float(b.findtext("ymax"))
                if x2 <= x1 or y2 <= y1:
                    problems.append(f"BAD box (zero/negative size): {ann.name}")
                if w and (x2 > w or y2 > h or x1 < 0 or y1 < 0):
                    problems.append(f"Box outside image: {ann.name}")
            boxes_per_image.append(len(objs))
        else:
            lines = [l.split() for l in ann.read_text().splitlines() if l.strip()]
            if not lines:
                problems.append(f"EMPTY annotation (no boxes): {ann.name}")
            for parts in lines:
                if len(parts) != 5:
                    problems.append(f"BAD line (needs 5 numbers): {ann.name}")
                    continue
                class_count[parts[0]] += 1
                names_seen.add(parts[0])
                nums = [float(x) for x in parts[1:]]
                if any(n < 0 or n > 1 for n in nums):
                    problems.append(f"Box values outside 0-1: {ann.name}")
            boxes_per_image.append(len(lines))

    # 3. Annotation files that have no image
    image_stems = {p.stem for p in images}
    for a in (xml_files if fmt == "xml" else txt_files):
        if a.stem not in image_stems:
            problems.append(f"Annotation has no image: {a.name}")

    # 4. Report
    print("\nClass names / ids and number of boxes:")
    for name, n in sorted(class_count.items()):
        print(f"  {name}: {n} boxes")
    if classes_file:
        print("classes.txt says:", classes_file[0].read_text().split())

    print(f"\nProblems found: {len(problems)}")
    for p in problems[:50]:
        print("  -", p)

    print("\nDataset size check:")
    for name, n in class_count.items():
        if n < 100:
            print(f"  WARNING: '{name}' has only {n} boxes. Aim for 100+ per animal (200+ is better).")
    if len(images) < 300:
        print(f"  WARNING: {len(images)} images is small. Training will work as a demo, but results may be unreliable.")


if __name__ == "__main__":
    main()
