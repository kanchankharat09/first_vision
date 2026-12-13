"""
Task 2: Build a clean YOLO dataset from your LabelImg images and labels.
Your original images and labels are only COPIED. Nothing is changed or deleted.

Usage:
    python scripts/prepare_dataset.py "<images folder>" "<labels folder>" "<NEW output folder>"

Example:
    python scripts/prepare_dataset.py "C:\\vision" "C:\\my_projcet\\first_vision\\labels" "C:\\my_projcet\\first_vision\\yolo_dataset"
"""
import hashlib
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp"}
SPLIT_SHARE = {"val": 0.15, "test": 0.15}  # the rest goes to train


def group_name(stem):
    """'cat - Copy' and 'cat (1)' are copies of 'cat'. They get the same group name."""
    name = re.sub(r"\s*-\s*Copy.*$", "", stem, flags=re.IGNORECASE)
    name = re.sub(r"\s*\(\d+\)$", "", name)
    return name.strip()


def file_hash(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def read_boxes(label_path, num_classes):
    """Return (list of class ids, problem text or None)."""
    ids = []
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            return None, "line does not have 5 numbers"
        cls = int(float(parts[0]))
        nums = [float(x) for x in parts[1:]]
        if cls < 0 or cls >= num_classes:
            return None, f"class id {cls} is not in classes.txt"
        if any(n < 0 or n > 1 for n in nums):
            return None, "box values outside 0-1"
        if nums[2] <= 0 or nums[3] <= 0:
            return None, "box has zero size"
        ids.append(cls)
    return ids, None


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        return
    image_root, label_root, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    if out.exists() and any(out.iterdir()):
        print("Output folder already has files. Choose a NEW folder so nothing is overwritten:", out)
        return

    classes_file = label_root / "classes.txt"
    if not classes_file.exists():
        print("classes.txt not found in", label_root)
        return
    names = classes_file.read_text().split()
    print("Classes:", dict(enumerate(names)))

    # 1. Collect usable (image, label) pairs
    seen_names, seen_hashes = set(), {}
    items = []  # each: dict(image, label, classes, group)
    skipped = []
    for img in sorted(p for p in image_root.rglob("*") if p.suffix.lower() in IMAGE_TYPES):
        if out in img.parents:
            continue
        label = label_root / (img.stem + ".txt")
        if not label.exists():
            skipped.append(f"no label file: {img}")
            continue
        h = file_hash(img)
        if h in seen_hashes:
            skipped.append(f"exact duplicate of {seen_hashes[h].name}: {img}")
            continue
        class_ids, problem = read_boxes(label, len(names))
        if problem:
            skipped.append(f"{problem}: {label.name}")
            continue
        if not class_ids:
            skipped.append(f"label file is empty: {label.name}")
            continue
        seen_hashes[h] = img
        items.append({"image": img, "label": label, "classes": class_ids, "group": group_name(img.stem)})

    print(f"Usable images: {len(items)}   Skipped: {len(skipped)}")
    for s in skipped:
        print("  skipped -", s)
    if not items:
        return

    # 2. Group copies together so they never land in different splits
    groups = defaultdict(list)
    for it in items:
        groups[it["group"]].append(it)
    group_list = list(groups.values())
    random.seed(42)
    random.shuffle(group_list)

    # 3. Fill test, then val. First make sure every animal appears, then fill up to the target size.
    assigned = {}
    remaining = list(group_list)
    for split in ("test", "val"):
        target = max(1, round(SPLIT_SHARE[split] * len(items)))
        chosen, count, have = [], 0, set()
        for g in list(remaining):
            g_classes = {c for it in g for c in it["classes"]}
            if g_classes - have:
                chosen.append(g); have |= g_classes
                count += len(g)
        # that loop may over-pick on small data, so trim back to the target when classes stay covered
        for g in list(chosen):
            if count <= target:
                break
            others = {c for o in chosen if o is not g for it in o for c in it["classes"]}
            g_classes = {c for it in g for c in it["classes"]}
            if g_classes <= others:
                chosen.remove(g); count -= len(g)
        for g in chosen:
            remaining.remove(g)
            assigned[id(g)] = split
        for g in list(remaining):
            if count >= target:
                break
            remaining.remove(g)
            assigned[id(g)] = split
            count += len(g)
    for g in remaining:
        assigned[id(g)] = "train"

    # 4. Copy files
    for split in ("train", "val", "test"):
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        (out / split / "labels").mkdir(parents=True, exist_ok=True)
    used_names = set()
    stats = {s: {"images": 0, "boxes": Counter()} for s in ("train", "val", "test")}
    for g in group_list:
        split = assigned[id(g)]
        for it in g:
            safe = re.sub(r"[^A-Za-z0-9_-]", "_", it["image"].stem)
            new, n = safe, 1
            while new in used_names:
                n += 1
                new = f"{safe}_{n}"
            used_names.add(new)
            shutil.copy(it["image"], out / split / "images" / (new + it["image"].suffix.lower()))
            shutil.copy(it["label"], out / split / "labels" / (new + ".txt"))
            stats[split]["images"] += 1
            stats[split]["boxes"].update(it["classes"])

    # 5. data.yaml
    lines = [f"path: {out.resolve().as_posix()}", "train: train/images", "val: val/images", "test: test/images", "", "names:"]
    lines += [f"  {i}: {n}" for i, n in enumerate(names)]
    (out / "data.yaml").write_text("\n".join(lines) + "\n")

    # 6. Summary
    print("\nSplit summary (boxes per animal):")
    for split in ("train", "val", "test"):
        boxes = ", ".join(f"{names[i]}={stats[split]['boxes'][i]}" for i in range(len(names)))
        print(f"  {split:5s} images={stats[split]['images']:3d}   {boxes}")
        for i, n in enumerate(names):
            if stats[split]["boxes"][i] == 0:
                print(f"    WARNING: no '{n}' in {split}")
    print("\nSaved:", out.resolve())
    print("data.yaml:", (out / "data.yaml").resolve())


if __name__ == "__main__":
    main()
