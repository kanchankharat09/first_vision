"""Check YOLO datasets and merge old + new images/labels into a NEW folder.

Safety rules:
- Your old folders and new folders are only READ. Files are COPIED, never moved or changed.
- The output folder must be new (or empty). Nothing in it is ever overwritten.
"""
import hashlib
import shutil
from pathlib import Path

from modules.config import IMAGE_TYPES


def read_classes(labels_folder):
    """Return the class names from classes.txt (one per line), or None if missing."""
    file = Path(labels_folder) / "classes.txt"
    if not file.exists():
        return None
    lines = file.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


def list_images(folder):
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_TYPES)


def check_label_file(label_path, class_count):
    """Return a problem text for a YOLO .txt file, or None if it is fine."""
    for number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            return f"line {number} does not have 5 numbers"
        try:
            class_id = int(float(parts[0]))
            values = [float(x) for x in parts[1:]]
        except ValueError:
            return f"line {number} has text where a number should be"
        if class_id < 0 or class_id >= class_count:
            return f"line {number}: class id {class_id} is not in classes.txt"
        if any(v < 0 or v > 1 for v in values):
            return f"line {number}: box values must be between 0 and 1"
        if values[2] <= 0 or values[3] <= 0:
            return f"line {number}: box has zero size"
    return None


def check_dataset(images_folder, labels_folder, title):
    """Check that every image has a valid label file. Returns (image_count, errors, warnings)."""
    errors, warnings = [], []
    images = list_images(images_folder)
    labels_folder = Path(labels_folder)

    if not Path(images_folder).exists():
        return 0, [f"{title}: images folder not found: {images_folder}"], warnings
    if not labels_folder.exists():
        return len(images), [f"{title}: labels folder not found: {labels_folder}"], warnings
    if not images:
        errors.append(f"{title}: no images found in {images_folder}")

    classes = read_classes(labels_folder)
    if classes is None:
        errors.append(f"{title}: classes.txt not found in {labels_folder}")
        classes = []

    stems = {}
    for image in images:
        if image.stem.lower() in stems:
            errors.append(f"{title}: {image.name} and {stems[image.stem.lower()]} share one label name")
        stems[image.stem.lower()] = image.name

        label = labels_folder / (image.stem + ".txt")
        if not label.exists():
            errors.append(f"{title}: MISSING label for {image.name}")
            continue
        if label.read_text(encoding="utf-8").strip() == "":
            warnings.append(f"{title}: {label.name} is empty (image has no objects)")
            continue
        if classes:
            problem = check_label_file(label, len(classes))
            if problem:
                errors.append(f"{title}: {label.name} - {problem}")

    for label in labels_folder.glob("*.txt"):
        if label.name.lower() != "classes.txt" and label.stem.lower() not in stems:
            warnings.append(f"{title}: {label.name} has no image with the same name")
    return len(images), errors, warnings


def _file_hash(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def _is_inside(inner, outer):
    inner, outer = Path(inner).resolve(), Path(outer).resolve()
    return inner == outer or outer in inner.parents


def check_everything(old_images, old_labels, new_images, new_labels):
    """Check both datasets and compare their classes.txt. Returns (errors, warnings, info)."""
    errors, warnings, info = [], [], []

    old_count, e, w = check_dataset(old_images, old_labels, "OLD")
    errors += e
    warnings += w
    new_count, e, w = check_dataset(new_images, new_labels, "NEW")
    errors += e
    warnings += w
    info.append(f"Old images: {old_count}")
    info.append(f"New images: {new_count}")

    old_classes = read_classes(old_labels) or []
    new_classes = read_classes(new_labels) or []
    if old_classes and new_classes and old_classes != new_classes:
        errors.append(
            "classes.txt is different in old and new labels. Class numbers would get mixed up. "
            f"Old: {old_classes}  New: {new_classes}. "
            "Copy the old classes.txt into new_labels before labelling."
        )
    info.append(f"Classes: {old_classes}")
    return errors, warnings, info


def merge_datasets(old_images, old_labels, new_images, new_labels, out_folder):
    """Copy old and new files into out_folder/images and out_folder/labels.

    Returns a dict with 'ok', 'messages' and counts. Stops without copying if any check fails.
    """
    out_folder = Path(out_folder)
    errors, warnings, info = check_everything(old_images, old_labels, new_images, new_labels)

    for source in [old_images, old_labels, new_images, new_labels]:
        if _is_inside(out_folder, source) or _is_inside(source, out_folder):
            errors.append("The output folder must be a separate folder, not inside (or around) your datasets.")
            break
    if out_folder.exists() and any(out_folder.iterdir()):
        errors.append(f"Output folder is not empty: {out_folder}. Choose a new folder so nothing is overwritten.")

    if errors:
        return {"ok": False, "errors": errors, "warnings": warnings, "info": info}

    out_images = out_folder / "images"
    out_labels = out_folder / "labels"
    out_images.mkdir(parents=True)
    out_labels.mkdir(parents=True)

    used_names = set()
    old_hashes = set()
    for image in list_images(old_images):
        shutil.copy2(image, out_images / image.name)
        shutil.copy2(Path(old_labels) / (image.stem + ".txt"), out_labels / (image.stem + ".txt"))
        used_names.add(image.stem.lower())
        old_hashes.add(_file_hash(image))
    old_count = len(used_names)

    added, skipped, renamed = 0, 0, 0
    for image in list_images(new_images):
        if _file_hash(image) in old_hashes:
            skipped += 1
            warnings.append(f"Skipped {image.name}: same picture already in the old dataset")
            continue
        stem = image.stem
        if stem.lower() in used_names:  # same name as an old file: pick a free name
            number = 1
            while f"{stem}_new{number}".lower() in used_names:
                number += 1
            stem = f"{stem}_new{number}"
            renamed += 1
        used_names.add(stem.lower())
        shutil.copy2(image, out_images / (stem + image.suffix))
        shutil.copy2(Path(new_labels) / (image.stem + ".txt"), out_labels / (stem + ".txt"))
        added += 1

    shutil.copy2(Path(old_labels) / "classes.txt", out_labels / "classes.txt")

    # final check on the merged result
    total, final_errors, final_warnings = check_dataset(out_images, out_labels, "MERGED")
    info.append(f"Copied old: {old_count}, added new: {added}, skipped duplicates: {skipped}, renamed: {renamed}")
    info.append(f"Merged dataset has {total} images, each checked for a label file")
    return {"ok": not final_errors, "errors": final_errors, "warnings": warnings, "info": info}
