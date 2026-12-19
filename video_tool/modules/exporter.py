"""Save chosen frames: into new_images, or into a YOLO-style ZIP file."""
import io
import random
import re
import zipfile

from PIL import Image

from modules.config import NEW_IMAGES, NEW_LABELS, IMAGE_TYPES


def _save_picture(source_path, target, image_format):
    """Open a frame with Pillow and save it as JPG or PNG."""
    picture = Image.open(source_path)
    if image_format == "JPG":
        picture.convert("RGB").save(target, "JPEG", quality=95)
    else:
        picture.save(target, "PNG")


def _last_number(folder, prefix):
    """Highest number used so far in names like new_0007.jpg (0 if none)."""
    highest = 0
    if folder.exists():
        for file in folder.iterdir():
            match = re.fullmatch(prefix + r"(\d+)", file.stem)
            if match and file.suffix.lower() in IMAGE_TYPES:
                highest = max(highest, int(match.group(1)))
    return highest


def save_to_new_images(frame_paths, image_format):
    """Copy chosen frames into new_images as new_0001.jpg, new_0002.jpg, ...

    Numbering continues after the last file, and an existing file is never overwritten.
    """
    NEW_IMAGES.mkdir(parents=True, exist_ok=True)
    NEW_LABELS.mkdir(parents=True, exist_ok=True)
    extension = ".jpg" if image_format == "JPG" else ".png"

    number = _last_number(NEW_IMAGES, "new_")
    saved = []
    for path in frame_paths:
        number += 1
        target = NEW_IMAGES / f"new_{number:04d}{extension}"
        if target.exists():
            raise FileExistsError(f"{target.name} already exists. Nothing was overwritten.")
        _save_picture(path, target, image_format)
        saved.append(target.name)
    return saved


def make_dataset_zip(frame_paths, image_format, val_percent):
    """Build a ZIP in memory with dataset/images/train|val and empty dataset/labels/train|val."""
    extension = ".jpg" if image_format == "JPG" else ".png"
    paths = list(frame_paths)
    random.Random(42).shuffle(paths)  # same shuffle every time

    val_count = round(len(paths) * val_percent / 100)
    if val_percent > 0 and len(paths) >= 2:
        val_count = max(val_count, 1)
    val_paths = set(paths[:val_count])

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
        for folder in ["images/train", "images/val", "labels/train", "labels/val"]:
            zip_file.writestr(f"dataset/{folder}/", "")  # empty folders for the labels
        for number, path in enumerate(paths, start=1):
            split = "val" if path in val_paths else "train"
            picture_bytes = io.BytesIO()
            if image_format == "JPG":
                Image.open(path).convert("RGB").save(picture_bytes, "JPEG", quality=95)
            else:
                Image.open(path).save(picture_bytes, "PNG")
            zip_file.writestr(f"dataset/images/{split}/image_{number:03d}{extension}",
                              picture_bytes.getvalue())
    return buffer.getvalue()
