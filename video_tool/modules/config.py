"""All folder paths in one place. Everything lives inside the video_tool folder."""
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

WORK_DIR = BASE / "work"            # temporary files (safe to delete)
VIDEOS_DIR = WORK_DIR / "videos"    # downloaded / uploaded videos
FRAMES_DIR = WORK_DIR / "frames"    # frames waiting for review

NEW_IMAGES = BASE / "new_images"    # selected new images (label these in LabelImg)
NEW_LABELS = BASE / "new_labels"    # LabelImg saves new .txt files here
MERGED = BASE / "merged_dataset"    # merge output (a NEW folder, never your old dataset)

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp"}
