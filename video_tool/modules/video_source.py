"""Get a video file on disk: from a YouTube link or from an upload."""
from datetime import datetime
from pathlib import Path

import cv2
from yt_dlp import YoutubeDL

from modules.config import VIDEOS_DIR


class VideoError(Exception):
    """A problem we can explain to the user in plain words."""


def save_uploaded_video(uploaded_file):
    """Save a Streamlit uploaded file into work/videos and return its path."""
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = VIDEOS_DIR / f"upload_{stamp}_{uploaded_file.name}"
    with open(path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return path


def download_youtube(url, progress_callback=None):
    """Download a public YouTube video (max 720p) and return its path.

    progress_callback(fraction) is called with a number between 0 and 1.
    """
    url = url.strip()
    if not url.startswith("http") or ("youtube.com" not in url and "youtu.be" not in url):
        raise VideoError("Please paste a full YouTube link, e.g. https://www.youtube.com/watch?v=...")

    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)

    def hook(info):
        if progress_callback and info.get("status") == "downloading":
            total = info.get("total_bytes") or info.get("total_bytes_estimate")
            if total:
                progress_callback(min(info["downloaded_bytes"] / total, 1.0))

    options = {
        # a single mp4 file, so ffmpeg is not needed
        "format": "best[ext=mp4][height<=720]/best[height<=720]/best",
        "outtmpl": str(VIDEOS_DIR / "%(id)s.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [hook],
    }
    try:
        with YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=True)
            return Path(ydl.prepare_filename(info))
    except Exception as error:
        raise VideoError(
            "Could not download this video. It may be private, age-restricted, "
            "blocked in your country, or the link is wrong. Details: " + str(error)
        )


def get_video_info(path):
    """Return fps, frame count, duration (seconds), width and height."""
    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        raise VideoError("OpenCV cannot open this video file. Try an MP4 file.")
    fps = video.get(cv2.CAP_PROP_FPS)
    count = video.get(cv2.CAP_PROP_FRAME_COUNT)
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video.release()
    if fps <= 0 or count <= 0:
        raise VideoError("This video has no readable length or frame rate.")
    return {"fps": fps, "frames": int(count), "duration": count / fps,
            "width": width, "height": height}
