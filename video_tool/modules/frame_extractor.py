"""Take one frame every N seconds from a video and save it as a JPG."""
import cv2

from modules.video_source import VideoError, get_video_info


def extract_frames(video_path, interval_seconds, max_width, out_folder, progress_callback=None,
                   name_prefix="video1"):
    """Save frames into out_folder and return the list of saved file paths.

    max_width: resize so the picture is at most this wide. Use None to keep the original size.
    progress_callback(fraction): number between 0 and 1.
    name_prefix: starts every file name (video1, video2, ...) so frames of different videos never clash.
    """
    if interval_seconds <= 0:
        raise VideoError("The interval must be bigger than 0 seconds.")

    info = get_video_info(video_path)
    out_folder.mkdir(parents=True, exist_ok=True)

    video = cv2.VideoCapture(str(video_path))
    total_steps = int(info["duration"] / interval_seconds) + 1
    saved = []

    for step in range(total_steps):
        second = step * interval_seconds
        if second >= info["duration"]:
            break
        video.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
        ok, frame = video.read()
        if not ok:
            continue  # skip a frame that cannot be read

        if max_width and frame.shape[1] > max_width:
            ratio = max_width / frame.shape[1]
            new_size = (max_width, int(frame.shape[0] * ratio))
            frame = cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)

        path = out_folder / f"{name_prefix}_frame_{len(saved) + 1:05d}.jpg"
        cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        saved.append(path)

        if progress_callback:
            progress_callback((step + 1) / total_steps)

    video.release()
    if not saved:
        raise VideoError("No frames could be extracted from this video.")
    return saved
