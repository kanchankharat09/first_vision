"""Find frames that look almost the same as the frame before them."""
import cv2


def tiny_picture(path):
    """Make a small grey version of the image so two pictures are easy to compare."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    return cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA).astype("float32")


def find_duplicates(paths, min_difference):
    """Return the paths that are too similar to the last frame we kept.

    min_difference: average pixel difference (0-255). Smaller than this = duplicate.
    A bigger number removes more frames.
    """
    duplicates = []
    last_kept = None
    for path in paths:
        current = tiny_picture(path)
        if current is None:
            continue
        if last_kept is not None:
            difference = abs(current - last_kept).mean()
            if difference < min_difference:
                duplicates.append(path)
                continue
        last_kept = current
    return duplicates
