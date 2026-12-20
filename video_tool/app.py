"""See & Learn AI - Video to Image Dataset Generator (Streamlit app).

Run:  streamlit run app.py
"""
import re
import shutil
from pathlib import Path

import streamlit as st

from modules.config import FRAMES_DIR, NEW_IMAGES, NEW_LABELS, MERGED
from modules.duplicates import find_duplicates
from modules.exporter import make_dataset_zip, save_to_new_images
from modules.frame_extractor import extract_frames
from modules.merger import check_everything, merge_datasets, read_classes
from modules.video_source import (VideoError, download_youtube, get_video_info,
                                  save_uploaded_video)

st.set_page_config(page_title="See & Learn AI - Dataset Tool", layout="wide")
st.title("See & Learn AI - Video to Image Dataset Generator")
st.caption("Extract frames from a video, pick the good ones, then label them yourself in LabelImg.")

# ---------- memory kept between button clicks ----------
if "frames" not in st.session_state:
    # after a browser refresh, pick up the frames that are still saved in the work folder
    st.session_state.frames = sorted(FRAMES_DIR.glob("*.jpg")) if FRAMES_DIR.exists() else []
if "selected" not in st.session_state:
    st.session_state.selected = set() # names of the selected frames

PAGE_SIZE = 24
RESOLUTIONS = {"Original size": None, "1280 px wide": 1280, "960 px wide": 960, "640 px wide": 640}


# ---------- small helper functions ----------
def selected_paths():
    return [p for p in st.session_state.frames if p.name in st.session_state.selected]


def set_selection(names, value):
    """Select (True) or unselect (False) frames, and keep the checkboxes in step."""
    for name in names:
        if value:
            st.session_state.selected.add(name)
        else:
            st.session_state.selected.discard(name)
        key = "box_" + name
        if key in st.session_state:
            st.session_state[key] = value


def toggle_one(name):
    set_selection([name], st.session_state["box_" + name])


def select_all():
    set_selection([p.name for p in st.session_state.frames], True)


def select_none():
    set_selection([p.name for p in st.session_state.frames], False)


def delete_frames(paths_to_delete):
    names = {p.name for p in paths_to_delete}
    for path in paths_to_delete:
        path.unlink(missing_ok=True)
    set_selection(names, False)
    st.session_state.frames = [p for p in st.session_state.frames if p.name not in names]


def delete_selected():
    delete_frames(selected_paths())


def delete_unselected():
    delete_frames([p for p in st.session_state.frames if p.name not in st.session_state.selected])


def next_video_number():
    """1 for the first video, then 2, 3, ... (looks at the frame files saved in the work folder)."""
    highest = 0
    if FRAMES_DIR.exists():
        for path in FRAMES_DIR.iterdir():
            match = re.match(r"video(\d+)_", path.name)
            if match:
                highest = max(highest, int(match.group(1)))
    return highest + 1


def clear_all_frames():
    """Delete every frame in the work folder and start fresh."""
    if FRAMES_DIR.exists():
        shutil.rmtree(FRAMES_DIR)
    st.session_state.frames = []
    st.session_state.selected = set()
    for key in [k for k in st.session_state if k.startswith("box_")]:
        del st.session_state[key]


tab1, tab2, tab3, tab4 = st.tabs(
    ["1. Video and extract", "2. Review frames", "3. Save images", "4. Merge and check"])

# =====================================================================
# TAB 1 - video input and extraction
# =====================================================================
with tab1:
    source = st.radio("Video source", ["YouTube link", "Upload a video file"], horizontal=True)
    url, upload = "", None
    if source == "YouTube link":
        url = st.text_input("Paste a YouTube video link")
        if url.strip():
            st.video(url.strip())
    else:
        upload = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])
        if upload:
            st.video(upload)

    left, right = st.columns(2)
    with left:
        choice = st.radio("Take one frame every", ["1 second", "2 seconds", "5 seconds", "Custom"],
                          horizontal=True)
        if choice == "Custom":
            interval = st.number_input("Custom interval (seconds)", min_value=0.1, value=3.0, step=0.5)
        else:
            interval = float(choice.split()[0])
        resolution = st.selectbox("Image size", list(RESOLUTIONS.keys()))
    with right:
        remove_dups = st.checkbox("Skip almost-identical frames while extracting", value=True)
        strictness = st.slider("How different must two frames be? (higher removes more)",
                               1, 30, 6, key="extract_strictness")

    st.button("Clear all extracted frames", on_click=clear_all_frames,
              help="Deletes the frames of ALL videos in the work folder. Saved new_images are not touched.")

    if st.button("Extract frames", type="primary"):
        try:
            if source == "YouTube link" and not url.strip():
                raise VideoError("Please paste a YouTube link first.")
            if source == "Upload a video file" and upload is None:
                raise VideoError("Please upload a video first.")

            # 1. get the video file
            if source == "YouTube link":
                bar = st.progress(0.0, text="Downloading video...")
                video_path = download_youtube(url, lambda f: bar.progress(f, text="Downloading video..."))
                bar.empty()
            else:
                video_path = save_uploaded_video(upload)

            info = get_video_info(video_path)
            st.write(f"Video length: {info['duration']:.0f} seconds, "
                     f"{info['width']}x{info['height']}, {info['fps']:.1f} fps")

            # 2. keep the frames of earlier videos, and give this video its own name (video1, video2, ...)
            video_number = next_video_number()

            # 3. extract
            bar = st.progress(0.0, text="Extracting frames...")
            frames = extract_frames(video_path, interval, RESOLUTIONS[resolution], FRAMES_DIR,
                                    lambda f: bar.progress(f, text="Extracting frames..."),
                                    f"video{video_number}")
            bar.empty()
            extracted = len(frames)

            # 4. remove near-duplicates
            removed = 0
            if remove_dups:
                for path in find_duplicates(frames, strictness):
                    path.unlink()
                    removed += 1
                frames = [p for p in frames if p.exists()]

            st.session_state.frames = st.session_state.frames + frames   # add to the old ones
            st.success(f"Video {video_number}: extracted {extracted} frames, removed {removed} "
                       f"near-duplicates, {len(frames)} added. Total frames now: "
                       f"{len(st.session_state.frames)}. Open the 'Review frames' tab.")
        except VideoError as error:
            st.error(str(error))
        except Exception as error:
            st.error(f"Something went wrong: {error}")

# =====================================================================
# TAB 2 - review frames
# =====================================================================
with tab2:
    frames = st.session_state.frames
    if not frames:
        st.info("No frames yet. Extract frames in tab 1.")
    else:
        a, b = st.columns(2)
        a.metric("Frames extracted", len(frames))
        b.metric("Frames selected", len(selected_paths()))

        c1, c2, c3, c4 = st.columns(4)
        c1.button("Select all", on_click=select_all)
        c2.button("Clear selection", on_click=select_none)
        c3.button("Delete selected frames", on_click=delete_selected)
        c4.button("Delete frames that are NOT selected", on_click=delete_unselected)

        with st.expander("Remove near-duplicate frames from this set"):
            strict2 = st.slider("How different must two frames be?", 1, 30, 6, key="review_strictness")
            if st.button("Find and remove duplicates"):
                duplicates = find_duplicates(st.session_state.frames, strict2)
                delete_frames(duplicates)
                st.success(f"Removed {len(duplicates)} near-duplicate frames.")
                st.rerun()

        pages = max(1, -(-len(frames) // PAGE_SIZE))
        page = st.number_input(f"Page (1 to {pages})", min_value=1, max_value=pages, value=1)
        shown = frames[(page - 1) * PAGE_SIZE: page * PAGE_SIZE]

        columns = st.columns(4)
        for number, path in enumerate(shown):
            with columns[number % 4]:
                st.image(str(path), caption=path.name, width="stretch")
                st.checkbox("Select", value=path.name in st.session_state.selected,
                            key="box_" + path.name, on_change=toggle_one, args=(path.name,))

# =====================================================================
# TAB 3 - save images
# =====================================================================
with tab3:
    chosen = selected_paths()
    st.write(f"Selected frames: **{len(chosen)}**")
    image_format = st.radio("Image format", ["JPG", "PNG"], horizontal=True)

    st.subheader("A. Add to your existing project (recommended)")
    st.write(f"Saves the selected frames into `{NEW_IMAGES}` as new_0001, new_0002, ... "
             "Numbering continues after the last file. Nothing is overwritten and your old dataset is not touched.")
    if st.button("Save selected frames to new_images"):
        if not chosen:
            st.warning("Select some frames in tab 2 first.")
        else:
            try:
                names = save_to_new_images(chosen, image_format)
                st.success(f"Saved {len(names)} images ({names[0]} ... {names[-1]}).")
                st.info(f"Now open LabelImg: Open Dir = `{NEW_IMAGES}`, Change Save Dir = `{NEW_LABELS}`, "
                        "format = YOLO.")
            except Exception as error:
                st.error(f"Could not save: {error}")

    st.write("LabelImg needs the **same classes.txt** as your old labels, so class numbers stay the same.")
    old_labels_for_classes = st.text_input("Folder with your OLD labels (contains classes.txt)",
                                           key="classes_source")
    if st.button("Copy classes.txt into new_labels"):
        source_file = Path(old_labels_for_classes) / "classes.txt"
        target_file = NEW_LABELS / "classes.txt"
        if not source_file.exists():
            st.error("classes.txt was not found in that folder.")
        elif target_file.exists():
            st.warning("new_labels already has a classes.txt. It was left as it is.")
        else:
            NEW_LABELS.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_file, target_file)
            st.success("Copied. Your old classes.txt was not changed.")

    st.subheader("B. Download a fresh dataset ZIP")
    st.write("Creates dataset/images/train, images/val, labels/train, labels/val. Label folders stay empty.")
    val_percent = st.slider("Percent of images for validation (val)", 0, 40, 20)
    if st.button("Create ZIP"):
        if not chosen:
            st.warning("Select some frames in tab 2 first.")
        else:
            try:
                st.session_state.zip_bytes = make_dataset_zip(chosen, image_format, val_percent)
            except Exception as error:
                st.error(f"Could not create ZIP: {error}")
    if st.session_state.get("zip_bytes"):
        st.download_button("Download dataset.zip", st.session_state.zip_bytes, "dataset.zip",
                           mime="application/zip")

# =====================================================================
# TAB 4 - check and merge
# =====================================================================
with tab4:
    st.write("Check that every image has a label file, then COPY old + new files into one new folder. "
             "Your old and new folders are never changed.")
    old_images = st.text_input("OLD images folder", key="old_images")
    old_labels = st.text_input("OLD labels folder (with classes.txt)", key="old_labels")
    st.write(f"NEW images folder: `{NEW_IMAGES}`")
    st.write(f"NEW labels folder: `{NEW_LABELS}`")
    out_folder = st.text_input("Merged output folder (must be new or empty)", value=str(MERGED))

    def show_result(errors, warnings, info):
        for line in info:
            st.write(line)
        for line in warnings[:50]:
            st.warning(line)
        for line in errors[:50]:
            st.error(line)

    col1, col2 = st.columns(2)
    if col1.button("Check only"):
        if not old_images or not old_labels:
            st.warning("Enter the old images and old labels folders.")
        else:
            errors, warnings, info = check_everything(old_images, old_labels, NEW_IMAGES, NEW_LABELS)
            show_result(errors, warnings, info)
            if not errors:
                st.success("All good: every image has a valid label file and classes match.")

    if col2.button("Merge safely", type="primary"):
        if not old_images or not old_labels:
            st.warning("Enter the old images and old labels folders.")
        else:
            try:
                result = merge_datasets(old_images, old_labels, NEW_IMAGES, NEW_LABELS, out_folder)
                show_result(result["errors"], result["warnings"], result["info"])
                if result["ok"]:
                    st.success(f"Merged dataset saved in {out_folder}")
                    st.info("Next: run  python scripts/prepare_dataset.py  on the merged images and labels "
                            "folders to make the train/val/test split, then train.")
                else:
                    st.error("Nothing was merged. Fix the problems above and try again.")
            except Exception as error:
                st.error(f"Merge failed: {error}")
