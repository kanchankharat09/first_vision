# See & Learn AI - Video to Image Dataset Generator

Extract frames from a YouTube video or a local video, pick the good ones, label them
yourself in LabelImg, and merge them safely with your existing labelled dataset.
Nothing is labelled automatically.

## Folder structure

```
first_vision/
  scripts/                  your existing scripts (unchanged)
  video_tool/
    app.py                  the Streamlit screen (4 tabs)
    requirements.txt
    .streamlit/config.toml  allows uploads up to 2 GB
    modules/
      config.py             all folder paths
      video_source.py       YouTube download, upload saving, video info
      frame_extractor.py    OpenCV: one frame every N seconds
      duplicates.py         finds almost-identical frames
      exporter.py           saves to new_images, builds the ZIP (Pillow)
      merger.py             checks labels and merges old + new safely
    work/                   temporary videos and frames (auto-created)
    new_images/             selected new images (auto-created)
    new_labels/             LabelImg saves new labels here (auto-created)
    merged_dataset/         merge result (auto-created, always a NEW folder)
```

## Install on Windows (one time)

Use Python 3.10 or 3.11. Open **Command Prompt** and run:

```
cd C:\my_projcet\first_vision\video_tool
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```
cd C:\my_projcet\first_vision\video_tool
venv\Scripts\activate
streamlit run app.py
```

The browser opens at http://localhost:8501. Stop the app with Ctrl + C.

## Workflow (keeps your old labels safe)

1. **Tab 1** - paste a YouTube link or upload MP4/AVI/MOV, choose the interval and image size, click *Extract frames*.
2. **Tab 2** - tick the useful frames, delete the bad ones, remove near-duplicates.
3. **Tab 3** - click *Copy classes.txt into new_labels* (type your OLD labels folder), then *Save selected frames to new_images*.
4. **LabelImg** - Open Dir = `video_tool\new_images`, Change Save Dir = `video_tool\new_labels`, format = **YOLO**.
   Keep the class list the same as before (same order).
5. **Tab 4** - enter your OLD images folder and OLD labels folder, click *Check only*, then *Merge safely*.
6. Run your existing split script on the merged folder, then fine-tune:

```
python scripts/prepare_dataset.py "video_tool\merged_dataset\images" "video_tool\merged_dataset\labels" "yolo_dataset_v2"
```

## Safety rules built in

- Old and new folders are only read. Files are copied, never moved, renamed, or edited.
- The merge output must be a new or empty folder. A second merge into it is refused.
- New images are named `new_0001`, `new_0002`, ... and numbering continues, so nothing is overwritten.
- If a new name equals an old name, the new copy gets `_new1` (image and label together).
- A new image that is byte-identical to an old image is skipped.
- Before merging: every image must have a label file, every label line must be valid,
  class ids must exist in classes.txt, and old/new classes.txt must be identical.
  If anything fails, nothing is merged.

## Notes

- YouTube: only public videos work, up to 720p. Respect YouTube's terms and the video owner's copyright.
- Videos with a lot of motion may need a smaller interval; still videos need a larger one.
