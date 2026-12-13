"""
Task 5: Detect elephant / dog / cat in a video and record when each animal appears.

Usage:
    python scripts/detect_video.py "<best.pt>" "<video file>"

Output (in the folder: detections/):
    <video name>_detected.mp4   the video with boxes, names and confidence
    <video name>_events.json    when each animal appeared (start time, end time, confidence)
"""
import json
import sys
from pathlib import Path

import cv2

MIN_CONFIDENCE = 0.40   # ignore detections the model is less than 40% sure about
CHECK_EVERY = 5         # look at every 5th frame (faster, and animals do not vanish in 5 frames)
GAP_SECONDS = 1.5       # if an animal is not seen for this long, the next sighting is a NEW event


def update_events(events, open_events, found, time_s):
    """
    events      : finished + open events (the final list)
    open_events : animal name -> the event that is still going on
    found       : {animal name: best confidence} seen in this frame
    """
    for name, conf in found.items():
        if name in open_events and time_s - open_events[name]["end_time"] <= GAP_SECONDS:
            # same animal still on screen: extend the event, do NOT add a new one
            event = open_events[name]
            event["end_time"] = round(time_s, 2)
            event["confidence"] = max(event["confidence"], round(conf, 2))
        else:
            event = {"animal": name, "start_time": round(time_s, 2), "end_time": round(time_s, 2),
                     "confidence": round(conf, 2)}
            events.append(event)
            open_events[name] = event


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return
    weights, video_path = Path(sys.argv[1]), Path(sys.argv[2])
    if not weights.exists() or not video_path.exists():
        print("Weights or video not found:", weights, video_path)
        return

    from ultralytics import YOLO
    model = YOLO(str(weights))

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_folder = Path("detections")
    out_folder.mkdir(exist_ok=True)
    video_out = out_folder / (video_path.stem + "_detected.mp4")
    writer = cv2.VideoWriter(str(video_out), cv2.VideoWriter_fourcc(*"mp4v"), fps / CHECK_EVERY, (width, height))

    events, open_events = [], {}
    frame_number = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_number % CHECK_EVERY == 0:
            time_s = frame_number / fps
            result = model.predict(frame, conf=MIN_CONFIDENCE, verbose=False)[0]

            found = {}
            for box in result.boxes:
                name = model.names[int(box.cls[0])]
                found[name] = max(found.get(name, 0), float(box.conf[0]))
            update_events(events, open_events, found, time_s)

            writer.write(result.plot())
            if frame_number % (CHECK_EVERY * 20) == 0:
                print(f"  processed {time_s:.0f} seconds of video...")
        frame_number += 1

    cap.release()
    writer.release()

    events_file = out_folder / (video_path.stem + "_events.json")
    events_file.write_text(json.dumps(events, indent=2))

    minutes = frame_number / fps / 60
    print(f"\nVideo length: {minutes:.1f} minutes. Animal events found: {len(events)}")
    for e in events:
        print(f"  {e['animal']}: {e['start_time']}s to {e['end_time']}s  (confidence {e['confidence']:.0%})")
    print("\nSaved video: ", video_out.resolve())
    print("Saved events:", events_file.resolve())


if __name__ == "__main__":
    main()
