import cv2
import numpy as np
from deep_sort_realtime.deepsort_tracker import DeepSort
from ikomia.dataprocess.workflow import Workflow
from lane_extraction import extract_and_merge_lane_lines
from video_overlay import overlay_lane_lines_on_video
import os

def main(video_path="input_video.mp4"):
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file {video_path} not found")

    print("Starting Lane Detection and Vehicle Tracking Pipeline")
    print("=" * 60)

    # Step 1: Extract and merge lane lines
    print("Step 1: Extracting and merging lane lines...")
    try:
        merged_lines = extract_and_merge_lane_lines(video_path)
        print(f"Successfully extracted {len(merged_lines)} lane lines")
    except Exception as e:
        raise RuntimeError(f"Failed to extract and merge lane lines: {e}")

    # Step 2: Overlay merged lines and save new video
    print("Step 2: Creating video with lane overlays...")
    try:
        overlay_lane_lines_on_video(video_path, merged_lines, output_path="processed/intermediate_lanes.mp4")
        print("Lane overlay video created successfully")
    except Exception as e:
        raise RuntimeError(f"Failed to overlay lane lines: {e}")

    # Step 3: Vehicle detection and tracking
    if not os.path.exists("processed/intermediate_lanes.mp4"):
        raise FileNotFoundError("Intermediate video file processed/intermediate_lanes.mp4 not found")

    cap = cv2.VideoCapture("processed/intermediate_lanes.mp4")
    if not cap.isOpened():
        raise ValueError("Could not open processed/intermediate_lanes.mp4")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Video: {width}x{height} @ {fps:.1f} FPS ({total_frames} frames)")

    out_path = "processed/output_flagged.mp4"
    # Ensure processed directory exists
    os.makedirs("processed", exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'avc1')  # Changed from 'mp4v' to 'avc1' for better web compatibility
    out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
    if not out.isOpened():
        cap.release()
        raise ValueError(f"Could not create output video file {out_path}")

    merged_lines_sorted = sorted(merged_lines, key=lambda line: (line[0][0] + line[1][0]) / 2)

    print("Step 3: Initializing vehicle detection and tracking...")
    try:
        wf_det = Workflow()
        algo_det = wf_det.add_task(name="infer_yolo_v7", auto_connect=True)
        algo_det.set_parameters({"conf_thres": "0.40"})
        print("YOLOv7 detection model initialized")
    except Exception as e:
        cap.release()
        out.release()
        raise RuntimeError(f"Failed to initialize YOLOv7 workflow: {e}")

    tracker = DeepSort(max_age=30, n_init=1, embedder="mobilenet")
    print("DeepSort tracker initialized")

    track_sides = {}
    crossed_ids = set()

    print("Step 4: Processing video for vehicle detection and lane crossing events...")
    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        try:
            wf_det.run_on(frame)
            obj_io = algo_det.get_output(1)
            objects = obj_io.get_objects()
        except Exception as e:
            print(f"Error processing frame {frame_idx}: {e}")
            continue

        detections = []
        for obj in objects:
            x, y, w, h = obj.box
            label = obj.label
            conf = obj.confidence
            if label in {'car', 'truck', 'motorcycle', 'bus'}:
                detections.append(([int(x), int(y), int(w), int(h)], float(conf), label))

        tracks = tracker.update_tracks(detections, frame=frame)

        for track in tracks:
            x1, y1, w, h = track.to_tlwh()
            x2 = x1 + w
            y2 = y1 + h

            vehicle_center = ((x1 + x2) // 2, (y1 + y2) // 2)
            cx, cy = vehicle_center
            track_id = track.track_id

            for idx, ((lx1, ly1), (lx2, ly2)) in enumerate(merged_lines):
                dist = abs((ly2 - ly1) * cx - (lx2 - lx1) * cy + lx2 * ly1 - ly2 * lx1) / (
                    ((ly2 - ly1) ** 2 + (lx2 - lx1) ** 2) ** 0.5
                )
                if dist < 40:
                    print(f"Vehicle ID {track_id} is near lane {idx + 1} (distance: {dist:.1f}px)")

            if merged_lines_sorted:
                sides = []
                for (p1, p2) in merged_lines_sorted:
                    A = p2[1] - p1[1]
                    B = p1[0] - p2[0]
                    C = -(A * p1[0] + B * p1[1])
                    value = A * cx + B * cy + C
                    side = np.sign(value)
                    sides.append(side)
                sides = tuple(sides)
                if track_id not in track_sides:
                    track_sides[track_id] = sides
                else:
                    prev_sides = track_sides[track_id]
                    for idx in range(len(sides)):
                        if prev_sides[idx] == 0 or sides[idx] == 0:
                            continue
                        if sides[idx] != prev_sides[idx]:
                            crossed_ids.add(track_id)
                            print(f"Vehicle ID {track_id} crossed lane line {idx + 1}")
                            break
                    track_sides[track_id] = sides

            color = (0, 0, 255) if (track_id in crossed_ids) else (0, 255, 0)
            thickness = 4 if (track_id in crossed_ids) else 2
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)
            cv2.putText(frame, f'ID {track_id}', (int(x1), int(y1) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        out.write(frame)

        if frame_idx % 50 == 0:
            progress = (frame_idx / total_frames) * 100
            print(f"Progress: {progress:.1f}% ({frame_idx}/{total_frames} frames) - Tracking {len(tracks)} vehicles")

    cap.release()
    out.release()
    
    print("=" * 60)
    print("Processing complete!")
    print(f"Results: {len(track_sides)} vehicles tracked, {len(crossed_ids)} lane crossings detected")
    print(f"Final output saved to: {out_path}")

if __name__ == "__main__":
    main()